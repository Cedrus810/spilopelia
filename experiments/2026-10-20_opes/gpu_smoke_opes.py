"""GPU smoke (docs/design_opes.md, O-V3 on CUDA): OPES_METAD on ala2 phi/psi (2D periodic table 60 x 60), CUDA mixed,
CUDA Graphs, Sidecar method "opes": strict 4000 steps, kernels vs `plumed driver` OPES_METAD replay of the run's
samples; then async 2000 steps (only: runs, every kernel once). Correctness only. Run from the project root:
  PYTHONPATH=src:tests python experiments/2026-10-20_opes/gpu_smoke_opes.py
"""
import json
import os
import shutil
import sys
import time

import numpy as np
import openmm as mm
import openmm.unit as u

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests"))
import ala2_case  # noqa: E402

N, STRIDE, CK = 25, 2, 4


def run(mode, total):
    from om_sampling.diagnostics.plumed_driver import opes_replay
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD, SidecarRunner
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    from om_sampling.spec import config_from_dict
    ala2 = ala2_case.load()
    cfg = config_from_dict({
        "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}, {"name": "psi", "kind": "torsion", "atoms": "psi:1"}],
        "biases": [{"name": "op", "kind": "opes_metad", "cvs": ["phi", "psi"], "sigma": [0.3, 0.3], "barrier": 40.0,
                    "pace": N * STRIDE, "temperature": 300.0, "grid_min": ["-pi", "-pi"], "grid_max": ["pi", "pi"],
                    "grid_bin": [60, 60]}],
        "sidecar": {"method": "opes", "update_stride": STRIDE}})
    d = os.path.join(HERE, f"gpu_smoke_{mode}")
    shutil.rmtree(d, ignore_errors=True)
    remove_workdir(default_workdir(os.path.join(d, "sidecar")))
    system = ala2.make_system()
    pa = PathABias.from_config(cfg, system, ala2.topology)
    mt = PathBMetaD(pa, cfg.biases[0], system)
    ctx = ala2_case.context(system, "mixed", deterministic=True)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in ala2.box])
    ctx.setPositions(ala2.frames[0] * u.nanometer)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)
    r = SidecarRunner(ctx, pa, N, d, mode=mode, run_id=f"opes_{mode}", checkpoint_every=CK, config=cfg, metad=mt)
    t0 = time.time()
    r.run(total)
    wall = time.time() - t0
    rows = np.loadtxt(os.path.join(d, "colvar.dat"), comments="#")
    kern = [json.loads(l) for l in open(os.path.join(d, "sidecar", "hills.jsonl"))]
    st = json.load(open(os.path.join(d, "state.json")))["sidecar"]["state"]["lanes"]["method"]["method"]
    msg = (f"[{mode}] {total} steps in {wall:.1f} s (incl. start-up; GPU {os.popen('nvidia-smi --query-gpu=name --format=csv,noheader').read().strip()}); "
           f"phi {rows[:, 3].min():.2f}..{rows[:, 3].max():.2f}, psi {rows[:, 4].min():.2f}..{rows[:, 4].max():.2f}; "
           f"{len(kern)} kernels deposited, {len(st['kernels'])} after compression, zed {st['zed']:.4g}; "
           f"steps {[k['step'] for k in kern][:3]}...; relaunches {r.client.relaunches}")
    if mode == "async":
        steps = [k["step"] for k in kern]
        msg += f"; every kernel once: {steps == sorted(set(steps)) and steps == list(range(N * STRIDE, total + 1, N * STRIDE))}"
        print(msg, flush=True)
        return
    samples = [json.loads(l) for l in open(os.path.join(d, "sidecar", "samples.jsonl"))]
    upd = [s for s in samples if s["step"] % (N * STRIDE) == 0]
    x = np.array([s["cv"] for s in upd])
    pl = opes_replay(os.path.join(d, "plumed_replay"), [s["step"] for s in upd], [s["sim_time_ps"] for s in upd], x,
                     ["phi", "psi"], [2 * np.pi] * 2, cfg.biases[0], N * STRIDE, upd[1]["sim_time_ps"] / (N * STRIDE))
    P = pl["kernels"]
    dc = float(np.abs(P[:, 1:3] - np.array([k["center"] for k in kern])).max())
    h = np.array([k["height"] for k in kern])
    rel = float((np.abs(P[:, 5] - h) / h).max())
    print(msg + f"; vs PLUMED: centres max |d| {dc:.1e}, heights max rel d {rel:.1e}, nker PLUMED "
          f"{int(pl['colvar'][-1, -1])}", flush=True)


if __name__ == "__main__":
    run("strict", 4000)
    run("async", 2000)
