"""Split the strict MD commit (11.5 ms per update in experiments/2026-11-05_sidecar_binary_tables, stage
"commit(set_values)" = RESULT decoded -> committed) into its pieces, same system / table as that run:
ala2 explicit (openmmtools), 2D phi/psi OPES table 211 x 111 periodic on TorchForce PathBMetaD (CUDA graphs on), mixed.

The stage in SidecarRunner (_wait_result after result_in, then _apply):
  _sync           json line + write + flush to <outdir>/sidecar_sync.jsonl
  _set_target     bias.parameters(context) ; table list != current list ; PathBMetaD.set_values:
                    [float(v) for v in values] ; Continuous2DFunction.setFunctionParameters(list) ;
                    CustomCVForce.updateParametersInContext
  _record_version bias.parameters(context) ; json line + write + flush to bias_versions.jsonl ; client.send(COMMITTED)
Each piece is timed on its own (median of --reps), host wall time. Log files go to --out (the project dir on NFS, as
the real run's outdir) and, for comparison, to /dev/shm.
"""
import argparse
import json
import os
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=30)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "breakdown.log"), "w")

    def log(msg):
        print(msg, flush=True)
        print(msg, file=logf, flush=True)

    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    import openmmtools
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD
    from om_sampling.spec import config_from_dict

    d = os.path.join(os.path.dirname(openmmtools.__file__), "data", "alanine-dipeptide-explicit")
    prm = app.AmberPrmtopFile(os.path.join(d, "alanine-dipeptide.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(d, "alanine-dipeptide.crd"))
    cfg = config_from_dict({
        "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}, {"name": "psi", "kind": "torsion", "atoms": "psi:1"}],
        "biases": [{"name": "op", "kind": "opes_metad", "cvs": ["phi", "psi"], "sigma": [0.15, 0.15], "barrier": 20.0,
                    "pace": 500, "temperature": 300.0, "grid_min": ["-pi", "-pi"], "grid_max": ["pi", "pi"],
                    "grid_bin": [210, 110]}]})
    system = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=1.0 * u.nanometer, constraints=app.HBonds)
    pa = PathABias(cfg.cvs, [], system, prm.topology, add_to_system=False, readout_device="cpu")
    pb = PathBMetaD(pa, cfg.biases[0], system, cuda_graphs=True, force_group=1)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*crd.boxVectors)
    ctx.setPositions(crd.positions)
    integ.step(10)
    shape = pb.grid_shape
    log(f"table {shape} = {int(np.prod(shape))} values; {system.getNumParticles()} atoms")

    rng = np.random.default_rng(3)

    def table(k):
        v = rng.random((shape[1], shape[0])) * 30 + k
        v[:, -1], v[-1, :] = v[:, 0], v[0, :]   # periodic: last node = first
        return v.reshape(-1).tolist()

    vals = [table(k) for k in range(a.reps + 2)]
    pb.set_values(ctx, vals[0])
    integ.step(1)
    T = time.perf_counter
    st = {k: [] for k in ("list_ne", "float_list", "setFunctionParameters", "updateParametersInContext",
                          "set_values_total", "step1_after", "append_nfs", "append_shm", "json_line")}
    lim = pb._limits()
    nfs = open(os.path.join(a.out, "append_test.jsonl"), "a")
    shm_dir = f"/dev/shm/om_es-{os.environ.get('USER', 'x')}_md_commit_probe"
    os.makedirs(shm_dir, exist_ok=True)
    shm = open(os.path.join(shm_dir, "append_test.jsonl"), "a")
    rec = {"version": 7, "step": 12345, "parameters": {}, "update_id": 7, "produced_at_step": 12344,
           "tables": {"op": {"kernels": 40, "deposited": 60, "zed": 1.234, "rct": 5.6, "neff": 50.1, "table_points": 23421}}}
    for k in range(1, a.reps + 1):
        new = vals[k]
        t = T(); _ = new != pb.values; st["list_ne"].append(T() - t)
        t = T(); fl = [float(v) for v in new]; st["float_list"].append(T() - t)
        t = T(); pb.table.setFunctionParameters(shape[0], shape[1], fl, *lim); st["setFunctionParameters"].append(T() - t)
        t = T(); pb.cvforce.updateParametersInContext(ctx); st["updateParametersInContext"].append(T() - t)
        pb.values = fl
        t = T(); integ.step(1); ctx.getState(getEnergy=True, groups={1}); st["step1_after"].append(T() - t)
        t = T(); line = json.dumps(rec) + "\n"; st["json_line"].append(T() - t)
        t = T(); nfs.write(line); nfs.flush(); st["append_nfs"].append(T() - t)
        t = T(); shm.write(line); shm.flush(); st["append_shm"].append(T() - t)
    for k in range(1, a.reps + 1):  # the production call
        t = T(); pb.set_values(ctx, vals[k + 1] if k % 2 else vals[k]); st["set_values_total"].append(T() - t)
    # reference: one step + getState without a table change (what step1_after costs anyway)
    st["step1_plain"] = []
    for _ in range(a.reps):
        t = T(); integ.step(1); ctx.getState(getEnergy=True, groups={1}); st["step1_plain"].append(T() - t)
    nfs.close(); shm.close()
    os.remove(os.path.join(shm_dir, "append_test.jsonl")); os.rmdir(shm_dir)
    res = {k: 1e3 * float(np.median(v)) for k, v in st.items()}
    res_max = {k: 1e3 * float(np.max(v)) for k, v in st.items()}
    for k in res:
        log(f"  {k:28s} median {res[k]:8.3f} ms   max {res_max[k]:8.3f} ms")
    json.dump({"median_ms": res, "max_ms": res_max}, open(os.path.join(a.out, "breakdown.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
