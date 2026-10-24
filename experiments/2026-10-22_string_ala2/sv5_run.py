"""S-V5 run (docs/design_string.md §3 S-V5, docs/STATUS.md T3): restrained string on ala2 phi/psi, images as walkers
of one shared Sidecar, CUDA (all walkers on one GPU). Resumable: rerunning the same command resumes every image from
the newest common checkpoint. Smoke parameters below (not user-given; a real run's kappa / h / iterations are the
user's, decision S6).
Run (project root, openmm_dev):
  PYTHONPATH=src python experiments/2026-10-22_string_ala2/sv5_run.py --outdir DIR --images 4 --total STEPS
      [--no-graphs] [--kappa 200] [--fraction 0.3] [--points PHI0 PSI0 PHI1 PSI1] [--deterministic]
h: step fraction --fraction at the start structure: h = fraction / (kappa * max eig M(x0)), M read from the minimized
crd structure (C7eq) with the same float64 readout as the runs (printed; M changes along the path, the per-iteration step
fraction is logged in string.jsonl).
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import sv5_case as C  # noqa: E402

STRIDE = 80                 # 2000 steps per iteration
DISCARD = 500


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--images", type=int, default=4)
    ap.add_argument("--total", type=int, required=True)
    ap.add_argument("--kappa", type=float, default=200.0)
    ap.add_argument("--fraction", type=float, default=0.3)
    ap.add_argument("--no-graphs", action="store_true")
    ap.add_argument("--deterministic", action="store_true", help="CUDA DeterministicForces (bitwise resume checks)")
    ap.add_argument("--points", type=float, nargs=4, metavar=("PHI0", "PSI0", "PHI1", "PSI1"),
                    help="string end points (rad); default C7eq -> C7ax")
    a = ap.parse_args()
    pts = None if a.points is None else [a.points[:2], a.points[2:]]
    import numpy as np
    from om_sampling.runtime.multiwalker import run_walkers
    from om_sampling.spec import config_from_dict, dump_config
    os.makedirs(a.outdir, exist_ok=True)
    cj = os.path.join(a.outdir, "config.json")
    if os.path.exists(cj):              # resume: keep the h of the fresh start
        cd = json.load(open(cj))
    else:
        import openmm as mm
        from om_sampling.runtime.openmm_torchforce import PathABias
        probe = config_from_dict(C.config_dict(a.images, a.kappa, 1.0, DISCARD, STRIDE))
        prmtop, crd, system = C.topology_and_system()
        pa = PathABias.from_config(probe, system, prmtop.topology, cuda_graphs=False, readout_device="cpu")
        ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
        ctx.setPeriodicBoxVectors(*crd.boxVectors)
        ctx.setPositions(crd.positions)
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)   # the walkers' start structure (the raw crd is fully
        m0 = pa.metric_from_state(ctx.getState(getPositions=True))  # extended, phi = psi = pi: M 2x smaller there)
        h = a.fraction / (a.kappa * float(np.linalg.eigvalsh(m0).max()))
        print(f"metric at the minimized crd structure (rad^2 / (Da nm^2)): {np.round(m0, 4).tolist()}; h = {h:.4g}", flush=True)
        cd = C.config_dict(a.images, a.kappa, h, DISCARD, STRIDE, points=pts)
        cd["_sv5"] = {"metric_x0": m0.tolist(), "fraction": a.fraction, "graphs": not a.no_graphs}
        json.dump(cd, open(cj, "w"))
    cfg = config_from_dict({k: v for k, v in cd.items() if not k.startswith("_")})
    p = os.path.join(a.outdir, "config.yaml")
    dump_config(cfg, p)
    walker = os.path.join(HERE, "sv5_walker.py")

    def argv(k, ep, resume):
        out = [sys.executable, walker, "--config", p, "--cfgjson", cj, "--outdir", os.path.join(a.outdir, f"w{k}"),
               "--walker-id", str(k), "--endpoint", ep, "--total", str(a.total), "--run-id", "sv5",
               "--checkpoint-every", str(STRIDE)] + (["--no-graphs"] if a.no_graphs else []) \
            + (["--deterministic"] if a.deterministic else [])
        return out + (["--resume-from", str(resume)] if resume is not None else [])
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    sys.exit(run_walkers(cfg, a.images, a.outdir, argv, run_id="sv5", env=env))


if __name__ == "__main__":
    main()
