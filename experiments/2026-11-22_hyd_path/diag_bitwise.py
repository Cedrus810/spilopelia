"""0.8.11 vs 0.8.10 bitwise (2026-11-22): the complex DHFR workload's CVs (all families or --cvs), neighbor lists on,
harmonic kappa x KSCALE on every CV, MOLINK force alone in force group 0 (others moved to group 1 before wiring); frames:
the crd + 3 perturbed copies (seed 7, 0.02 nm). One process per module dir:
  OM_ES_MOLINK_MODULES=<dir> python diag_bitwise.py OUT.npz [--cvs ...] [--kscale 1e4]"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "2026-11-20_cvgraph"))
import complex_workload as W  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--cvs", default="hyd,q6w,path,coord,combine")
    ap.add_argument("--kscale", type=float, default=1e4)
    a = ap.parse_args()
    import numpy as np
    W.set_defaults()
    import openmm.unit as u
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    args = W.parse_args(["--outdir", "x", "--cvs", a.cvs, "--no-metad", "--neighbor"])
    cfg, prm, counts = W.build_config(args)
    cfg["biases"][0]["kappa"] = [k * a.kscale for k in cfg["biases"][0]["kappa"]]
    cfg["run"]["minimize"] = None
    c = config_from_dict(json.loads(json.dumps(cfg)))
    job = Job.from_config(c, outdir=os.path.join(os.path.dirname(a.out), "job_" + os.path.basename(a.out)))
    for f in job.system.getForces():
        f.setForceGroup(1)
    ctx, pa, _, _ = job._wired()
    x0 = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    rng = np.random.default_rng(7)
    E, F = [], []
    for t in range(4):
        x = x0 if t == 0 else x0 + rng.normal(0.0, 0.02, x0.shape)
        ctx.setPositions(x * u.nanometer)
        st = ctx.getState(getEnergy=True, getForces=True, groups={0})
        E.append(st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
        F.append(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
    np.savez(a.out, E=np.array(E), F=np.array(F))
    print(os.environ.get("OM_ES_MOLINK_MODULES", "build/molink"), "E", E, "max|F|", float(np.abs(np.array(F)).max()), flush=True)


if __name__ == "__main__":
    main()
