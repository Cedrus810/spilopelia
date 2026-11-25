"""Boundary readout (contract §5.5, docs/design_readout.md): timing per CV family of the complex DHFR workload and, after
O1, filtered (no_grad) vs dense (grad mode, positions without grad) values. One process:
  python readout_bench.py OUT.json [--frames 4]
Builds the workload's CVs (all families, --neighbor irrelevant here), a float64 CVSet per family + all, on cuda; times
evaluate (no_grad) after 2 warm-up calls, median of 5, torch.cuda.synchronize around each call; with --compare, also
the dense value under torch.enable_grad() for the crd + perturbed frames (seed 7, 0.02 nm)."""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "2026-11-20_cvgraph"))
import complex_workload as W  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--frames", type=int, default=4)
    a = ap.parse_args()
    W.set_defaults()
    import numpy as np
    import torch
    import openmm.app as app
    import openmm.unit as u
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.selection import resolve
    from om_sampling.spec import config_from_dict
    args = W.parse_args(["--outdir", "x", "--no-metad"])
    cfg, prm, counts = W.build_config(args)
    c = config_from_dict(json.loads(json.dumps(cfg)))
    cvs = resolve(c.cvs, prm.topology, prm.topology.getNumAtoms())
    system = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=1.0 * u.nanometer, constraints=app.HBonds)
    masses = [system.getParticleMass(i).value_in_unit(u.dalton) for i in range(system.getNumParticles())]
    crd = app.AmberInpcrdFile(W.dhfr_paths()[1])
    x0 = np.array(crd.positions.value_in_unit(u.nanometer))
    box = np.array([list(v.value_in_unit(u.nanometer)) for v in crd.boxVectors])
    dev = torch.device("cuda")
    fam = {"hyd": ["hyd"], "q6w": ["q6w"], "path": ["ps", "pz"], "coord": [f"co{k}" for k in range(24)]}
    sets = {f: [cv for cv in cvs if cv.name in names] for f, names in fam.items()}
    sets["all"] = list(cvs)
    rng = np.random.default_rng(7)
    frames = [x0] + [x0 + rng.normal(0.0, 0.02, x0.shape) for _ in range(a.frames - 1)]
    B = torch.as_tensor(box, dtype=torch.float64, device=dev)
    rec = {"counts": counts, "time_ms": {}, "compare": {}}
    for f, sub in sets.items():
        m = torch.jit.script(CVSet(sub, masses, True)).to(dev)
        X = torch.as_tensor(x0, dtype=torch.float64, device=dev)
        ts = []
        try:
            for it in range(7):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    v = m(X, B)
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
            rec["time_ms"][f] = round(1e3 * float(np.median(ts[2:])), 3)
        except RuntimeError as e:
            rec["time_ms"][f] = f"error: {str(e).splitlines()[0][:200]}"
        if a.compare and f == "all":
            out = []
            for x in frames:
                X = torch.as_tensor(x, dtype=torch.float64, device=dev)
                with torch.no_grad():
                    vf = m(X, B).cpu().numpy()
                with torch.enable_grad():
                    vd = m(X, B).detach().cpu().numpy()
                out.append({"filtered": vf.tolist(), "dense": vd.tolist(),
                            "max_abs": float(np.abs(vf - vd).max()),
                            "max_rel": float((np.abs(vf - vd) / np.maximum(np.abs(vd), 1e-300)).max())})
            rec["compare"] = {"names": [cv.name for cv in sub], "frames": out}
        print(f, rec["time_ms"][f], flush=True)
        del m
        torch.cuda.empty_cache()
    with open(a.out, "w") as fh:
        json.dump(rec, fh, indent=1)


if __name__ == "__main__":
    main()
