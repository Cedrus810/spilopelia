"""Free energy of moving a harmonic trap on a harmonic well, four ways (2026-12-22, plan 12-16 ticket T141).

    PYTHONPATH=src:/path/to/molink python examples/smd_harmonic/run.py OUTDIR [--seeds 12] [--workers 12]

One particle, U = 1/2 kx x^2 (kx 40), trap 1/2 kappa (x - at)^2 (kappa 500), at 0 -> 0.6 nm. Exact difference between the
two trapped ensembles: dF = 1/2 kx kappa / (kx + kappa) L^2 = 6.667 kJ/mol. For every seed, independently:
  slow  runtime.smd, 8 + 8 replicas from equilibrated starts, 4000 steps (8 ps): Crooks / BAR, bootstrap interval;
  fast  the same with 40 steps (0.08 ps): the work distributions of the two directions barely overlap;
  umbrella  7 static windows, at = 0, 0.1, ..., 0.6, 4000 steps each: MBAR f(0.6) - f(0).
Printed per method: mean over seeds, its error, RMS error against the exact value, and how often the reported 95 %
interval contains it (umbrella: 4 blocks, so +- 3.18 block errors, Student t with 3 degrees of freedom). The fast pull is
the counter-example: its intervals are so wide that they still contain the exact value, and a single seed can land near
it by luck; what gives it away is `overlap` near 0 (and the RMS error, which needs the exact value).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

KX, KAPPA, L, REPLICAS = 40.0, 500.0, 0.6, 8
METHODS = ("slow", "fast", "umbrella")
T3 = 3.182          # 97.5 % point of Student t, 3 degrees of freedom
EXACT = 0.5 * KX * KAPPA / (KX + KAPPA) * L * L


def config(at, steps, seed, **extra):
    return {"system": {"loader": "analytic", "model": "harmonic", "kx": KX, "positions": [[0.0, 0.0, 0.0]]},
            "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
            "biases": [{"name": "trap", "kind": "harmonic", "cvs": ["x"], "kappa": KAPPA, "at": at}],
            "run": {"steps": steps, "segment_steps": 10, "checkpoint_every": 100, "platform": "Reference",
                    "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.002, "seed": seed}, **extra}


def one(out, seed, method):
    import yaml
    from om_sampling.analysis.umbrella import KB, analyse, load_windows
    from om_sampling.runtime.api import Job
    from om_sampling.runtime.smd import run as smd
    from om_sampling.spec import config_from_dict
    if method == "umbrella":
        dirs = []
        for k in range(7):
            d = os.path.join(out, f"window{k}")
            Job.from_config(config_from_dict(config(round(0.1 * k, 1), 4000, 10000 * seed + 5000 + k)), outdir=d).run()
            dirs.append(d)
        u = analyse(load_windows(dirs, 0.1), "x", KB * 300.0)
        d, e = u["f_k"][-1] - u["f_k"][0], u["f_k_err"][-1]
        res = {"dF": d, "ci95": [d - T3 * e, d + T3 * e]}
    else:
        steps = {"slow": 4000, "fast": 40}[method]
        p = os.path.join(out, f"{method}.yaml")
        with open(p, "w") as fh:
            yaml.safe_dump(config(0.0, steps, 10000 * seed, smd={
                "bias": "trap", "at_to": L, "steps": steps, "replicas": REPLICAS, "reverse": True,
                "start": "equilibrate", "equil_steps": 1000}), fh)
        b = smd(p, os.path.join(out, method))["bar"]
        res = {"dF": b["dF"], "ci95": b["dF_ci95"], "overlap": b["overlap"], "dissipation": b["dissipation_mean"]}
    with open(os.path.join(out, f"{method}.json"), "w") as fh:
        json.dump(res, fh, indent=1)


def summary(rows):
    out = {"exact_kJmol": EXACT, "seeds": len(rows)}
    for m in METHODS:
        v = np.array([r[m]["dF"] for r in rows])
        out[m] = {"mean": v.mean(), "se": v.std(ddof=1) / np.sqrt(len(v)), "rms_error": np.sqrt(np.mean((v - EXACT) ** 2)),
                  "covered": sum(r[m]["ci95"][0] <= EXACT <= r[m]["ci95"][1] for r in rows)}
        if "overlap" in rows[0][m]:
            out[m].update(overlap_median=np.median([r[m]["overlap"] for r in rows]),
                          dissipation_mean=np.mean([r[m]["dissipation"] for r in rows]))
    return {k: ({a: round(float(b), 4) for a, b in v.items()} if isinstance(v, dict) else v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("outdir")
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--workers", type=int, default=36)
    ap.add_argument("--one", nargs=2, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    where = {s: os.path.join(a.outdir, f"seed{s}") for s in range(1, a.seeds + 1)}
    if a.one is not None:
        return one(where[int(a.one[0])], int(a.one[0]), a.one[1])
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    todo = [(s, m) for m in METHODS for s in where if not os.path.exists(os.path.join(where[s], f"{m}.json"))]
    running = []
    while todo or running:
        while todo and len(running) < a.workers:
            s, m = todo.pop(0)
            os.makedirs(where[s], exist_ok=True)
            running.append(subprocess.Popen([sys.executable, __file__, a.outdir, "--seeds", str(a.seeds), "--one", str(s), m],
                                            env=env, stdout=open(os.path.join(where[s], f"{m}.log"), "w"),
                                            stderr=subprocess.STDOUT))
        time.sleep(0.2)
        if any(p.poll() not in (None, 0) for p in running):
            raise SystemExit(f"a run failed, see {a.outdir}/seed*/*.log")
        running = [p for p in running if p.poll() is None]
    r = summary([{m: json.load(open(os.path.join(w, f"{m}.json"))) for m in METHODS} for w in where.values()])
    with open(os.path.join(a.outdir, "summary.json"), "w") as fh:
        json.dump(r, fh, indent=1)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
