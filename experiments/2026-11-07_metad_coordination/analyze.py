"""Summary of run_batch.sh output (same two quantities as experiments/2026-11-05_metad_profile/analyze_rep.py):
loop = md_timing first -> last boundary wall / steps (ours; incl. Sidecar waits, commits, background checkpoints), or
plumed_coord_e2e's step(500)-loop median (PLUMED); job = run_s / steps (ours only). Also the CV range and hill count.
    python analyze.py RUNDIR"""
import json
import statistics
import sys
from pathlib import Path

import numpy as np

run = Path(sys.argv[1])
NS = lambda ms: 2e-6 * 86400e3 / ms
rows = {}
for d in sorted(p for p in run.iterdir() if p.is_dir()):
    if (d / "times.json").exists():
        t = json.load(open(d / "times.json"))
        md = [json.loads(l) for l in open(d / "md_timing.jsonl")]
        loop = (md[-1]["sample_sent"] - md[0]["sample_sent"]) * 1e3 / (md[-1]["step"] - md[0]["step"])
        s = np.loadtxt(d / "colvar.dat", comments="#")[:, 3]
        hills = sum(1 for _ in open(d / "sidecar" / "hills.jsonl"))
        rows.setdefault(t["backend"], []).append({"run": d.name, "loop_ms": loop, "job_ms": t["run_s"] * 1e3 / t["steps"],
                                                  "run_s": t["run_s"], "s_min": s.min(), "s_max": s.max(), "hills": hills})
    elif (d / "result.json").exists():
        r = json.load(open(d / "result.json"))
        key = f"plumed_t{r['plumed_threads']}"
        rows.setdefault(key, []).append({"run": d.name, "loop_ms": r["plumed_metad"]["ms_per_step_median"]})
        rows.setdefault(f"base({key})", []).append({"run": d.name, "loop_ms": r["base"]["ms_per_step_median"]})
summary = {}
for k, v in rows.items():
    for r in v:
        print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in r.items()})
    xs = [r["loop_ms"] for r in v]
    summary[k] = {"n": len(v), "loop_ms_median": statistics.median(xs), "loop_ms_min": min(xs), "loop_ms_max": max(xs),
                  "loop_ns_day": NS(statistics.median(xs))}
    if "job_ms" in v[0]:
        summary[k]["job_ms_median"] = statistics.median(r["job_ms"] for r in v)
        summary[k]["job_ns_day"] = NS(summary[k]["job_ms_median"])
print(json.dumps(summary, indent=1))
json.dump({"rows": rows, "summary": summary}, open(run / "summary.json", "w"), indent=1, default=float)
