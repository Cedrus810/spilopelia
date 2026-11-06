"""Summarise runs/20261107_rep (run_fulda_rep.sh). Two quantities, reported separately (not mixed):

  loop  = MD integration loop of ours, from md_timing.jsonl: (sample_sent at the last boundary - sample_sent at the
          first boundary) / steps between them. Contains integration, boundary readout, Sidecar wait, table commit
          and the (background) checkpoints every 10,000 steps; no startup / minimise / shutdown.
          Comparable to plumed_e2e's steady-state ms/step (its loop: step(500) calls, no checkpoint, HILLS output).
  job   = run_s / steps: the whole job.run wall time incl. startup, minimisation, Sidecar launch / shutdown.
          No PLUMED counterpart (plumed_e2e does not time its setup).

    python analyze_rep.py RUNDIR
"""
import json
import statistics
import sys
from pathlib import Path

run = Path(sys.argv[1])
NS_DAY = lambda ms: 2e-6 * 86400e3 / ms   # 2 fs per step, ms/step -> ns/day
rows = {"molink": [], "torch": [], "plumed": [], "base": []}
for d in sorted(run.iterdir(), key=lambda p: p.name):
    if not d.is_dir():
        continue
    if d.name.endswith("_ck20_async") and (d / "times.json").exists():
        t = json.load(open(d / "times.json"))
        md = [json.loads(l) for l in open(d / "md_timing.jsonl")]
        a, b = md[0], md[-1]
        loop = (b["sample_sent"] - a["sample_sent"]) * 1e3 / (b["step"] - a["step"])
        seg = [(y["sample_sent"] - x["sample_sent"]) * 1e3 / (y["step"] - x["step"]) for x, y in zip(md, md[1:])]
        rows[t["backend"]].append({"run": d.name, "loop_ms": loop, "seg_median_ms": statistics.median(seg),
                                   "seg_max_ms": max(seg), "job_ms": t["run_s"] * 1e3 / t["steps"],
                                   "run_s": t["run_s"], "setup_s": t["setup_s"],
                                   "fixed_s": t["run_s"] - loop * t["steps"] / 1e3})
    elif d.name.endswith("_plumed_t8") and (d / "result.json").exists():
        r = json.load(open(d / "result.json"))
        rows["plumed"].append({"run": d.name, "loop_ms": r["plumed_metad"]["ms_per_step_median"]})
        rows["base"].append({"run": d.name, "loop_ms": r["base"]["ms_per_step_median"]})

out = {}
for k, v in rows.items():
    for r in v:
        print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in r.items()})
    if not v:
        continue
    s = {"n": len(v)}
    for q in ("loop_ms", "job_ms", "fixed_s", "setup_s"):
        xs = [r[q] for r in v if q in r]
        if xs:
            s[q] = {"median": statistics.median(xs), "min": min(xs), "max": max(xs)}
    s["loop_ns_day_median"] = NS_DAY(s["loop_ms"]["median"])
    if "job_ms" in s:
        s["job_ns_day_median"] = NS_DAY(s["job_ms"]["median"])
    out[k] = s
print(json.dumps(out, indent=1))
json.dump({"rows": rows, "summary": out}, open(run / "summary.json", "w"), indent=1)
