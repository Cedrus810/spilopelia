"""Same-card comparison of the 1 ns runs on fulda (run_fulda/): per-block ms/step (median, min, max over blocks) and
whole-run wall time per step. Blocks: MOLINK / TorchForce = api.Job progress lines ("step N/500000 ... R steps/s",
every 10,000 steps; ms/step = 1000 / R); PLUMED / base = timing.jsonl chunks (5,000 / 10,000 steps). PLUMED chunks
1-2 are dropped (another window's jobs on fulda 16:08-16:18, see RESULTS). Whole run = run_s / 500,000 (api.Job:
includes minimisation, Sidecar start, checkpoints; PLUMED / base: integration loop only). -> run_fulda/compare_1ns.json
    python compare_1ns.py
"""
import json
import re
import statistics as st
from pathlib import Path

D = Path(__file__).resolve().parent / "run_fulda"
STEPS = 500000


def api_leg(name):
    txt = (D / f"{name}.log").read_text()
    rates = [float(m) for m in re.findall(r"step \d+/500000\s+version \d+\s+([\d.]+) steps/s", txt)]
    res = [json.loads(l) for l in txt.splitlines() if l.startswith("{")]
    ms = [1e3 / r for r in rates]
    return ms, res[-1]["run_s"]


def jsonl_leg(path, drop=0):
    rows = [json.loads(l) for l in (D / path).read_text().splitlines()]
    return [r["ms_per_step"] for r in rows[drop:]], sum(r["s"] for r in rows)


out = {}
for name, (ms, run_s) in {"base": jsonl_leg("base_H/timing.jsonl"),
                          "molink": api_leg("molink"),
                          "torch": api_leg("torch"),
                          "plumed": jsonl_leg("plumed_H/timing.jsonl", drop=2)}.items():
    med = st.median(ms)
    out[name] = {"blocks": len(ms), "ms_per_step_median": med, "min": min(ms), "max": max(ms),
                 "ns_per_day_median": 0.002 * 86400 / (med * 1e-3) * 1e-3,
                 "whole_run_ms_per_step": 1e3 * run_s / STEPS}
base = out["base"]["ms_per_step_median"]
for v in out.values():
    v["overhead_vs_base_ms"] = v["ms_per_step_median"] - base
    v["x_base"] = v["ms_per_step_median"] / base
mol = out["molink"]["ms_per_step_median"]
for v in out.values():
    v["x_molink"] = v["ms_per_step_median"] / mol
json.dump(out, open(D / "compare_1ns.json", "w"), indent=1)
print(f"{'leg':7s} {'blocks':>6s} {'ms/step med [min,max]':>26s} {'ns/day':>8s} {'+base ms':>9s} {'x molink':>9s} {'whole ms/step':>13s}")
for k, v in out.items():
    print(f"{k:7s} {v['blocks']:6d} {v['ms_per_step_median']:9.4f} [{v['min']:.4f}, {v['max']:.4f}] "
          f"{v['ns_per_day_median']:8.1f} {v['overhead_vs_base_ms']:+9.4f} {v['x_molink']:9.2f} {v['whole_run_ms_per_step']:13.4f}")
