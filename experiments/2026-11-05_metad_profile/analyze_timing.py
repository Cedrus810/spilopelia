"""Join md_timing.jsonl and sidecar/timing.jsonl (same host, time.monotonic) and split each strict RESULT wait."""
import json
import statistics
import sys
from pathlib import Path

run = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / "run_timing")
md = {d["step"]: d for d in map(json.loads, open(run / "md_timing.jsonl"))}
sc = {}
for d in map(json.loads, open(run / "sidecar" / "timing.jsonl")):
    sc[d["step"]] = d
hills = [json.loads(l) for l in open(run / "sidecar" / "hills.jsonl")]
nker = {h["step"]: h.get("nker", 0) for h in hills}
ms = lambda a, b: (b - a) * 1e3
cols = [("ipc_in", "sample_sent", "recv"), ("decode+ack", "recv", "dispatched"), ("queue", "dispatched", "lane_start"),
        ("on_sample", "lane_start", "on_sample_done"), ("prepare", "on_sample_done", "prepare_done"),
        ("cmp+summary+emit", "prepare_done", "emitted"), ("io_send(encode)", "emitted", "sent"),
        ("ipc_out+decode", "sent", "result_in"), ("commit(set_values)", "result_in", "committed")]
rows = []
print(f"{'step':>6s} {'nker':>4s} {'step1':>6s} {'wait':>7s} " + " ".join(f"{c[0]:>17s}" for c in cols))
for step in sorted(md):
    m, s = md[step], sc.get(step)
    if s is None or "sent" not in s:
        continue
    t = {**m, **{k: v for k, v in s.items() if k not in ("step", "seq", "incarnation")}}
    r = {"step": step, "nker": nker.get(step, 0), "step1": ms(m["sample_sent"], m["step1_returned"]),
         "wait": ms(m["wait_start"], m["result_in"])}
    for name, a, b in cols:
        r[name] = ms(t[a], t[b])
    rows.append(r)
    print(f"{step:6d} {r['nker']:4d} {r['step1']:6.2f} {r['wait']:7.2f} " + " ".join(f"{r[c[0]]:17.2f}" for c in cols))
if rows:
    last = rows[len(rows) // 2:]
    print("\nmedian over the second half (ms):",
          {k: round(statistics.median(r[k] for r in last), 2) for k in ["nker", "step1", "wait"] + [c[0] for c in cols]})
