"""Which samples went into which bias update, and with what weight (2026-12-22, plan 12-16 ticket T153). No OpenMM, no torch.

    PYTHONPATH=src python -m om_sampling.analysis.update_ledger RUN [--updates] [--out ledger.json]

RUN = a run directory or its Sidecar's log directory (results.jsonl, samples.jsonl, hills.jsonl; one or several walkers).
One row per update, in the order the Sidecar made them: update_id, step, members [walker, step, weight, logweight, lag].
  weight, logweight   height and logweight of that walker's record in hills.jsonl (metad, opes...; None when the method has none,
                      e.g. the initial sample, which only sets the origin)
  lag                 newest step used so far - this step: > 0 when a walker's sample arrives after others have moved on (async)
Checks, reported and never acted on:
  missing      samples received at an update step (any step that occurs in results.jsonl) that no update used. At the end of a
               strict run that was cut they are the incomplete last round.
  duplicated   (walker, step) used by more than one update
  unsampled    used but not in samples.jsonl
  hills_only   records in hills.jsonl whose (walker, step) no update names
Per walker: samples, used, share of the summed weight, largest lag.
After a relaunch the Sidecar truncates its logs to the state it resumes from, so the files describe the surviving timeline only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def _rows(path: str) -> list:
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return [json.loads(ln) for ln in fh if ln.endswith("\n") and ln.strip()]       # a cut last line is not a record


def log_dir(run: str) -> str:
    for d in (run, os.path.join(run, "sidecar")):
        if os.path.exists(os.path.join(d, "results.jsonl")):
            return d
    raise FileNotFoundError(f"{run}: no results.jsonl here or in sidecar/")


def ledger(run: str) -> dict:
    d = log_dir(run)
    results, samples = _rows(os.path.join(d, "results.jsonl")), _rows(os.path.join(d, "samples.jsonl"))
    hills = {}
    for h in _rows(os.path.join(d, "hills.jsonl")):
        hills.setdefault((int(h.get("walker", 0)), int(h["step"])), []).append(h)
    updates, used, frontier = [], {}, None
    for r in results:
        frontier = r["step"] if frontier is None else max(frontier, r["step"])
        mem = []
        for w in r.get("walkers", [0]):                            # a single-walker Sidecar does not name its walker
            key = (int(w), int(r["step"]))
            used[key] = used.get(key, 0) + 1
            hs = hills.get(key, [])
            num = [h["height"] for h in hs if h.get("height") is not None]
            mem.append({"walker": key[0], "step": key[1], "weight": sum(num) if num else None,
                        "logweight": hs[0].get("logweight") if hs else None, "lag": frontier - key[1]})
        updates.append({"update_id": r["update_id"], "step": r["step"], "members": mem})
    steps = {k[1] for k in used}
    got = {(int(s.get("walker", 0)), int(s["step"])) for s in samples}
    per = {}
    for w in sorted({k[0] for k in got | set(used)}):
        m = [q for u in updates for q in u["members"] if q["walker"] == w]
        per[w] = {"samples": sum(k[0] == w for k in got), "used": len(m), "weight": sum(q["weight"] or 0.0 for q in m),
                  "max_lag": max((q["lag"] for q in m), default=None)}
    tot = sum(p["weight"] for p in per.values())
    for p in per.values():
        p["weight_share"] = p["weight"] / tot if tot else None
    return {"updates": updates, "walkers": per, "missing": sorted(k for k in got if k[1] in steps and k not in used),
            "duplicated": sorted(k for k, n in used.items() if n > 1), "unsampled": sorted(k for k in used if k not in got),
            "hills_only": sorted(k for k in hills if k not in used)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run")
    ap.add_argument("--updates", action="store_true", help="also print every update")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    r = ledger(a.run)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(r, fh, indent=1)
    if a.updates:
        for u in r["updates"]:
            print(json.dumps(u))
    print(json.dumps({"updates": len(r["updates"]), **{k: r[k] for k in ("walkers", "missing", "duplicated", "unsampled", "hills_only")}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
