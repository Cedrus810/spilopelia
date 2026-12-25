"""Trace a shot or path of runtime.committor / aimless / tps back to its starting frame (2026-12-22, plan 12-16 T148).

    PYTHONPATH=src python -m om_sampling.analysis.path_trace OUTDIR/{committor,aimless,tps}.json NUMBER

NUMBER: shot (committor, aimless) or trial (tps; -1 = the initial path). Prints a JSON list, newest first: one entry per
shot / trial on the way back (velocity seed, integrator seeds, outcomes, "stop" per trajectory, accepted, and which earlier
one its shooting point came from), then the initial-path shot (tps) and last the start record (runtime.path_start: file and
frame, and through analysis.select_frames the run, trajectory frame and step). Files written before 2026-12-22 lack the
links and are refused.
"""
from __future__ import annotations

import argparse
import json
import sys


def trace(path: str, number: int) -> list:
    with open(path) as fh:
        d = json.load(fh)
    if "start_record" not in d:
        raise ValueError(f"{path}: written before the provenance record existed (2026-12-22)")
    out, start = [], [{"start": d["start_record"]}]
    if "per_shot" in d:
        return [d["per_shot"][number]] + start
    key = "trial" if "trials" in d else "shot"
    log = {e[key]: e for e in d["log"]}
    while number is not None and number >= 0:
        e = log[number]
        out.append(e)
        number = e["path_from"] if key == "trial" else e["point_from"]["shot"]
    if key == "trial":
        out.append({"initial_path": d["initial"]})
    return out + start


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("file")
    ap.add_argument("number", type=int)
    a = ap.parse_args(argv)
    print(json.dumps(trace(a.file, a.number), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
