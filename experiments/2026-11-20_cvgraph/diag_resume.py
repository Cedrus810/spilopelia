"""Discriminating check for the failed test_s1_api_resume_bitwise (2026-11-20, fulda): is the ala2 api.Job resume
mismatch caused by S1 (merged MOLINKForce) or is the ala2 PME CUDA run not reproducible at all?
  a) merged, two independent uninterrupted runs 0 -> 400: identical?
  b) unmerged (cv_sharing false), 0 -> 200 -> 400 vs 0 -> 400: identical?
  c) merged, same as b)
Output under diag_resume/ (removed and rebuilt each run)."""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests", "molink"))
from test_molink_cvgraph import _ala2_raw, _job_run   # noqa: E402

from om_sampling.sidecar.state_store import default_workdir, remove_workdir   # noqa: E402

BASE = os.path.join(HERE, "diag_resume")
shutil.rmtree(BASE, ignore_errors=True)


def d(name):
    p = os.path.join(BASE, name)
    remove_workdir(default_workdir(os.path.join(p, "sidecar")))
    return p


def colvar(p):
    return open(os.path.join(p, "colvar.dat")).read().splitlines()


def first_diff(x, y):
    for i, (a, b) in enumerate(zip(x, y)):
        if a != b:
            return i, a, b
    return None


out = {}
a1, a2 = d("a_once1"), d("a_once2")
_job_run(_ala2_raw(400), a1, 400)
_job_run(_ala2_raw(400), a2, 400)
out["a_merged_two_uninterrupted_identical"] = colvar(a1) == colvar(a2)
out["a_first_diff"] = first_diff(colvar(a1), colvar(a2))
for tag, sharing in (("b_unmerged", False), ("c_merged", None)):
    o, t = d(f"{tag}_once"), d(f"{tag}_twice")
    _job_run(_ala2_raw(400, sharing=sharing), o, 400)
    _job_run(_ala2_raw(200, sharing=sharing), t, 200)
    _job_run(_ala2_raw(400, sharing=sharing), t, 400)
    out[f"{tag}_resume_identical"] = colvar(o) == colvar(t)
    out[f"{tag}_first_diff"] = first_diff(colvar(o), colvar(t))
for k, v in out.items():
    print(k, v, flush=True)
json.dump(out, open(os.path.join(HERE, "diag_resume.json"), "w"), indent=1)
for p in os.listdir(BASE):
    remove_workdir(default_workdir(os.path.join(BASE, p, "sidecar")))
print("DIAG_DONE")
