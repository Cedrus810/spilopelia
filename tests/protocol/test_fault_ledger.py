"""T153 (2026-12-22, plan 12-16): several walker processes and one shared Sidecar process under faults, started by the real launcher
(no GPU, no MD). After every case the ledger (analysis.update_ledger) must show each walker's sample of each update step used
exactly once and with the right weight:
  strict   the hills equal MetaDMethod.on_round in this process on the same rounds (test_multiwalker._expected)
  async    the heights equal a fresh MetaDMethod fed one sample at a time in the order the log records
Faults: a slow walker, a message sent four times, a lost connection, a table from before a reconnect arriving late, kill -9 of a
walker (the launcher stops everything, the same command resumes), kill -9 of the Sidecar, and all of them in one run."""
import json
import os
import shutil
import sys

import pytest

import test_multiwalker as T
from conftest import OUT
from om_sampling.analysis.update_ledger import ledger

pytestmark = [pytest.mark.cpu, pytest.mark.crash]
HERE = os.path.dirname(os.path.abspath(__file__))
CASES = {"none": {}, "slow": {"slow": {"2": 0.03}}, "duplicate": {"duplicate": [[0, 60], [1, 100], [1, 110]]},
         "disconnect": {"disconnect": [[1, 60], [2, 90]]}, "stale": {"stale": [[0, 100]]}, "kill_walker": {"kill": [[1, 130]]},
         "kill_sidecar": {"kill_sidecar": 130}}
CASES["all"] = {k: v for c in CASES.values() for k, v in c.items()}
CASES["all"]["kill_sidecar"] = 170                                     # after the resume from step 120


@pytest.mark.parametrize("mode", ["strict", "async"])
@pytest.mark.parametrize("case", list(CASES))
def test_every_sample_once(case, mode):
    from om_sampling.runtime.multiwalker import run_walkers
    out = os.path.join(OUT, "fault_ledger", f"{case}_{mode}")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    with open(os.path.join(out, "faults.json"), "w") as fh:
        json.dump(CASES[case], fh)
    log, rcs = [], []
    for k in range(3):
        rcs.append(run_walkers(T._cfg(), T.NW, out, lambda w, ep, res: [sys.executable, os.path.join(HERE, "fault_walker.py"), str(w), ep, str(res), out, mode, os.path.join(out, "faults.json")],
                               run_id="mw", endpoint=f"ipc://@om_es_test/fl/{case}_{mode}/{os.getpid()}/{k}", poll_s=0.05, log=log.append))
        if rcs[-1] == 0:
            break
    walkers = [open(os.path.join(out, f"w{w}", "walker.log")).read() for w in range(T.NW)]
    assert rcs[-1] == 0 and len(rcs) == 1 + ("kill" in CASES[case]), (rcs, log[-6:], [w[-600:] for w in walkers])
    r = ledger(out)
    steps = [s for s in range(0, T.TOTAL + 1, T.N) if T._upd(s)]
    assert sorted((q["walker"], q["step"]) for u in r["updates"] for q in u["members"]) == sorted((w, s) for w in range(T.NW) for s in steps)
    assert not r["missing"] and not r["duplicated"] and not r["unsampled"] and not r["hills_only"]
    hills = [json.loads(ln) for ln in open(os.path.join(out, "sidecar", "hills.jsonl"))]
    weight = {(q["walker"], q["step"]): q["weight"] for u in r["updates"] for q in u["members"]}
    if mode == "strict":
        ref = T._expected()[0]
        assert T._key(hills) == ref and all(len(u["members"]) == T.NW for u in r["updates"])
    else:
        from om_sampling.sidecar.methods.metad import MetaDMethod
        m = MetaDMethod(T._cfg(), {})
        for h in hills:
            m.on_round([{"step": h["step"], "sim_time_ps": h["time_ps"], "cv": T._cv(h["walker"], h["step"]), "update": True, "initial": False,
                         "walker_id": h["walker"]}], rescale=False)
        ref = [(h[0], h[2], h[3], h[4]) for h in m.hills]
        assert T._key(hills) == ref
    assert all(weight[(w, s)] == pytest.approx(h, abs=0) for s, _, h, w in ref) and all(weight[(w, 0)] is None for w in range(T.NW))
    if "slow" in CASES[case] and mode == "async":
        assert r["walkers"][2]["max_lag"] > 0
    if "stale" in CASES[case]:
        assert "stale table ignored" in walkers[0]
    print(f"  {case} {mode}: runs {len(rcs)}, largest lag per walker {[p['max_lag'] for p in r['walkers'].values()]}, weight shares "
          f"{[round(p['weight_share'], 3) for p in r['walkers'].values()]}")


def test_ledger_reports_what_is_wrong(tmp_path):
    def put(name, rows):
        (tmp_path / name).write_text("".join(json.dumps(q) + "\n" for q in rows))
    put("results.jsonl", [{"step": 20, "walkers": [0, 1], "update_id": 1}, {"step": 40, "walkers": [0], "update_id": 2}, {"step": 20, "walkers": [0], "update_id": 3}])
    put("samples.jsonl", [{"walker": 0, "step": 20}, {"walker": 0, "step": 30}, {"walker": 1, "step": 40}, {"walker": 0, "step": 40}])
    put("hills.jsonl", [{"walker": 0, "step": 20, "height": 1.0}, {"walker": 2, "step": 20, "height": 1.0}])
    r = ledger(str(tmp_path))
    assert (r["missing"], r["duplicated"], r["unsampled"], r["hills_only"]) == ([(1, 40)], [(0, 20)], [(1, 20)], [(2, 20)])
    assert r["updates"][2]["members"][0]["lag"] == 20
