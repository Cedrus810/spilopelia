"""analysis.imetad (2026-12-16, TODOLIST 1215 H11): infrequent-MetaD rescaled times and the Poisson check.

Exact: rescaled_time on a 4-frame series. Statistics: 300 exponential first-passage times (tau 5 ps) with zero bias,
40 % of runs right-censored at 6 ps: the censored MLE recovers tau within 4 of its own standard errors; KS p-value
on 300 uncensored exponential times > 1e-3 (a false alarm in 0.1 % of seeds; fixed seed here). End to end: two short
WT-MetaD runs on the analytic double well (api, Reference) from x = -0.5 with target x > 0.3: alpha >= 1 for every
run (V >= 0) and the JSON is complete.
"""
import math

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]


def test_rescaled_time_exact():
    from om_sampling.analysis.imetad import rescaled_time
    t = np.array([0.0, 1.0, 2.0, 3.0])
    v = np.array([0.0, math.log(2), math.log(3), 0.0])
    assert rescaled_time(t, v, np.array([False, False, False, True])) == (3.0, 6.0, True)
    assert rescaled_time(t, v, np.zeros(4, bool)) == (3.0, 6.0, False)     # censored: all frames, last dt = 0


def test_censored_mle_and_ks():
    from om_sampling.analysis.imetad import summarize
    rng = np.random.default_rng(12)
    T = rng.exponential(5.0, 300)
    rows = [(min(t, 6.0), min(t, 6.0), bool(t < 6.0)) if k % 5 < 2 else (t, t, True) for k, t in enumerate(T)]
    s = summarize(rows)
    print(f"  censored: tau {s['tau_ps']:.2f} +- {s['tau_se_ps']:.2f} (exact 5), events {s['events']}/{s['runs']}")
    assert abs(s["tau_ps"] - 5.0) < 4 * s["tau_se_ps"]
    s2 = summarize([(t, t, True) for t in T])
    print(f"  uncensored: tau {s2['tau_ps']:.2f}, KS p {s2['ks_pvalue']:.3f}")
    assert s2["ks_pvalue"] > 1e-3 and s2["alpha_mean"] == 1.0


def test_imetad_on_api_runs(tmp_path):
    from om_sampling.analysis.imetad import run
    from om_sampling.analysis.opes_dg import parse_state
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    dirs = []
    for seed in (1, 2):
        raw = {"system": {"loader": "analytic", "model": "doublewell", "positions": [[-0.5, 0, 0]]},
               "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
               "biases": [{"name": "m", "kind": "metad", "cvs": ["x"], "sigma": 0.05, "height": 0.5, "pace": 200,
                           "biasfactor": 8.0, "temperature": 300.0, "grid_min": -1.2, "grid_max": 1.2,
                           "grid_bin": 240}],
               "sidecar": {"method": "metad", "update_stride": 1},
               "run": {"steps": 10000, "segment_steps": 200, "checkpoint_every": 10, "platform": "Reference",
                       "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.002, "seed": seed}}
        d = tmp_path / f"i{seed}"
        Job.from_config(config_from_dict(raw), outdir=str(d)).run()
        dirs.append(str(d))
    r = run(dirs, parse_state("B:x=0.3,2"))
    print("  api:", [(round(p["t_md_ps"], 1), round(p["tau_phys_ps"], 1), p["event"]) for p in r["per_run"]])
    assert all(p["alpha"] >= 1.0 for p in r["per_run"]) and r["summary"]["runs"] == 2
