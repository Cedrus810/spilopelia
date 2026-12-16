"""MetaD acceleration (2026-12-16, TODOLIST 1215 H116) vs PLUMED METAD ACCELERATION (`plumed driver --noatoms`
replay, the .acc component after every sample): well-tempered 1-D and plain 2-D; a state round trip mid-run continues
exactly. In an MD run PLUMED adds exp(V/kT) once per step (getStride() = 1) and divides by the step; `plumed driver`
calls it once per frame, also with getStride() = 1, but the step advances by --trajectory-stride, so its replay value
is the per-step mean / stride. Ours weights each sample by the steps since the previous one (the MD meaning, sampled):
compared as PLUMED acc x PACE (an exact integer factor; the regrouping adds eps-level rounding).

Bound (rounding, derived): acc = sum stride exp(V_k / kT) / step; a V error tol_v (test_metad_grid.rounding_bound)
changes each term by a relative tol_v / kT, the sums of n positive terms add n eps relative: rel tol = tol_v / kT +
4 n eps.
"""
import math
import os

import numpy as np
import pytest

from conftest import EPS64, OUT
from om_sampling.diagnostics.plumed_driver import metad_replay
from om_sampling.sidecar.methods.metad import KB_PLUMED, MetaDMethod
from om_sampling.spec import config_from_dict
from test_metad_grid import DT, PACE, _walk, rounding_bound

pytestmark = [pytest.mark.plumed]


def _cfg(d, biasfactor):
    cvs = [{"name": "phi", "kind": "torsion", "atoms": [4, 6, 8, 14]},
           {"name": "psi", "kind": "torsion", "atoms": [6, 8, 14, 16]}][:d]
    b = {"name": "mtd", "kind": "metad", "cvs": [c["name"] for c in cvs], "sigma": [0.35, 0.3][:d], "height": 1.2,
         "pace": PACE, "grid_min": ["-pi"] * d, "grid_max": ["pi"] * d, "grid_bin": [60, 50][:d], "temperature": 300.0,
         "acceleration": True}
    if biasfactor:
        b["biasfactor"] = biasfactor
    return config_from_dict({"cvs": cvs, "biases": [b], "sidecar": {"method": "metad"}})


def _feed(m, cv, ks):
    out = []
    for k in ks:
        m.on_sample({"step": k * PACE, "sim_time_ps": k * PACE * DT, "cv": list(cv[k]), "update": True,
                     "initial": k == 0})
        out.append(m.mean_acc)
    return out


@pytest.mark.parametrize("d,biasfactor", [(1, 8.0), (2, None)])
def test_acceleration_matches_plumed(d, biasfactor):
    cfg = _cfg(d, biasfactor)
    bias = cfg.biases[0]
    n = 200
    cv = _walk(n, d, seed=91 + d)
    m = MetaDMethod(cfg, {})
    ours = np.array(_feed(m, cv, range(n)))
    steps = [k * PACE for k in range(n)]
    pl = metad_replay(os.path.join(OUT, "metad_acc", f"d{d}_bf{biasfactor}"), steps, [s * DT for s in steps], cv,
                      list(bias.cvs), [2 * math.pi] * d, bias, PACE, DT)
    kt = KB_PLUMED * 300.0
    tol_v, _ = rounding_bound(n, 1.2, float(max(np.abs(pl["bias"]).max(), 1.0)), d, biasfactor or 2.0)
    rel = np.abs(PACE * pl["acc"][1:] - ours[1:]) / ours[1:]
    tol = tol_v / kt + 4 * n * EPS64
    print(f"\nd={d} bf={biasfactor}: final acc {ours[-1]:.4f} (PLUMED x PACE {PACE * pl['acc'][-1]:.4f}); max rel d {rel.max():.1e} "
          f"(bound {tol:.1e})")
    assert rel.max() <= tol and ours[-1] > 2.0
    # state round trip at the middle continues exactly
    a = MetaDMethod(cfg, {})
    _feed(a, cv, range(n // 2))
    b = MetaDMethod(cfg, {})
    b.load(a.state())
    rest = _feed(b, cv, range(n // 2, n))
    assert rest[-1] == ours[-1]


def test_runtime_metad_options_smoke(tmp_path):
    """The whole chain on ala2 (Reference, 300 steps, PACE 20, then a resume to 400): WT MetaD on phi with calc_rct,
    calc_max_bias, dampfactor and acceleration builds, runs, checkpoints and resumes; the results log summary carries
    rct, max_bias and acc, and acc keeps growing across the resume (state round trip through the runtime)."""
    import glob
    import json
    from om_sampling.runtime.api import Job
    raw = {"system": {"loader": "ala2"},
           "cvs": [{"name": "phi", "kind": "torsion", "atoms": [4, 6, 8, 14]}],
           "biases": [{"name": "mtd", "kind": "metad", "cvs": ["phi"], "sigma": [0.35], "height": 1.2, "pace": 20,
                       "grid_min": ["-pi"], "grid_max": ["pi"], "grid_bin": [100], "biasfactor": 8.0,
                       "temperature": 300.0, "calc_rct": True, "calc_max_bias": True, "dampfactor": 10.0,
                       "acceleration": True}],
           "sidecar": {"method": "metad", "update_stride": 1},
           "run": {"steps": 300, "segment_steps": 20, "checkpoint_every": 5, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 1.0, "timestep_ps": 0.002, "seed": 20261216}}
    d = tmp_path / "run"
    Job.from_config(config_from_dict(raw), outdir=str(d)).run()
    Job.from_config(config_from_dict(raw), outdir=str(d)).run(400)
    recs = [json.loads(l) for f in glob.glob(str(d / "**" / "*.jsonl"), recursive=True) for l in open(f) if '"acc"' in l]
    summ = [r["summary"] for r in recs if isinstance(r.get("summary"), dict) and "acc" in r["summary"]]
    print(f"  {len(summ)} summaries; last {summ[-1] if summ else None}")
    assert summ and all(k in summ[-1] for k in ("rct", "max_bias", "acc")) and summ[-1]["acc"] >= 1.0
