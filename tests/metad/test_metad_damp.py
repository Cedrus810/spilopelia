"""MetaD dampfactor + calc_max_bias (2026-12-16, TODOLIST 1215 H115) vs PLUMED METAD DAMPFACTOR / CALC_MAX_BIAS
(`plumed driver --noatoms` replay): hills (heights), V(s_k) and the max bias after every sample, for well-tempered +
damped (1-D), damped only (2-D) and damped only with tau (1-D).

Bounds (rounding, derived as in test_metad_grid): tol_v = rounding_bound's V bound; the height carries
exp(-V(s)/(kT (gamma-1))) and exp(-Vmax/(kT damp)), so its relative error is at most tol_v / (kT (gamma - 1)) +
tol_v / (kT damp) + 4 eps; max bias: tol_v.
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
CASES = {"wt_damp": (1, {"height": 1.2, "biasfactor": 8.0, "dampfactor": 5.0}),
         "damp2": (2, {"height": 1.2, "dampfactor": 4.0}),
         "damp_tau": (1, {"tau": 10.0, "dampfactor": 6.0})}


def _cfg(d, extra):
    cvs = [{"name": "phi", "kind": "torsion", "atoms": [4, 6, 8, 14]},
           {"name": "psi", "kind": "torsion", "atoms": [6, 8, 14, 16]}][:d]
    b = {"name": "mtd", "kind": "metad", "cvs": [c["name"] for c in cvs], "sigma": [0.35, 0.3][:d], "pace": PACE,
         "grid_min": ["-pi"] * d, "grid_max": ["pi"] * d, "grid_bin": [60, 50][:d], "temperature": 300.0,
         "calc_max_bias": True, **extra}
    return config_from_dict({"cvs": cvs, "biases": [b], "sidecar": {"method": "metad"}, "run": {"timestep_ps": DT}})


@pytest.mark.parametrize("name", sorted(CASES))
def test_damp_matches_plumed(name):
    d, extra = CASES[name]
    cfg = _cfg(d, extra)
    bias = cfg.biases[0]
    n = 300
    cv = _walk(n, d, seed=81 + d)
    m = MetaDMethod(cfg, {})
    v_ours, mb = [], []
    for k in range(n):
        v_ours.append(m.grid.get_value(list(cv[k])))
        m.on_sample({"step": k * PACE, "sim_time_ps": k * PACE * DT, "cv": list(cv[k]), "update": True,
                     "initial": k == 0})
        mb.append(m.max_bias)
    steps = [k * PACE for k in range(n)]
    pl = metad_replay(os.path.join(OUT, "metad_damp", name), steps, [s * DT for s in steps], cv, list(bias.cvs),
                      [2 * math.pi] * d, bias, PACE, DT)
    H = pl["hills"]
    ours_h = np.array([h for _, _, _, h, _ in m.hills])
    assert len(H) == len(ours_h) == n - 1
    kt = KB_PLUMED * 300.0
    vmax = float(max(np.abs(pl["bias"]).max(), 1.0))
    tol_v, _ = rounding_bound(n, max(1.2, m.height0), vmax, d, extra.get("biasfactor") or 2.0)
    tol_h = (tol_v / (kt * (extra["biasfactor"] - 1)) if "biasfactor" in extra else 0.0) \
        + tol_v / (kt * extra["dampfactor"]) + 4 * EPS64
    dh = float((np.abs(H[:, -1] - ours_h) / ours_h).max())
    dv = float(np.abs(np.array(v_ours) - pl["bias"]).max())
    dm = float(np.abs(np.array(mb) - pl["maxbias"]).max())
    print(f"\n{name}: h0 {m.height0:.4f}, heights {ours_h.min():.4f}..{ours_h.max():.4f}; rel dh {dh:.1e} (bound "
          f"{tol_h:.1e}), dV {dv:.1e} (bound {tol_v:.1e}), dmaxbias {dm:.1e}; final max bias {mb[-1]:.3f}")
    assert dh <= tol_h and dv <= tol_v and dm <= tol_v
    assert ours_h.min() < 0.7 * ours_h.max()          # the damping (and WT) must actually lower the heights
    assert m.summary({bias.name: [0.0]})["max_bias"] == mb[-1]
