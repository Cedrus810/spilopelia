"""MetaD calc_rct (2026-12-16, TODOLIST 1215 H109) vs PLUMED METAD CALC_RCT (`plumed driver --noatoms` replay):
c(t) after every sample (well-tempered 1-D / 2-D periodic, non-well-tempered 1-D, rct_ustride 3), and the restart
recomputation.

Bound (rounding, derived, not fitted): rct = kT ln Z0 - kT ln ZV + Vmax has |d rct / d V_t| summing to at most
kT (m_F + m_FV) = (gamma + 1) / (gamma - 1) (1 for non-WT) over the grid nodes, so a node error tol_v (the grid
rounding bound of test_metad_grid.rounding_bound) moves it by at most that factor x tol_v; the two sums of N positive
terms add 2 N eps relative each (kT x 4 N eps), and the log / exp a few eps of |rct|.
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


def _config(d, biasfactor, ustride=None):
    cvs = [{"name": "phi", "kind": "torsion", "atoms": [4, 6, 8, 14]},
           {"name": "psi", "kind": "torsion", "atoms": [6, 8, 14, 16]}][:d]
    b = {"name": "mtd", "kind": "metad", "cvs": [c["name"] for c in cvs], "sigma": [0.35, 0.3][:d], "height": 1.2,
         "pace": PACE, "grid_min": ["-pi"] * d, "grid_max": ["pi"] * d, "grid_bin": [60, 50][:d],
         "temperature": 300.0, "calc_rct": True}
    if biasfactor is not None:
        b["biasfactor"] = biasfactor
    if ustride is not None:
        b["rct_ustride"] = ustride
    return config_from_dict({"cvs": cvs, "biases": [b], "sidecar": {"method": "metad"}})


@pytest.mark.parametrize("d,biasfactor,ustride", [(1, 8.0, None), (2, 6.0, None), (1, None, None), (1, 10.0, 3)])
def test_rct_matches_plumed(d, biasfactor, ustride):
    cfg = _config(d, biasfactor, ustride)
    bias = cfg.biases[0]
    n = 300
    cv = _walk(n, d, seed=31 + d)
    m = MetaDMethod(cfg, {})
    ours = []
    for k in range(n):
        m.on_sample({"step": k * PACE, "sim_time_ps": k * PACE * DT, "cv": list(cv[k]), "update": True,
                     "initial": k == 0})
        ours.append(m.rct)
    ours = np.array(ours)
    steps = [k * PACE for k in range(n)]
    pl = metad_replay(os.path.join(OUT, "metad_rct", f"d{d}_bf{biasfactor}_u{ustride}"), steps,
                      [s * DT for s in steps], cv, list(bias.cvs), [2 * math.pi] * d, bias, PACE, DT)
    kt = KB_PLUMED * 300.0
    tol_v, _ = rounding_bound(n, 1.2, float(np.abs(m.grid.value).max()), d, biasfactor or 2.0)
    fac = (biasfactor + 1) / (biasfactor - 1) if biasfactor else 1.0
    tol = fac * tol_v + kt * 4 * m.grid.value.size * EPS64 + 8 * EPS64 * float(np.abs(ours).max())
    diff = float(np.abs(pl["rct"] - ours).max())
    changes = int(np.count_nonzero(np.diff(ours)))
    print(f"\nd={d} bf={biasfactor} ustride={ustride}: final rct {ours[-1]:.6f} (PLUMED {pl['rct'][-1]:.6f}); max diff "
          f"{diff:.2e}, bound {tol:.1e}; rct changed {changes} times")
    assert diff <= tol
    if ustride:
        assert changes <= (n - 1) // ustride + 1
    st = m.state()
    m2 = MetaDMethod(cfg, {})
    m2.load(st)
    assert m2.rct == m.compute_rct() or abs(m2.rct - m.rct) <= 1e-12 * max(1.0, abs(m.rct))
    assert m.summary({bias.name: [0.0]})["rct"] == m.rct
