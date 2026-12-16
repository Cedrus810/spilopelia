"""OPES calc_work (2026-12-16, TODOLIST 1215 H107) vs PLUMED OPES_METAD CALC_WORK (`plumed driver --noatoms` replay,
diagnostics.opes_replay): the accumulated work after every deposition, on a 1-D periodic and a 2-D non-periodic walk.
Tolerance as test_opes_replay (global rule §8): the rounding noise of the same method with the kernel sum reversed,
x10, floor 64 eps of the scale. Also: the results-log summary carries it; it is absent without calc_work.
"""
import math
import os

import numpy as np
import pytest

from conftest import EPS64, OUT
from om_sampling.diagnostics.plumed_driver import opes_replay
from om_sampling.sidecar.methods.opes import OPESMethod
from test_opes_replay import DT, PACE, _config, _Reversed, _walk

pytestmark = [pytest.mark.plumed]
CASES = {"w1": (1, True, {"sigma": [0.3], "barrier": 20.0, "calc_work": True}, 300, 41),
         "w2": (2, False, {"sigma": [0.08, 0.06], "barrier": 25.0, "calc_work": True}, 250, 42)}


def _work(cfg, cv, cls=OPESMethod):
    m = cls(cfg, {})
    out = []
    for k in range(len(cv)):
        m.on_sample({"step": k * PACE, "sim_time_ps": k * PACE * DT, "cv": list(cv[k]), "update": True,
                     "initial": k == 0})
        out.append(m.last["work"] if (k > 0 and m.last) else 0.0)
    return np.array(out), m


@pytest.mark.parametrize("name", sorted(CASES))
def test_calc_work_matches_plumed(name):
    d, periodic, extra, n, seed = CASES[name]
    cfg = _config(d, periodic, extra)
    bias = cfg.biases[0]
    cv = _walk(n, d, periodic, seed)
    w, m = _work(cfg, cv)
    wr, _ = _work(cfg, cv, _Reversed)
    steps = [k * PACE for k in range(n)]
    pl = opes_replay(os.path.join(OUT, "opes_work", name), steps, [s * DT for s in steps], cv, list(bias.cvs),
                     [2 * math.pi if periodic else 0.0] * d, bias, PACE, DT)
    pw = pl["colvar"][:, -1]
    scale = max(1.0, float(np.abs(w).max()))
    noise = float(np.abs(w - wr).max())
    tol = max(10 * noise, 64 * EPS64 * scale)
    diff = float(np.abs(pw - w).max())
    print(f"\n{name}: final work {w[-1]:.6f} kJ/mol (PLUMED {pw[-1]:.6f}); max diff {diff:.2e}, noise {noise:.1e}, "
          f"tol {tol:.1e}")
    assert diff <= tol
    assert m.summary({bias.name: {}})["work"] == {"0": w[-1]}


def test_no_work_without_flag():
    d, periodic, extra, n, seed = CASES["w1"]
    cfg = _config(d, periodic, {k: v for k, v in extra.items() if k != "calc_work"})
    m = OPESMethod(cfg, {})
    for k, x in enumerate(_walk(20, d, periodic, seed)):
        m.on_sample({"step": k * PACE, "sim_time_ps": k * PACE * DT, "cv": list(x), "update": True, "initial": k == 0})
    assert "work" not in m.last and "work" not in m.summary({cfg.biases[0].name: {}})
