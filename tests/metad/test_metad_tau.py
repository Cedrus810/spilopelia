"""MetaD tau (2026-12-16, TODOLIST 1215 H114) vs PLUMED METAD TAU (`plumed driver --noatoms` replay): the height
derived from tau = kT (gamma - 1) / tau * dt * PACE (tau 15 ps, gamma 8: h0 ~ 1.16 kJ/mol, near the 1.2 of the
HEIGHT cases, so the rounding bounds of test_metad_grid apply as they are), every hill / V / dV/ds as there; refusals:
both height and tau, tau without biasfactor, tau without run.timestep_ps."""
import math

import numpy as np
import pytest

from om_sampling.sidecar.methods.metad import KB_PLUMED, MetaDMethod
from om_sampling.spec import config_from_dict
from test_metad_grid import DT, PACE, _compare_with_plumed, _walk

pytestmark = [pytest.mark.plumed]


def _cfg(d=1, run=True, **over):
    cvs = [{"name": "phi", "kind": "torsion", "atoms": [4, 6, 8, 14]},
           {"name": "psi", "kind": "torsion", "atoms": [6, 8, 14, 16]}][:d]
    b = {"name": "mtd", "kind": "metad", "cvs": [c["name"] for c in cvs], "sigma": [0.35, 0.3][:d], "tau": 15.0,
         "pace": PACE, "grid_min": ["-pi"] * d, "grid_max": ["pi"] * d, "grid_bin": [60, 50][:d],
         "temperature": 300.0, "biasfactor": 8.0}
    b.update(over)
    raw = {"cvs": cvs, "biases": [b], "sidecar": {"method": "metad"}}
    if run:
        raw["run"] = {"timestep_ps": DT}
    return config_from_dict(raw)


@pytest.mark.parametrize("d", [1, 2])
def test_tau_matches_plumed(d):
    cfg = _cfg(d)
    m = MetaDMethod(cfg, {})
    assert m.height0 == pytest.approx(KB_PLUMED * 300.0 * 7.0 / 15.0 * DT * PACE, rel=1e-15)
    _compare_with_plumed(cfg, _walk(300, d, seed=71 + d), [2 * math.pi] * d, f"tau_d{d}")


def test_tau_refusals():
    with pytest.raises(ValueError, match="exactly one of height"):
        _cfg(height=1.2)
    with pytest.raises(ValueError, match="biasfactor"):
        _cfg(biasfactor=None)
    with pytest.raises(ValueError, match="timestep"):
        MetaDMethod(_cfg(run=False), {})
