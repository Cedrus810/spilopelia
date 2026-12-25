"""site_match on the MOLINK leg (module 0.8.33, pcv_fn 7, 2026-12-23): TorchForce vs MOLINK, mixed and double, readout vs numpy
(_compare of test_molink_rmsd) for 1-12 sites, strengths 1-1e4, loose to crowded, next to a coordination CV; too many atoms -> NaN
on both legs; refusals. Needs OM_ES_MOLINK_BUILD and the 0.8.33 module."""
import os

import numpy as np
import pytest

from test_molink_groups import _legs
from test_molink_rmsd import BOX, _compare, _free_system

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]
N = 80


def _config(pbc, **p):
    from om_sampling.spec import config_from_dict
    g = dict({"r_on": 0.2, "r_off": 0.7}, **p)
    w = list(range(12, N))
    cvs = [{"name": "m4", "kind": "site_match", "atoms": [0, 1, 2, 3, w], **g},
           {"name": "m1", "kind": "site_match", "atoms": [5, w[:30]], **dict(g, strength=1.0)},
           {"name": "co", "kind": "coordination", "atoms": [[0, 1], [6, 7]], "r0": 0.6, "nn": 6},
           {"name": "m12", "kind": "site_match", "atoms": [*range(12), w], **dict(g, strength=1e4)},
           {"name": "m2", "kind": "site_match", "atoms": [40, 41, [0, 1, 2, 60, 61]], **dict(g, r_on=0.05, r_off=1.0, strength=1000.0)}]
    for c in cvs:
        c["pbc"] = pbc
    names = [c["name"] for c in cvs]
    return names, config_from_dict({"cvs": cvs, "biases": [{"name": "h", "kind": "harmonic", "cvs": names, "kappa": [40.0] * 5, "at": [0.3] * 5}]})


@pytest.mark.parametrize("periodic", [True, False])
def test_parity(periodic):
    names, cfg = _config(periodic, max_atoms=68)
    rng = np.random.default_rng(33 + periodic)
    frames = [rng.uniform(-1.0, 4.0, (N, 3)) if periodic else rng.normal(0, w, (N, 3)) for w in (0.15, 0.3, 0.6, 1.0) for _ in range(15)]
    box = BOX if periodic else None
    legs = _legs(cfg.cvs, cfg.biases, lambda: _free_system(N, periodic), None, periodic, box, frames[0])
    s = _compare(legs, frames, names, legs[("torch", "double")][0], box, use_pbc=periodic, tag="match")
    print("  ranges", dict(zip(names, zip(s.min(0).round(3), s.max(0).round(3)))))
    assert np.isfinite(s).all() and (np.ptp(s, axis=0) > 0.3).all() and s[:, 3].max() > (3 if periodic else 9)


def test_too_many_atoms():
    import openmm.unit as u
    names, cfg = _config(False, max_atoms=10)
    x = np.random.default_rng(1).normal(0, 0.15, (N, 3))
    legs = _legs(cfg.cvs, cfg.biases, lambda: _free_system(N, False), None, False, None, x)
    for key, leg in legs.items():
        ctx = leg[1]
        ctx.setPositions(x * u.nanometer)
        assert np.isnan(ctx.getState(getEnergy=True).getPotentialEnergy()._value), key


def test_refusals(monkeypatch):
    from om_sampling.runtime import molink_force as mf
    from om_sampling.spec.cv import CVSpec
    new = lambda: {"cv_kind": [], "cv_atoms": [], "cv_pbc": []}                                # noqa: E731
    g = {"r_on": 0.2, "r_off": 0.7}
    for c in (CVSpec("q", "site_match", ((0, 1), (5, 6)), True, g), CVSpec("q", "site_match", (0, (5, 6)), True, dict(g, max_atoms=200))):
        with pytest.raises(ValueError, match="use force_backend torch"):
            mf._cv_entries(new(), ["q"], {"q": c}, False)
    monkeypatch.setattr(mf, "module_version", lambda path=None: (0, 8, 32))
    with pytest.raises(RuntimeError, match="needs ost_geom_bias >= 0.8.33"):
        mf._cv_entries(new(), ["q"], {"q": CVSpec("q", "site_match", (0, (5, 6)), True, g)}, False)
