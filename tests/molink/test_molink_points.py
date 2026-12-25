"""CVs that got their MOLINK leg on 2026-12-23 (module 0.8.32: cv_kind 22-43, pcv_fn 4 / 5 / 6): dipole, point_distance, plane_angle,
puckering (5- and 6-ring), min_distance.

  1. every component, atoms and groups, a combine and an older CV next to them; periodic triclinic (random positions over several cells) and
     non-periodic, 100 random frames: TorchForce vs MOLINK, mixed and double, and readout vs numpy (_compare of test_molink_rmsd);
  2. min_distance with beta 500 nm (exp(beta / r) overflows without the shift), 60 x 50 pairs, several blocks of pairs;
  3. an older module refuses each of them by name.
Needs OM_ES_MOLINK_BUILD and the 0.8.32 module (OM_ES_MOLINK_MODULES or build/molink) for 1 and 2.
"""
import os

import numpy as np
import pytest

from test_molink_groups import _legs
from test_molink_rmsd import BOX, _compare, _free_system

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]
N = 14
Q = [0.5, -0.8, 0.3, 0.4, -0.2, 1.0]


def _config(pbc):
    from om_sampling.spec import config_from_dict
    g = [[8, 9, 12], [10, 11]]
    cvs = [{"name": f"dip{c}", "kind": "dipole", "atoms": [0, 3, 5, 7, 9, 2], "charges": Q, "component": c} for c in ("norm", "x", "y", "z")]
    cvs += [{"name": f"pt{c}", "kind": "point_distance", "atoms": [a], "point": [0.2, -0.1, 0.35], "component": c}
            for c, a in (("norm", 4), ("x", g[0]), ("y", 1), ("z", g[1]))]
    cvs += [{"name": "ptgeo", "kind": "point_distance", "atoms": [g[0]], "center": "geometric", "point": [0.1, 0.1, 0.1], "component": "norm"},
            {"name": "pla", "kind": "plane_angle", "atoms": [0, 1, 2, 3, 4, 5], "component": "angle"},
            {"name": "plg", "kind": "plane_angle", "atoms": [6, g[0], 7, g[1], 13, 2], "component": "angle"},
            {"name": "plq", "kind": "plane_angle", "atoms": [1, 3, g[1], 5, 7, 9], "component": "acute"}]
    cvs += [{"name": f"p5{c}", "kind": "puckering", "atoms": [0, 1, 2, 3, 4], "component": c} for c in ("phs", "amp", "Zx", "Zy")]
    cvs += [{"name": f"p6{c}", "kind": "puckering", "atoms": [5, 6, 7, 8, 9, 10], "component": c}
            for c in ("qx", "qy", "qz", "phi", "theta", "amplitude")]
    cvs += [{"name": f"md{t[:3]}", "kind": "min_distance", "atoms": [[0, 1, 2], [6, 7, 8, 9]], "beta": b, "type": t}
            for t, b in (("min", 5.0), ("alt_min", 12.0), ("max", 0.3))]
    cvs += [{"name": "coord", "kind": "coordination", "atoms": [[0, 1], [6, 7]], "r0": 0.6, "nn": 6},
            {"name": "phi", "kind": "torsion", "atoms": [0, 1, 2, 3]}]
    for c in cvs:
        c["pbc"] = pbc
    cvs.append({"name": "mix", "kind": "combine", "args": ["pla", "mdmin", "p6qz"], "coefficients": [1.0, 0.5, -2.0], "offsets": [0.0, 0.1, 0.0],
                "powers": [2.0, 1.0, 1.0]})
    names = [c["name"] for c in cvs]
    return names, config_from_dict({"cvs": cvs, "biases": [{"name": "h", "kind": "harmonic", "cvs": names,
                                                            "kappa": [20.0 + 2 * i for i in range(len(names))], "at": [0.3] * len(names)}]})


@pytest.mark.parametrize("periodic", [True, False])
def test_parity(periodic):
    names, cfg = _config(periodic)
    rng = np.random.default_rng(32 + periodic)
    frames = [rng.uniform(-1.0, 4.0, (N, 3)) if periodic else rng.uniform(-0.6, 0.6, (N, 3)) for _ in range(100)]
    box = BOX if periodic else None
    legs = _legs(cfg.cvs, cfg.biases, lambda: _free_system(N, periodic), None, periodic, box, frames[0])
    mod = legs[("molink", "mixed")][0].module_config
    used = set(mod["cv_kind"])
    assert set(range(22, 44)) <= used and mod["pcv_fn"][:3] == [4, 5, 6]
    s = _compare(legs, frames, names, legs[("torch", "double")][0], box, use_pbc=periodic, tag="points")
    assert (np.ptp(s, axis=0) > 0.05).all()


def test_min_distance_large_beta():
    from om_sampling.spec import config_from_dict
    n = 110
    A, B = list(range(60)), list(range(60, 110))
    cvs = [{"name": t[:3], "kind": "min_distance", "atoms": [A, B], "beta": b, "type": t} for t, b in (("min", 500.0), ("alt_min", 400.0), ("max", 0.004))]
    cfg = config_from_dict({"cvs": cvs, "biases": [{"name": "h", "kind": "harmonic", "cvs": ["min", "alt", "max"], "kappa": [500.0] * 3, "at": [0.1] * 3}]})
    rng = np.random.default_rng(7)
    frames = [rng.uniform(-1.0, 4.0, (n, 3)) for _ in range(20)]
    legs = _legs(cfg.cvs, cfg.biases, lambda: _free_system(n, True), None, True, BOX, frames[0])
    s = _compare(legs, frames, ["min", "alt", "max"], legs[("torch", "double")][0], BOX, use_pbc=True, tag="min_distance")
    assert np.isfinite(s).all() and (s[:, 0] < s[:, 2]).all()


def test_older_module_is_named(monkeypatch):
    from om_sampling.runtime import molink_force as mf
    names, cfg = _config(False)
    byname = {c.name: c for c in cfg.cvs}
    monkeypatch.setattr(mf, "module_version", lambda path=None: (0, 8, 31))
    for n in ("dipx", "ptnorm", "pla", "p5amp", "p6phi", "mdmax", "mix"):
        with pytest.raises(RuntimeError, match="needs ost_geom_bias >= 0.8.32 .this one is 0.8.31"):
            mf._cv_entries({"cv_kind": [], "cv_atoms": [], "cv_pbc": []}, [n], byname, False)
