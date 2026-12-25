"""Geometric CVs that got their MOLINK leg on 2026-12-22 (module 0.8.29 cv_kind 14-21 and pcv_fn 2 / 3, and alphabeta / dihcor as rows):

  1. displacement, axis_projection, vector_angle, plane_distance (every component; atoms and groups), alphabeta, dihcor, native_q, dhenergy
     (one group; two overlapping groups), one combine on top; periodic triclinic and non-periodic free particles, 100 random frames: TorchForce vs MOLINK, mixed and
     double, and readout vs numpy (_compare of test_molink_rmsd: within 3x TorchForce's own mixed-vs-double difference);
  2. an older module: the vector kinds are refused with both version numbers; alphabeta / dihcor need no new module.
Needs OM_ES_MOLINK_BUILD and the 0.8.29 module (OM_ES_MOLINK_MODULES or build/molink) for 1.
"""
import math
import os

import numpy as np
import pytest

from test_molink_groups import _legs
from test_molink_rmsd import BOX, _compare, _free_system

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]
N = 12


def _config(pbc):
    from om_sampling.spec import config_from_dict
    g = [[8, 9], [10, 11]]                      # two groups
    cvs = [{"name": "dx", "kind": "displacement", "atoms": [0, 1], "component": "x"},
           {"name": "dy", "kind": "displacement", "atoms": [g[0], 2], "component": "y"},
           {"name": "dz", "kind": "displacement", "atoms": [g[0], g[1]], "component": "z"},
           {"name": "proj", "kind": "axis_projection", "atoms": [0, 1, 2], "component": "proj"},
           {"name": "ext", "kind": "axis_projection", "atoms": [3, g[1], 4], "component": "ext"},
           {"name": "vang", "kind": "vector_angle", "atoms": [0, 3, 5, g[0]]},
           {"name": "pds", "kind": "plane_distance", "atoms": [1, 4, 6, 7], "component": "signed"},
           {"name": "pda", "kind": "plane_distance", "atoms": [g[1], 2, 5, 7], "component": "abs"},
           {"name": "ab", "kind": "alphabeta", "atoms": [[0, 1, 2, 3], [4, 5, 6, 7]], "reference": [-1.0, 2.5], "coefficient": [1.0, 0.6]},
           {"name": "dc", "kind": "dihcor", "atoms": [[0, 1, 2, 3, 1, 2, 3, 4], [1, 2, 3, 4, 2, 3, 4, 5]]}]
    q = [0.4, -0.8, 0.4, 0.3, -0.3, 1.0]
    cvs += [{"name": "nq", "kind": "native_q", "atoms": [[0, 5], [1, 6], [2, 7], [3, 9]], "reference": [0.5, 0.4, 0.6, 0.3], "beta": 6.0, "lambda": 1.6},
            {"name": "dh1", "kind": "dhenergy", "atoms": [[0, 2, 4, 6, 8, 10]], "charges": q},
            {"name": "dh2", "kind": "dhenergy", "atoms": [[1, 3, 5], [5, 1, 7]], "charges": q, "ionic_strength": 0.0},
            {"name": "coord", "kind": "coordination", "atoms": [[0, 1], [6, 7]], "r0": 0.6, "nn": 6}]
    for c in cvs:
        c["pbc"] = pbc
    cvs.append({"name": "mix", "kind": "combine", "args": ["ab", "dx"], "coefficients": [1.0, 0.5], "offsets": [0.0, 0.1], "powers": [2.0, 1.0]})
    names = [c["name"] for c in cvs]
    return names, config_from_dict({"cvs": cvs, "biases": [{"name": "h", "kind": "harmonic", "cvs": names,
                                                            "kappa": [0.01 if n in ("dh1", "dh2") else 30.0 + 5 * i for i, n in enumerate(names)], "at": [0.3] * len(names)}]})


@pytest.mark.parametrize("periodic", [True, False])
def test_parity(periodic):
    names, cfg = _config(periodic)
    rng = np.random.default_rng(29 + periodic)
    frames = [rng.uniform(-1.0, 4.0, (N, 3)) if periodic else rng.uniform(-0.6, 0.6, (N, 3)) for _ in range(100)]
    box = BOX if periodic else None
    legs = _legs(cfg.cvs, cfg.biases, lambda: _free_system(N, periodic), None, periodic, box, frames[0])
    mod = legs[("molink", "mixed")][0].module_config
    assert mod["cv_kind"][:8] == [14, 15, 16, 17, 18, 19, 20, 21] and mod["cv_kind"].count(2) == 5   # 2 + 3 distinct torsions
    s = _compare(legs, frames, names, legs[("torch", "double")][0], box, use_pbc=periodic, tag="vectors")
    assert (np.ptp(s, axis=0) > 0.1).all() and s[:, names.index("pds")].min() < 0 < s[:, names.index("pds")].max()


def test_older_module_is_named(monkeypatch):
    from om_sampling.runtime import molink_force as mf
    names, cfg = _config(False)
    byname = {c.name: c for c in cfg.cvs}
    monkeypatch.setattr(mf, "module_version", lambda path=None: (0, 8, 27))
    empty = lambda: {"cv_kind": [], "cv_atoms": [], "cv_pbc": []}
    with pytest.raises(RuntimeError, match="needs ost_geom_bias >= 0.8.29 .this one is 0.8.27"):
        mf._cv_entries(empty(), ["ext"], byname, False)
    cfg1 = empty()
    mf._cv_entries(cfg1, ["ab", "dc"], byname, False)
    assert cfg1["cv_kind"][:2] == [11, 11] and set(cfg1["cv_kind"]) == {2, 11}
