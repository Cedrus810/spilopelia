"""OPES extra_bias (2026-12-16, TODOLIST 1215 H108) vs PLUMED OPES_METAD EXTRA_BIAS=<r>.bias (`plumed driver
--noatoms` replay with RESTRAINT / UPPER_WALLS / LOWER_WALLS on the READ CVs, diagnostics.opes_replay extra=):
every deposited kernel's height and logweight, V(s_k) before each deposition, and the final counters. Tolerance as
test_opes_replay (global rule §8): rounding noise of the same method with the kernel sum reversed, x10, floor 64 eps
of the scale, where the noise is the larger of two rounding-only variants: the kernel sum reversed (the OPES bias)
and the extra-bias energy evaluated in another operation order (PLUMED's RESTRAINT / WALLS round differently from
bias.reference.energy, and the difference reaches V through height = exp(logweight)). Negative control: the same series without extra_bias differs by far more than the tolerance. Refusal:
extra_bias naming a non-static bias.
"""
import math
import os

import numpy as np
import pytest

from conftest import EPS64, OUT
from om_sampling.diagnostics.plumed_driver import opes_replay
from om_sampling.sidecar.methods.opes import OPESMethod
from om_sampling.spec import config_from_dict
from test_opes_replay import DT, NP_MAX, NP_MIN, PACE, _Reversed, _walk, run_ours

pytestmark = [pytest.mark.plumed]
CASES = {
    "e1": (1, True, {"sigma": [0.3], "barrier": 20.0},
           [{"name": "r", "kind": "harmonic", "cvs": ["phi"], "kappa": 5.0, "at": 1.0},
            {"name": "uw", "kind": "upper_wall", "cvs": ["phi"], "kappa": 20.0, "at": 2.0}], 300, 51),
    "e2": (2, False, {"sigma": [0.08, 0.06], "barrier": 25.0},
           [{"name": "lin", "kind": "linear", "cvs": ["d1"], "kappa": 4.0, "at": 0.0},
            {"name": "r", "kind": "harmonic", "cvs": ["d2"], "kappa": 30.0, "at": 0.4},
            {"name": "lw", "kind": "lower_wall", "cvs": ["d1"], "kappa": 50.0, "at": -1.0}], 250, 52),
}


def _config(d, periodic, extra, statics, with_extra=True):
    if periodic:
        cvs = [{"name": "phi", "kind": "torsion", "atoms": [4, 6, 8, 14]},
               {"name": "psi", "kind": "torsion", "atoms": [6, 8, 14, 16]}][:d]
        grid = {"grid_min": ["-pi"] * d, "grid_max": ["pi"] * d, "grid_bin": [60, 50][:d]}
    else:
        cvs = [{"name": "d1", "kind": "distance", "atoms": [0, 1]}, {"name": "d2", "kind": "distance", "atoms": [2, 3]}][:d]
        grid = {"grid_min": list(NP_MIN[:d]), "grid_max": list(NP_MAX[:d]), "grid_bin": [64, 40][:d]}
    b = {"name": "opes", "kind": "opes_metad", "cvs": [c["name"] for c in cvs], "pace": PACE, "temperature": 300.0,
         **grid, **extra}
    if with_extra:
        b["extra_bias"] = [s["name"] for s in statics]
    return config_from_dict({"cvs": cvs, "biases": statics + [b], "sidecar": {"method": "opes"}})


class _AltExtra(OPESMethod):
    """The extra-bias energy with another (equally valid) rounding: biases in reverse order, harmonic k d d / 2,
    walls (k u^e) with the offset added after the division, periodic difference by math.remainder."""

    def _deposit_round(self, recs):
        alt = {}
        for st, _, center, w in recs:
            vals = dict(zip(self.bias.cvs, center))
            e = 0.0
            for b in reversed(self.extra):
                p = b.parameters
                for i, c in enumerate(b.cvs):
                    per = self._periods[c]
                    dd = vals[c] - p["at"][i]
                    if per > 0:
                        dd = math.remainder(dd, per)
                    k = p["kappa"][i]
                    if b.kind == "harmonic":
                        e += k * dd * dd / 2
                    elif b.kind == "linear":
                        e += dd * k
                    elif b.kind == "upper_wall":
                        u = dd / p["eps"][i] + p["offset"][i] / p["eps"][i]
                        e += k * u ** p["exp"][i] if u > 0 else 0.0
                    else:
                        u = dd / p["eps"][i] - p["offset"][i] / p["eps"][i]
                        e += k * (-u) ** p["exp"][i] if u < 0 else 0.0
            alt[(st, w)] = e
        self._extra_e = alt
        super()._deposit_round(recs)


@pytest.mark.parametrize("name", sorted(CASES))
def test_extra_bias_matches_plumed(name):
    d, periodic, extra, statics, n, seed = CASES[name]
    cfg = _config(d, periodic, extra, statics)
    bias = [b for b in cfg.biases if b.kind == "opes_metad"][0]
    cv = _walk(n, d, periodic, seed)
    ours, rev, alt = run_ours(cfg, cv), run_ours(cfg, cv, cls=_Reversed), run_ours(cfg, cv, cls=_AltExtra)
    plain = run_ours(_config(d, periodic, extra, statics, with_extra=False), cv)
    steps = [k * PACE for k in range(n)]
    pl = opes_replay(os.path.join(OUT, "opes_extra", name), steps, [s * DT for s in steps], cv, list(bias.cvs),
                     [2 * math.pi if periodic else 0.0] * d, bias, PACE, DT,
                     extra=[b for b in cfg.biases if b.kind != "opes_metad"])
    K, Kr, PK = ours["kernels"], rev["kernels"], pl["kernels"]
    assert PK.shape == K.shape
    Ka = alt["kernels"]
    res = {}
    rel = lambda A: np.abs(A[:, -2] - K[:, -2]) / np.abs(K[:, -2])            # height: relative
    noise = max(float(rel(Kr).max()), float(rel(Ka).max()))
    res["height rel"] = (float(rel(PK).max()), max(10 * noise, 64 * EPS64))
    ab = lambda A: np.abs(A[:, -1] - K[:, -1])                                 # logweight: absolute
    noise = max(float(ab(Kr).max()), float(ab(Ka).max()))
    res["logweight"] = (float(ab(PK).max()), max(10 * noise, 64 * EPS64 * max(1.0, float(np.abs(K[:, -1]).max()))))
    V, PV = ours["rows"][:, 0], pl["colvar"][:, 1 + d]
    noise = max(float(np.abs(rev["rows"][:, 0] - V).max()), float(np.abs(alt["rows"][:, 0] - V).max()))
    res["V"] = (float(np.abs(PV - V).max()), max(10 * noise, 64 * EPS64 * max(1.0, float(np.abs(V).max()))))
    ctrl = float(np.abs(plain["kernels"][:, -1] - K[:, -1]).max())
    print(f"\n{name}: " + ", ".join(f"{k} {v[0]:.1e} (tol {v[1]:.1e})" for k, v in res.items())
          + f"; without extra_bias logweight differs by {ctrl:.2f}")
    for k, (got, tol) in res.items():
        assert got <= tol, k
    assert ctrl > 100 * res["logweight"][1]
    st = pl["state"]
    m = ours["method"]
    assert abs(st["sum_weights"] - m.sum_weights) <= 1e-10 * abs(m.sum_weights)


def test_extra_bias_refuses_non_static():
    d, periodic, extra, statics, n, seed = CASES["e1"]
    cfg = _config(d, periodic, extra, statics)
    raw_b = [b for b in cfg.biases if b.kind == "opes_metad"][0]
    import dataclasses
    bad = dataclasses.replace(cfg, biases=tuple(dataclasses.replace(b, parameters={**b.parameters, "extra_bias": ("opes",)})
                                                if b.kind == "opes_metad" else b for b in cfg.biases))
    with pytest.raises(ValueError, match="static bias"):
        OPESMethod(bad, {})


def test_runtime_opes_with_extra_bias_smoke(tmp_path):
    """The whole chain on ala2 (Reference, 200 steps, PACE 20): a path A harmonic on phi plus a path B OPES on phi with
    extra_bias [that harmonic] and calc_work builds, runs, deposits, and the results log summary carries the work."""
    import glob
    from om_sampling.runtime.api import Job
    raw = {"system": {"loader": "ala2"},
           "cvs": [{"name": "phi", "kind": "torsion", "atoms": [4, 6, 8, 14]}],
           "biases": [{"name": "r", "kind": "harmonic", "cvs": ["phi"], "kappa": 5.0, "at": -1.2},
                      {"name": "op", "kind": "opes_metad", "cvs": ["phi"], "sigma": [0.3], "barrier": 20.0,
                       "pace": 20, "temperature": 300.0, "grid_min": ["-pi"], "grid_max": ["pi"], "grid_bin": [100],
                       "extra_bias": ["r"], "calc_work": True}],
           "sidecar": {"method": "opes", "update_stride": 1},
           "run": {"steps": 200, "segment_steps": 20, "checkpoint_every": 5, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 1.0, "timestep_ps": 0.002, "seed": 20261216}}
    d = tmp_path / "run"
    Job.from_config(config_from_dict(raw), outdir=str(d)).run()
    logs = [l for f in glob.glob(str(d / "**" / "*.jsonl"), recursive=True) for l in open(f) if '"work"' in l]
    print(f"  {len(logs)} log lines with work; last: {logs[-1][:160] if logs else None}")
    assert logs
