"""OE-V1 (docs/design_opes_explore.md §4): the Sidecar's OPES_METAD_EXPLORE (sidecar/methods/opes_explore.py) vs
PLUMED OPES_METAD_EXPLORE, no GPU, no torch.

The same framework as tests/opes/test_opes_replay.py: a synthetic CV time series sampled every PACE steps is fed to
OPESExploreMethod.on_sample and to `plumed driver --noatoms` with READ + OPES_METAD_EXPLORE (diagnostics.opes_replay,
explore=True). Compared: every deposited kernel (centre identical, sigma = the user sigma scaled by sqrt(gamma)
inside both, height = 1 with fixed sigma, logweight), per-sample V and dV/ds, rct / zed / neff / nker after each
deposit, and the final compressed kernels and counters (STATE). SIGMA semantics: the user value is passed to PLUMED
unchanged; PLUMED and our method both scale it by sqrt(gamma) (OE2).

Tolerance as in tests/opes (global rule §8): 10 x the measured rounding noise of a reversed kernel-sum order, floor
64 eps of the scale. The negative controls must exceed the tolerance by more than 100x: weighted kernels (the
OPES_METAD behaviour, i.e. forgetting height=1 and KDEnorm=counter), the 1 - 1/gamma prefactor, sigma not scaled by
sqrt(gamma), and a kernel one sample late.
"""


import math
import os

import numpy as np
import pytest

from conftest import EPS64, OUT
from om_sampling.diagnostics.plumed_driver import opes_replay
from om_sampling.sidecar.methods.opes_explore import OPESExploreMethod
from om_sampling.spec import config_from_dict

pytestmark = [pytest.mark.plumed]
PACE, DT = 500, 0.002

CASES = {
    # name: (d, periodic, bias parameters beyond the defaults, samples, seed); BIASFACTOR=inf and fixed_sigma are
    # refused for opes_explore, sigma_min is checked against sigma * sqrt(gamma)
    "p1": (1, True, {"sigma": [0.3], "barrier": 20.0}, 400, 11),
    "p2": (2, True, {"sigma": [0.35, 0.3], "barrier": 30.0}, 400, 12),
    "np1": (1, False, {"sigma": [0.06], "barrier": 20.0}, 400, 21),
    "np2": (2, False, {"sigma": [0.08, 0.06], "barrier": 25.0}, 300, 22),
    "bf10": (1, True, {"sigma": [0.3], "barrier": 20.0, "biasfactor": 10.0, "epsilon": 1e-5, "kernel_cutoff": 5.0,
                       "sigma_min": [0.15], "no_zed": True, "recursive_merge_off": True}, 400, 32),
    "nocompress": (1, True, {"sigma": [0.3], "barrier": 20.0, "compression_threshold": 0.0}, 200, 33),
}
NP_MIN, NP_MAX = (-1.6, -0.5), (1.6, 1.5)


def _config(d, periodic, extra):
    if periodic:
        cvs = [{"name": "phi", "kind": "torsion", "atoms": [4, 6, 8, 14]},
               {"name": "psi", "kind": "torsion", "atoms": [6, 8, 14, 16]}][:d]
        grid = {"grid_min": ["-pi"] * d, "grid_max": ["pi"] * d, "grid_bin": [60, 50][:d]}
    else:
        cvs = [{"name": "d1", "kind": "distance", "atoms": [0, 1]}, {"name": "d2", "kind": "distance", "atoms": [2, 3]}][:d]
        grid = {"grid_min": list(NP_MIN[:d]), "grid_max": list(NP_MAX[:d]), "grid_bin": [64, 40][:d]}
    b = {"name": "opex", "kind": "opes_explore", "cvs": [c["name"] for c in cvs], "pace": PACE, "temperature": 300.0,
         **grid, **extra}
    return config_from_dict({"cvs": cvs, "biases": [b], "sidecar": {"method": "opes_explore"}})


def _walk(n, d, periodic, seed):
    rng = np.random.default_rng(seed)
    if periodic:
        x = np.cumsum(rng.normal(0.0, 0.25, size=(n, d)), axis=0) + rng.uniform(-math.pi, math.pi, size=d)
        return (x + math.pi) % (2 * math.pi) - math.pi
    lo, hi = np.array(NP_MIN[:d]) + 0.3, np.array(NP_MAX[:d]) - 0.3   # inside the grid, as PLUMED requires
    x = np.empty((n, d))
    x[0] = lo + rng.uniform(0, 1, d) * (hi - lo)
    for k in range(1, n):
        y = x[k - 1] + rng.normal(0.0, 0.1, d)
        y = np.where(y < lo, 2 * lo - y, y)
        y = np.where(y > hi, 2 * hi - y, y)
        x[k] = np.clip(y, lo, hi)
    return x


class _Reversed(OPESExploreMethod):
    """The same algorithm with another rounding: the kernel sum of p_WT (and its derivative) in reverse order."""

    def prob_and_derivatives(self, x):
        saved = self.kernels
        self.kernels = saved[::-1]
        try:
            return super().prob_and_derivatives(x)
        finally:
            self.kernels = saved


class _Weighted(OPESExploreMethod):
    """The OPES_METAD deposition forgotten in EXPLORE: weighted kernels and KDEnorm = sum_weights."""

    def _deposit(self, step, time_ps, center, walker=0):
        bias, _ = self.bias_and_derivatives(center)
        old_kdenorm, old_nker = self.kdenorm, len(self.kernels)
        self.delta, self._margins = [], []
        log_weight = bias / self.kbt
        height = math.exp(log_weight)
        sum_heights, sum_heights2 = height, height * height
        self.counter += 1
        self.sum_weights += sum_heights
        self.sum_weights2 += sum_heights2
        neff = math.pow(1 + self.sum_weights, 2) / (1 + self.sum_weights2)
        self.kdenorm = self.sum_weights                    # <- the explore line forgotten
        sigma = list(self.sigma0)
        for i in range(self.d):
            height *= (self.sigma0[i] / sigma[i])
        merges = self._add_kernel(height, center, sigma)
        self.last = {"step": step, "bias": bias, "rct": self.kbt * math.log(self.sum_weights / self.counter),
                     "zed": self.zed, "neff": neff, "nker": len(self.kernels), "merges": merges,
                     "decision_margin": min(self._margins, default=None)}
        self.new_hills.append({"step": step, "time_ps": time_ps, "center": list(center), "sigma": sigma,
                               "height": height, "logweight": log_weight, "walker": walker, "nker": len(self.kernels),
                               "zed": self.zed})
        self.delta = []


class _NoZSqrt(OPESExploreMethod):
    """The sqrt(gamma) scaling of SIGMA forgotten (OE2): sigma0 = the user value."""

    def __init__(self, cfg, options):
        super().__init__(cfg, options)
        self.sigma0 = [float(s) for s in self.bias.parameters["sigma"]]  # undo the scaling


def run_ours(cfg, cv, cls=OPESExploreMethod, track=False, setup=None):
    """Feed the series; per sample (V, dV/ds) before the deposit and (rct, zed, neff, nker) after it."""
    m = cls(cfg, {"track_decisions": track})
    if setup is not None:
        setup(m)
    n, d = cv.shape
    rows, kernels, margins, recursive = [], [], [], 0
    for k in range(n):
        x = [m.grid.bring_back(i, float(cv[k, i])) for i in range(d)]
        v, g = m.bias_and_derivatives(x)
        m.on_sample({"step": k * PACE, "sim_time_ps": k * PACE * DT, "cv": list(cv[k]), "update": True,
                     "initial": k == 0})
        rct = m.kbt * math.log(m.sum_weights / m.counter)
        neff = (1 + m.sum_weights) ** 2 / (1 + m.sum_weights2)
        rows.append([v, *g, rct, m.zed, neff, len(m.kernels)])
        if k > 0 and m.last["decision_margin"] is not None:
            margins.append(m.last["decision_margin"])
        if k > 0:
            recursive += sum(1 for g_, _ in m.last["merges"] if g_ != "new")
    for r in m.new_hills:
        kernels.append([r["time_ps"], *r["center"], *r["sigma"], r["height"], r["logweight"]])
    return {"rows": np.array(rows), "kernels": np.array(kernels), "method": m, "margins": margins,
            "recursive": recursive}


def _final(m):
    return np.array([[*c, *s, h] for h, c, s in m.kernels])


def _noise_and_tol(a, b, scale):
    """noise = max |a - b| over a column; tolerance = max(10 noise, 64 eps scale)."""
    noise = float(np.max(np.abs(a - b))) if a.size else 0.0
    return noise, max(10.0 * noise, 64 * EPS64 * scale)


def _compare(name):
    d, periodic, extra, n, seed = CASES[name]
    cfg = _config(d, periodic, extra)
    bias = cfg.biases[0]
    cv = _walk(n, d, periodic, seed)
    ours = run_ours(cfg, cv, track=True)
    rev = run_ours(cfg, cv, cls=_Reversed)
    steps = [k * PACE for k in range(n)]
    times = [s * DT for s in steps]
    pl = opes_replay(os.path.join(OUT, "opes_explore", name), steps, times, cv, list(bias.cvs),
                     [2 * math.pi if periodic else 0.0] * d, bias, PACE, DT, explore=True)
    m = ours["method"]
    R, Rr, K, Kr = ours["rows"], rev["rows"], ours["kernels"], rev["kernels"]
    print(f"\n{name}: d={d} {'periodic' if periodic else 'non-periodic'} {extra}; {n} samples, {len(K)} kernels "
          f"deposited, {len(m.kernels)} after compression ({ours['recursive']} recursive merges); gamma "
          f"{m.biasfactor:.4g}, eps {m.epsilon:.3e}, cutoff {math.sqrt(m.cutoff2):.3f}, sigma0 "
          f"{[round(s, 4) for s in m.sigma0]} (user {[round(s, 4) for s in bias.parameters['sigma']]} x sqrt(gamma))")
    out = {}
    # deposited kernels: [time, centre.., sigma.., height, logweight]; height = 1 with fixed sigma (exact)
    PK = pl["kernels"]
    assert PK.shape == K.shape == (n - 1, 2 * d + 3), (PK.shape, K.shape)
    out["centre"] = (float(np.abs(PK[:, 1:1 + d] - K[:, 1:1 + d]).max()), 0.0)
    rel = lambda A, B, col: np.abs(A[:, col] - B[:, col]) / np.abs(B[:, col])
    noise, tol = _noise_and_tol(rel(Kr, K, slice(1 + d, 1 + 2 * d)), np.zeros(1), 1.0)
    out["sigma"] = (float(rel(PK, K, slice(1 + d, 1 + 2 * d)).max()), tol, noise)
    out["height"] = (float(np.abs(PK[:, 1 + 2 * d] - K[:, 1 + 2 * d]).max()), 0.0)
    noise, tol = _noise_and_tol(Kr[:, -1], K[:, -1], max(1.0, float(np.abs(K[:, -1]).max())))
    out["logweight"] = (float(np.abs(PK[:, -1] - K[:, -1]).max()), tol, noise)
    # per sample: V, dV/ds (before the deposit), rct, zed, neff, nker (after it)
    C = pl["colvar"]
    vmax = float(np.abs(R[:, 0]).max())
    noise, tol = _noise_and_tol(Rr[:, 0], R[:, 0], vmax)
    out["V"] = (float(np.abs(C[:, 1 + d] - R[:, 0]).max()), tol, noise)
    gmax = max(1.0, float(np.abs(R[:, 1:1 + d]).max()))
    noise, tol = _noise_and_tol(Rr[:, 1:1 + d], R[:, 1:1 + d], gmax)
    out["dV/ds"] = (float(np.abs(pl["dbias"] - R[:, 1:1 + d]).max()), tol, noise)
    for j, label in enumerate(("rct", "zed", "neff")):
        a, ar, p_ = R[:, 1 + d + j], Rr[:, 1 + d + j], C[:, 2 + d + j]
        if label == "rct":
            noise, tol = _noise_and_tol(ar, a, max(1.0, float(np.abs(a).max())))
            out[label] = (float(np.abs(p_ - a).max()), tol, noise)
        else:
            noise, tol = _noise_and_tol(ar / a, np.ones_like(a), 1.0)
            out[label] = (float(np.abs(p_ / a - 1).max()), tol, noise)
    nker_diff = int(np.abs(C[:, 5 + d] - R[:, 4 + d]).max())
    # final compressed kernels and counters (STATE at the last step)
    st = pl["state"]
    F, Fr = _final(m), _final(rev["method"])
    assert len(st["kernels"]) == len(F), (len(st["kernels"]), len(F))
    fin = {}
    for col, label, is_rel in ((slice(0, d), "centre", False), (slice(d, 2 * d), "sigma", True),
                               (slice(2 * d, 2 * d + 1), "height", True)):
        if is_rel:
            noise, tol = _noise_and_tol(Fr[:, col] / F[:, col], np.ones(1), 1.0)
            fin[label] = (float(np.abs(st["kernels"][:, col] / F[:, col] - 1).max()), tol, noise)
        else:
            noise, tol = _noise_and_tol(Fr[:, col], F[:, col], math.pi)
            fin[label] = (float(np.abs(st["kernels"][:, col] - F[:, col]).max()), tol, noise)
    fin["zed"] = (abs(st["zed"] / m.zed - 1), out["zed"][1], out["zed"][2])
    fin["sum_weights"] = (abs(st["sum_weights"] / m.sum_weights - 1), out["rct"][1] / m.kbt, out["rct"][2] / m.kbt)
    assert int(st["counter"]) == m.counter
    for label, v in out.items():
        print(f"  {label:10s} vs PLUMED: max|d| {v[0]:.2e}" + (f" (tol {v[1]:.1e} = max(10 x noise {v[2]:.1e}, "
                                                              f"64 eps))" if len(v) > 2 else " (identical required)"))
    print(f"  nker: max |d| {nker_diff} over {n} samples; smallest merge-decision margin "
          f"{min(ours['margins'], default=math.inf):.2e} (relative to threshold^2)")
    for label, v in fin.items():
        print(f"  final {label:11s} vs PLUMED STATE: max|d| {v[0]:.2e} (tol {v[1]:.1e}, noise {v[2]:.1e})")
    assert out["centre"][0] == 0.0 and out["height"][0] == 0.0
    assert nker_diff == 0
    for label, v in list(out.items())[1:] + list(fin.items()):
        assert v[0] <= v[1], (label, v)
    return ours, cfg, cv, out


@pytest.mark.parametrize("name", list(CASES))
def test_opes_explore_matches_plumed(name):
    ours, cfg, cv, _ = _compare(name)
    d, periodic, extra, n, seed = CASES[name]
    m = ours["method"]
    if extra.get("compression_threshold", 1.0) != 0:   # compression must actually be exercised
        assert len(m.kernels) < n - 1
    else:
        assert len(m.kernels) == n - 1
    if name in ("p1", "p2", "np1"):
        assert ours["recursive"] > 0, "recursive merging must be exercised"
    # heights are all 1 (fixed sigma); the sqrt(gamma) sigma scaling is checked by the sigma columns


def test_negative_controls():
    """Each semantic error moves the history by more than 100x the tolerance of the comparison above."""
    name = "p2"
    d, periodic, extra, n, seed = CASES[name]
    cfg = _config(d, periodic, extra)
    cv = _walk(n, d, periodic, seed)
    ref = run_ours(cfg, cv)
    rev = run_ours(cfg, cv, cls=_Reversed)
    _, tol_h = _noise_and_tol(rev["kernels"][:, -2] / ref["kernels"][:, -2], np.ones(1), 1.0)
    _, tol_v = _noise_and_tol(rev["rows"][:, 0], ref["rows"][:, 0],
                              max(1.0, float(np.abs(ref["rows"][:, 0]).max())))

    weighted = run_ours(cfg, cv, cls=_Weighted)
    k = min(len(weighted["kernels"]), len(ref["kernels"]))
    rel_h = float(np.max(np.abs(weighted["kernels"][:k, -2] / ref["kernels"][:k, -2] - 1)))
    print(f"\n  negative control weighted kernels (height = exp(V/kT)): max rel height change {rel_h:.2e} "
          f"(tolerance {tol_h:.1e})")
    assert rel_h > 100 * tol_h, "weighted kernels"

    prefactor = run_ours(cfg, cv, setup=lambda m: setattr(m, "prefactor", 1.0 - 1.0 / m.biasfactor))
    rel_v = float(np.max(np.abs(prefactor["rows"][:, 0] / ref["rows"][:, 0] - 1)))
    print(f"  negative control prefactor 1 - 1/gamma: max rel V change {rel_v:.2e} (tolerance {tol_v:.1e})")
    assert rel_v > 100 * tol_v, "prefactor"

    nosqrt = run_ours(cfg, cv, cls=_NoZSqrt)
    k = min(len(nosqrt["kernels"]), len(ref["kernels"]))
    rel_s = float(np.max(np.abs(nosqrt["kernels"][:k, 1 + d:1 + 2 * d][:k] / ref["kernels"][:k, 1 + d:1 + 2 * d] - 1)))
    print(f"  negative control sigma not scaled by sqrt(gamma): max rel sigma change {rel_s:.2e} (tolerance {tol_h:.1e})")
    assert rel_s > 100 * tol_h, "sigma scaling"

    late = run_ours(cfg, np.concatenate([cv[:1], cv[:-1]]))
    kc = min(len(late["kernels"]), len(ref["kernels"]))
    dc = float(np.max(np.abs(late["kernels"][:kc, 1:1 + d] - ref["kernels"][:kc, 1:1 + d])))
    print(f"  negative control kernel one sample late: max centre change {dc:.2e} (tolerance {tol_h:.1e})")
    assert dc > 100 * tol_h, "one sample late"


def test_spec_validation():
    with pytest.raises(ValueError, match="ADAPTIVE"):
        _config(1, True, {"sigma": ["adaptive"], "barrier": 20.0})
    with pytest.raises(ValueError, match="EXPLORE"):
        _config(1, True, {"sigma": [0.3], "barrier": 20.0, "biasfactor": "inf"})
    with pytest.raises(ValueError, match="biasfactor"):
        _config(1, True, {"sigma": [0.3], "barrier": 20.0, "biasfactor": 1.0})
    with pytest.raises(ValueError, match="fixed_sigma"):
        _config(1, True, {"sigma": [0.3], "barrier": 20.0, "fixed_sigma": True})
    with pytest.raises(ValueError, match="sigma_min"):
        _config(1, True, {"sigma": [0.3], "barrier": 20.0, "sigma_min": [0.9]})
    with pytest.raises(ValueError, match="compression_threshold"):
        _config(1, True, {"sigma": [0.3], "barrier": 20.0, "kernel_cutoff": 1.0, "compression_threshold": 1.0})
    with pytest.raises(ValueError, match="biasfactor"):   # barrier / kT <= 1 without an explicit biasfactor
        _config(1, True, {"sigma": [0.3], "barrier": 2.0})
