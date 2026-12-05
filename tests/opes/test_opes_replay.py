"""O-V1 (docs/design_opes.md §4): the Sidecar's OPES_METAD (sidecar/methods/opes.py) vs PLUMED OPES_METAD, no GPU,
no torch.

A synthetic CV time series (a wrapped random walk of torsion-like CVs, or a reflected walk of non-periodic CVs,
sampled every PACE steps) is fed to
  * OPESMethod.on_sample, and
  * `plumed driver --noatoms` with READ + OPES_METAD, same PACE/BARRIER/TEMP/SIGMA/options (diagnostics.opes_replay).
Compared:
  * every deposited kernel (PLUMED's KERNELS file): centre (identical: the same applyPeriodicity on the same double),
    sigma, height, logweight;
  * every sample: V(s_k) and PLUMED's dV/ds (DUMPDERIVATIVES = -output force), both before the kernel of step k;
    after each deposition rct, zed, neff and nker (nker exactly: every merge decision must agree);
  * the final compressed kernels and counters (PLUMED's STATE_WFILE at the last step).

Tolerance (global rule §8). Both sides run the same operations in the same order on the same doubles, with exp / log /
pow from the same libm; they can differ only by rounding (e.g. FMA contraction in the compiled PLUMED). The rounding
noise of this algorithm on this series is measured, not assumed: the same Sidecar method with the kernel sums of
P(s) run in reverse order (a different, equally valid rounding) gives the noise n_X of each quantity X. The tolerance
is 10 n_X (the PLUMED difference comes from the same kind of rounding), with a floor of 64 eps of the quantity's scale
for quantities that the reversed order happens not to perturb. The negative controls (wrong kB, no cutoff shift, no
sigma rescaling, Zed fixed at 1, kernel one sample late) must exceed this tolerance by more than 100x,
so the test resolves every one of them.
Merge decisions: besides nker at every step, each run reports the smallest decision margin (distance of any candidate's
norm2 from threshold^2, or between the two nearest candidates, relative to threshold^2); a decision could flip by
rounding only if that margin were near the noise.
"""


import math
import os

import numpy as np
import pytest

from conftest import EPS64, OUT
from om_sampling.diagnostics.plumed_driver import opes_replay
from om_sampling.sidecar.methods.opes import OPESMethod
from om_sampling.spec import config_from_dict

pytestmark = [pytest.mark.plumed]
PACE, DT = 500, 0.002

CASES = {
    # name: (d, periodic, bias parameters beyond the defaults, samples, seed)
    "p1": (1, True, {"sigma": [0.3], "barrier": 20.0}, 400, 11),
    "p2": (2, True, {"sigma": [0.35, 0.3], "barrier": 30.0}, 400, 12),
    "np1": (1, False, {"sigma": [0.06], "barrier": 20.0}, 400, 21),
    "np2": (2, False, {"sigma": [0.08, 0.06], "barrier": 25.0}, 300, 22),
    "inf_fixed": (2, True, {"sigma": [0.35, 0.3], "barrier": 30.0, "biasfactor": "inf", "fixed_sigma": True,
                            "compression_threshold": 0.8}, 300, 31),
    "options": (1, True, {"sigma": [0.3], "barrier": 20.0, "biasfactor": 10.0, "epsilon": 1e-5,
                          "kernel_cutoff": 5.0, "sigma_min": [0.15], "no_zed": True, "recursive_merge_off": True},
                400, 32),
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
    b = {"name": "opes", "kind": "opes_metad", "cvs": [c["name"] for c in cvs], "pace": PACE, "temperature": 300.0,
         **grid, **extra}
    return config_from_dict({"cvs": cvs, "biases": [b], "sidecar": {"method": "opes"}})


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


class _Reversed(OPESMethod):
    """The same algorithm with another rounding: the kernel sum of P(s) (and dP/ds) in reverse order."""

    def prob_and_derivatives(self, x):
        saved, saved_K = self.kernels, self._K
        self.kernels, self._K = saved[::-1], saved_K[::-1]   # 2026-11-27: the C++ loops read the mirror _K
        try:
            return super().prob_and_derivatives(x)
        finally:
            self.kernels, self._K = saved, saved_K


class _WrongKB(OPESMethod):
    """kB = OpenMM's (CODATA 2018) R instead of PLUMED's: kT enters the weights only through the defaults of epsilon
    and the kernel cutoff (V / kT itself does not depend on it), so the constants are rebuilt with it."""

    def __init__(self, cfg, options):
        import om_sampling.sidecar.methods.opes as O
        saved, O.KB_PLUMED = O.KB_PLUMED, 0.00831446261815324
        try:
            super().__init__(cfg, options)
        finally:
            O.KB_PLUMED = saved


def run_ours(cfg, cv, cls=OPESMethod, track=False, setup=None):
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
        if k > 0:
            if m.last["decision_margin"] is not None:
                margins.append(m.last["decision_margin"])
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
    pl = opes_replay(os.path.join(OUT, "opes", name), steps, times, cv, list(bias.cvs),
                     [2 * math.pi if periodic else 0.0] * d, bias, PACE, DT)
    m = ours["method"]
    R, Rr, K, Kr = ours["rows"], rev["rows"], ours["kernels"], rev["kernels"]
    print(f"\n{name}: d={d} {'periodic' if periodic else 'non-periodic'} {extra}; {n} samples, {len(K)} kernels "
          f"deposited, {len(m.kernels)} after compression ({ours['recursive']} recursive merges); gamma "
          f"{m.biasfactor:.4g}, eps {m.epsilon:.3e}, cutoff {math.sqrt(m.cutoff2):.3f}")
    out = {}
    # deposited kernels: [time, centre.., sigma.., height, logweight]
    PK = pl["kernels"]
    assert PK.shape == K.shape == (n - 1, 2 * d + 3), (PK.shape, K.shape)
    out["centre"] = (float(np.abs(PK[:, 1:1 + d] - K[:, 1:1 + d]).max()), 0.0)
    for col, label in ((slice(1 + d, 1 + 2 * d), "sigma"), (slice(1 + 2 * d, 2 + 2 * d), "height")):
        rel = lambda A, B: np.abs(A[:, col] - B[:, col]) / np.abs(B[:, col])
        noise, tol = _noise_and_tol(rel(Kr, K), np.zeros(1), 1.0)
        out[label] = (float(rel(PK, K).max()), tol, noise)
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
    for col, label, rel in ((slice(0, d), "centre", False), (slice(d, 2 * d), "sigma", True),
                            (slice(2 * d, 2 * d + 1), "height", True)):
        if rel:
            noise, tol = _noise_and_tol(Fr[:, col] / F[:, col], np.ones(1), 1.0)
            fin[label] = (float(np.abs(st["kernels"][:, col] / F[:, col] - 1).max()), tol, noise)
        else:
            noise, tol = _noise_and_tol(Fr[:, col], F[:, col], math.pi)
            fin[label] = (float(np.abs(st["kernels"][:, col] - F[:, col]).max()), tol, noise)
    # final scalars: one value each, so their noise is taken from the whole series of the same quantity (a single
    # reversed-order sample underestimates it); sum_weights through rct = kT log(sum_weights / counter)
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
    assert out["centre"][0] == 0.0
    assert nker_diff == 0
    for label, v in list(out.items())[1:] + list(fin.items()):
        assert v[0] <= v[1], (label, v)
    return ours, cfg, cv, out


@pytest.mark.parametrize("name", list(CASES))
def test_opes_matches_plumed(name):
    ours, cfg, cv, _ = _compare(name)
    d, periodic, extra, n, seed = CASES[name]
    m = ours["method"]
    if extra.get("compression_threshold", 1.0) != 0:   # compression must actually be exercised
        assert len(m.kernels) < n - 1
    else:
        assert len(m.kernels) == n - 1
    if name in ("p1", "p2", "np1"):
        assert ours["recursive"] > 0, "recursive merging must be exercised"
    if extra.get("sigma_min"):
        sig = ours["kernels"][:, 1 + d:1 + 2 * d]
        assert np.any(sig == extra["sigma_min"][0]), "SIGMA_MIN must be reached"


def test_negative_controls():
    """Each semantic error moves the history by more than 100x the tolerance of the comparison above."""
    name = "p2"
    d, periodic, extra, n, seed = CASES[name]
    cfg = _config(d, periodic, extra)
    cv = _walk(n, d, periodic, seed)
    ref = run_ours(cfg, cv)
    rev = run_ours(cfg, cv, cls=_Reversed)
    _, tol_h = _noise_and_tol(rev["kernels"][:, -2] / ref["kernels"][:, -2], np.ones(1), 1.0)

    controls = {
        "kB = CODATA R": run_ours(cfg, cv, cls=_WrongKB),
        "no cutoff shift": run_ours(cfg, cv, setup=lambda m: setattr(m, "val_at_cutoff", 0.0)),
        "no sigma rescaling": run_ours(cfg, cv, setup=lambda m: setattr(m, "fixed_sigma", True)),
        "Zed fixed at 1": run_ours(cfg, cv, setup=lambda m: setattr(m, "no_zed", True)),
        "kernel one sample late": run_ours(cfg, np.concatenate([cv[:1], cv[:-1]])),
    }
    for label, alt in controls.items():
        k = min(len(alt["kernels"]), len(ref["kernels"]))
        rel = float(np.max(np.abs(alt["kernels"][:k, -2] / ref["kernels"][:k, -2] - 1)))
        print(f"  negative control {label}: max rel height change {rel:.2e} (tolerance {tol_h:.1e})")
        assert rel > 100 * tol_h, label


def test_spec_validation():
    with pytest.raises(ValueError, match="ADAPTIVE"):
        _config(1, True, {"sigma": ["adaptive"], "barrier": 20.0})
    with pytest.raises(ValueError, match="biasfactor"):
        _config(1, True, {"sigma": [0.3], "barrier": 20.0, "biasfactor": 1.0})
    with pytest.raises(ValueError, match="sigma_min"):
        _config(1, True, {"sigma": [0.3], "barrier": 20.0, "sigma_min": [0.5]})
    with pytest.raises(ValueError, match="compression_threshold"):
        _config(1, True, {"sigma": [0.3], "barrier": 20.0, "kernel_cutoff": 1.0, "compression_threshold": 1.0})
    with pytest.raises(ValueError, match="biasfactor"):   # barrier / kT <= 1 without an explicit biasfactor
        _config(1, True, {"sigma": [0.3], "barrier": 2.0})
