"""EX-V1 (docs/design_opes_expanded.md §4, §7): the Sidecar's OPES_EXPANDED (sidecar/methods/opes_expanded.py) vs PLUMED
2.10 ECV_UMBRELLAS_LINE + OPES_EXPANDED (`plumed driver --noatoms`, diagnostics.opes_expanded_replay), no GPU, no torch.

Frames every STRIDE = 10 steps, PACE = K * STRIDE (PLUMED acts at step % PACE == 0, our Sidecar at update samples).
Compared: the DeltaF vector and rct after the initialisation and after every update (DELTAFS, PRINT_STRIDE 1) and, at
every frame, V(s) and dV/ds_j (COLVAR / DUMPDERIVATIVES).

Tolerance (global rule §8): every update evaluates per state a sum of O(N_cv) squares, one exp, one log1p and a few
additions on numbers bounded by U = max(|DeltaF|/kT + Delta u + log counter + 1); the init does the same per
observation. Rounding per step <= 16 eps U kT, accumulated linearly over M = observations + updates:
tol_F = 16 M eps U kT (kJ/mol); V: the log-sum-exp of N states adds 4 N eps U kT; dV/ds: |c - s| / sigma^2 times the
softmax, tol_dV = tol_V * max |s - c| / sigma^2 * 2. A wrong algorithm (no DeltaF update, the -log(counter - 1) term
dropped, the BARRIER clamp skipped, the first step not skipped) moves DeltaF by >> 100 tol_F (negative controls).
"""
import math
import os

import numpy as np
import pytest

from conftest import EPS64, OUT
from om_sampling.diagnostics.plumed_driver import opes_expanded_replay
from om_sampling.sidecar.methods.metad import KB_PLUMED
from om_sampling.sidecar.methods.opes_expanded import OPESExpandedMethod
from om_sampling.spec import config_from_dict

pytestmark = [pytest.mark.plumed]
STRIDE, DT, T = 10, 0.002, 300.0
KT = KB_PLUMED * T
CVS = {"x": ("distance", [0, 1]), "y": ("distance", [0, 2]), "t": ("torsion", [0, 1, 2, 3])}


def _config(names, cv_min, cv_max, sigma, K, obs, spacing=1.0, add_p0=False, barrier=None, grid=None):
    cvs = [{"name": n, "kind": CVS[n][0], "atoms": CVS[n][1]} for n in names]
    b = {"name": "oe", "kind": "opes_expanded", "cvs": list(names), "cv_min": list(cv_min), "cv_max": list(cv_max),
         "sigma": sigma, "spacing": spacing, "add_p0": add_p0, "observation_steps": obs, "pace": STRIDE * K,
         "temperature": T, "grid_min": [g[0] for g in grid], "grid_max": [g[1] for g in grid],
         "grid_bin": [g[2] for g in grid]}
    if barrier is not None:
        b["barrier"] = barrier
    return config_from_dict({"cvs": cvs, "biases": [b]})


def _walk(names, n, seed, box):
    rng = np.random.default_rng(seed)
    out = np.empty((n, len(names)))
    for j, nm in enumerate(names):
        if CVS[nm][0] == "torsion":
            out[:, j] = (np.cumsum(rng.normal(0, 0.25, n)) + 0.3 + math.pi) % (2 * math.pi) - math.pi
        else:
            lo, hi = box[j]
            x, path = 0.5 * (lo + hi), []
            for _ in range(n):
                x += rng.normal(0, 0.05)
                while x < lo or x > hi:
                    x = 2 * lo - x if x < lo else 2 * hi - x
                path.append(x)
            out[:, j] = path
    return out


def _derivs(m, s):
    """dV/ds_j with OPESexpanded::calculate's loops (0 before the initialisation)."""
    if m.deltaF is None:
        return [0.0] * m.ncv
    s = [m._bring(j, x) for j, x in enumerate(s)]
    u = m.ecvs(s)
    diff = [-u[k] + m.deltaF[k] / m.kbt for k in range(m.n_states)]
    dmax = max(diff)
    tot, der = 0.0, [0.0] * m.ncv
    off = 1 if m.add_p0 else 0
    for k in range(m.n_states):
        add = math.exp(diff[k] - dmax)
        tot += add
        for j in range(m.ncv):
            if k >= off:
                c = m.centers[j][k - off]
                d = (float(m.dom[j].difference(0, c, s[j])) if m.dom[j] is not None else s[j] - c) / m.sigma
                der[j] -= (d / m.sigma) * add
    return [-(m.kbt * x / tot) for x in der]


def _run(cfg, cv, K, cls=OPESExpandedMethod):
    m = cls(cfg, {})
    vb, gb, recs = [], [], []
    for k in range(len(cv)):
        vb.append(m.bias_value(list(cv[k])))
        gb.append(_derivs(m, list(cv[k])))
        m.on_sample({"step": k * STRIDE, "sim_time_ps": k * STRIDE * DT, "cv": list(cv[k]), "update": k % K == 0,
                     "initial": k == 0})
        recs += m.new_hills
        m.new_hills = []
    return m, np.array(vb), np.array(gb), recs


CASES = {  # name: (names, cv_min, cv_max, sigma, K, obs, spacing, add_p0, barrier, grid, walk box)
    "x_1d": (("x",), (0.3,), (1.3,), 0.1, 2, 10, 1.0, False, None, ((0.0, 1.6, 64),), ((0.3, 1.3),)),
    "t_full_p0_barrier": (("t",), ("-pi",), ("pi",), 0.35, 2, 8, 1.0, True, 12.0, (("-pi", "pi", 60),), (None,)),
    "xy_2d_p0": (("x", "y"), (0.4, 0.9), (1.2, 0.5), 0.12, 3, 12, 1.5, True, None,
                 ((0.0, 1.6, 40), (0.0, 1.4, 40)), ((0.35, 1.25), (0.45, 0.95))),
    "x_obs1": (("x",), (0.3,), (1.3,), 0.1, 2, 1, 1.0, False, None, ((0.0, 1.6, 64),), ((0.3, 1.3),)),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_opes_expanded_matches_plumed(case):
    names, cmin, cmax, sigma, K, obs, sp, p0, bar, grid, box = CASES[case]
    cfg = _config(names, cmin, cmax, sigma, K, obs, sp, p0, bar, grid)
    bias = cfg.biases[0]
    n = 60 * K + 1
    cv = _walk(names, n, seed=len(case), box=box)
    steps = [k * STRIDE for k in range(n)]
    times = [s * DT for s in steps]
    m, vb, gb, recs = _run(cfg, cv, K)
    periods = [2 * math.pi if CVS[nm][0] == "torsion" else 0.0 for nm in names]
    pl = opes_expanded_replay(os.path.join(OUT, "opes_expanded", case), steps, times, cv, list(names), periods, bias,
                              STRIDE, DT)
    D = pl["deltafs"]
    ours = np.array([[r["time_ps"], r["rct"]] + r["deltaF"] for r in recs])
    assert D.shape == ours.shape, (D.shape, ours.shape)
    M = obs + len(recs)
    fmax = float(np.abs(D[:, 2:]).max())
    umax = fmax / KT + max(max(m.ecvs([m._bring(j, x) for j, x in enumerate(r)])) for r in cv) + math.log(M) + 1
    tol_f = 16 * M * EPS64 * umax * KT
    tol_v = tol_f + 4 * m.n_states * EPS64 * umax * KT
    pp = bias.parameters
    dmax = max(max(abs(hi - lo) for lo, hi in zip(pp["grid_min"], pp["grid_max"])) / sigma ** 2, 1.0)
    tol_dv = 2 * tol_v * dmax
    dt_ = float(np.abs(D[:, 0] - ours[:, 0]).max())
    df = float(np.abs(D[:, 1:] - ours[:, 1:]).max())
    dv = float(np.abs(vb - pl["bias"]).max())
    dg = float(np.abs(gb - pl["dbias"]).max())
    print(f"\n{case}: {m.n_states} states ({m.n_umb} umbrellas{' + P0' if p0 else ''}), {len(recs)} records "
          f"(init + updates), max |DeltaF| {fmax:.1f} kJ/mol, |V| <= {float(np.abs(pl['bias']).max()):.1f}")
    print(f"  DeltaF / rct max|d| {df:.1e} (bound {tol_f:.1e}); V {dv:.1e} (bound {tol_v:.1e}); dV/ds {dg:.1e} "
          f"(bound {tol_dv:.1e}); times {dt_:.1e}")
    assert dt_ <= 1e-12 * max(times) and df <= tol_f and dv <= tol_v and dg <= tol_dv
    assert fmax > 1.0 and float(np.abs(pl["bias"]).max()) > 1.0, "the estimate must actually move"


class _Variant(OPESExpandedMethod):
    mode = None

    def on_sample(self, sample):
        if self.mode == "first_step_kept" and sample["initial"]:
            sample = dict(sample, initial=False)
        if self.mode == "no_update" and self.deltaF is not None:
            return
        super().on_sample(sample)

    def ecvs(self, s, clamp_barrier=False):
        return super().ecvs(s, clamp_barrier=clamp_barrier and self.mode != "no_barrier")

    def _update_deltaF(self, bias, s):
        if self.mode != "no_log_counter":
            return super()._update_deltaF(bias, s)
        self.counter += 1
        arg = (bias - self.rct) / self.kbt
        inc = self.kbt * (arg + math.log1p(math.exp(-arg)) if arg > 0 else math.log1p(math.exp(arg)))
        u = self.ecvs(s)
        for k in range(self.n_states):
            d = -u[k] + (bias - self.rct + self.deltaF[k]) / self.kbt
            self.deltaF[k] += inc - self.kbt * (d + math.log1p(math.exp(-d)) if d > 0 else math.log1p(math.exp(d)))
        self.rct += inc + self.kbt * math.log1p(-1.0 / self.counter)


def test_negative_controls():
    names, cmin, cmax, sigma, K, obs, sp, p0, bar, grid, box = CASES["t_full_p0_barrier"]
    cfg = _config(names, cmin, cmax, sigma, K, obs, sp, p0, bar, grid)
    n = 60 * K + 1
    cv = _walk(names, n, seed=3, box=box)
    ref, _, _, recs = _run(cfg, cv, K)
    fref = np.array(ref.deltaF)
    M = obs + len(recs)
    tol_f = 16 * M * EPS64 * (float(np.abs(fref).max()) / KT + 60.0) * KT
    for mode in ("no_update", "no_log_counter", "no_barrier", "first_step_kept"):
        alt, _, _, _ = _run(cfg, cv, K, type(f"V_{mode}", (_Variant,), {"mode": mode}))
        d = float(np.abs(np.array(alt.deltaF) - fref).max())
        print(f"  negative control {mode}: max |d DeltaF| {d:.2e} kJ/mol (bound {tol_f:.1e})")
        assert d > 100 * tol_f, mode
