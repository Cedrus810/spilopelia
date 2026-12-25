"""Umbrella-sampling analysis by MBAR (2026-12-15, TODOLIST 1215 H4; no OpenMM, no torch).

    PYTHONPATH=src python -m om_sampling.analysis.umbrella RUN_DIR [RUN_DIR ...] --cv x [--bins 50]
        [--range lo,hi] [--discard 0.1] [--blocks 4] [--temperature 300] [--out fes.json]

One run directory per window (the output directory of an api.Job): config.resolved.yaml gives the window's static
biases (harmonic / upper_wall / lower_wall; a bias with an update_schedule is refused, as in opes_dg), colvar.dat the
CV values (FIELDS header; every window must have the same columns). The first `discard` fraction of each window is
dropped. Every window's bias energy u_k is evaluated on every kept frame of every window (opes_dg.static_energy), and
MBAR's self-consistent equations

    f_k = -ln sum_n exp(-u_k(x_n)/kT) / sum_j N_j exp(f_j - u_j(x_n)/kT),   f_0 = 0

are iterated in log space to max|df| < 1e-10 (in kT). The unbiased weight of frame n is
w_n = 1 / sum_j N_j exp(f_j - u_j(x_n)/kT); the free energy along --cv is F(bin) = -kT ln sum_{n in bin} w_n, shifted
to min 0 (empty bins: null). Error: the kept frames of each window are cut into --blocks contiguous blocks; block b of
every window gives an independent MBAR + F; std(ddof 1) / sqrt(blocks) per bin over the blocks where it is finite in
all of them. kT from --temperature, else the first window's run.temperature_K. kJ/mol throughout. Output JSON:
{f_k (kJ/mol), windows, bins (centres), F, F_err, n_frames, iterations, n_eff (Kish effective sample size of the
unbiased weights, MBAR only; 2026-12-16)}; with --cv2 also fes2 = the 2-D F(cv, cv2)
(fes_2d, same weights, no error) (2026-12-16), "frames" = the kept frames per cell (2026-12-23). No conclusions are written.

--method wham (2026-12-16, TODOLIST 1215 H32): binned WHAM (Kumar et al. 1992) on the --cv histogram instead of MBAR.
Every window's biases must act on --cv only (refused otherwise); the bias of window k in bin b is its value at the bin
centre; counts n_kb from the kept frames; iterated in log space

    ln P_b = ln sum_k n_kb - ln sum_k N_k exp(f_k - u_kb),   f_k = -ln sum_b P_b exp(-u_kb),   f_0 = 0

to max|df| < 1e-10; F_b = -kT ln P_b (empty bins null), blocks error as for MBAR. Frames outside --range are left
out (the histogram's domain). Not with --cv2.

--state A --state B (2026-12-16, TODOLIST 1215 H59): dG = G_B - G_A = -kT ln(sum_B w / sum_A w) from the unbiased
MBAR weights, block error over the same blocks as F (opes_dg's box syntax and convention); also in analysis.remd /
analysis.hrex.

--convergence n (2026-12-16, TODOLIST 1215 H66): F recomputed from the first k/n of every window's kept frames, k = 1..n
(same bins, same method); output "convergence": per k the fraction, F, and max |F_k - F_full| over the bins finite in
both (each curve shifted to min 0 as F; a drift of that number with k is the usual convergence check).

--subsample (2026-12-16, TODOLIST 1215 H55): each window's kept frames are thinned to every ceil(g)-th, g the
statistical inefficiency of its --cv series (Chodera et al., J. Chem. Theory Comput. 3, 26 (2007): g = 1 + 2 sum_t
(1 - t/N) C(t), summed until C(t) first drops to <= 0, the fast estimator with increments of 1); output "g" per window.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from .opes_dg import read_colvar, static_energy

KB = 0.0083144626      # kJ/mol/K


def _lse(a: np.ndarray, axis=None, b=None):
    m = np.max(a, axis=axis, keepdims=True)
    s = np.sum(np.exp(a - m) * (1.0 if b is None else b), axis=axis, keepdims=True)
    out = np.log(s) + m
    return out.squeeze(axis) if axis is not None else float(out.reshape(()))


def mbar(u_kn: np.ndarray, n_k: np.ndarray, tol: float = 1e-10, max_iter: int = 100000):
    """u_kn (K, N) reduced energies (u/kT) of every window on every frame; n_k frames per window (sum = N).
    Returns (f_k reduced, log w_n normalised so sum w = 1, iterations)."""
    u_kn = np.asarray(u_kn, dtype=np.float64)
    n_k = np.asarray(n_k, dtype=np.float64)
    ln = np.log(n_k)
    f = np.zeros(len(n_k))
    for it in range(1, max_iter + 1):
        log_den = _lse(ln[:, None] + f[:, None] - u_kn, axis=0)          # (N,)
        f_new = -_lse(-u_kn - log_den[None, :], axis=1)
        f_new -= f_new[0]
        if np.max(np.abs(f_new - f)) < tol:
            f = f_new
            break
        f = f_new
    else:
        raise RuntimeError(f"MBAR did not converge in {max_iter} iterations")
    logw = -_lse(ln[:, None] + f[:, None] - u_kn, axis=0)
    return f, logw - _lse(logw), it


def state_dg(names, data, logw, states, kt):
    """dG = G_second - G_first (kJ/mol) of two state boxes [(name, [(cv, lo, hi), ...]), ...] from frame log weights
    (TODOLIST 1215 H59; opes_dg's convention). None when a state holds no frame."""
    lw = np.asarray(logw, dtype=np.float64)
    tot = []
    for _, box in states:
        m = np.ones(len(data), dtype=bool)
        for cv, lo, hi in box:
            if cv not in names:
                raise ValueError(f"state CV {cv!r} not in colvar columns {names}")
            v = data[:, names.index(cv)]
            m &= (v >= lo) & (v <= hi)
        if not m.any():
            return None
        tot.append(_lse(lw[m]))
    return float(-kt * (tot[1] - tot[0]))


def _block_err(vals):
    v = [x for x in vals if x is not None]
    return float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 and len(v) == len(vals) else None


def kish(logw) -> float:
    """Kish effective sample size (sum w)^2 / sum w^2 of log weights (TODOLIST 1215 H57)."""
    lw = np.asarray(logw, dtype=np.float64)
    lw = lw[np.isfinite(lw)]
    if len(lw) == 0:
        return 0.0
    return float(np.exp(2 * _lse(lw) - _lse(2 * lw)))


def statistical_inefficiency(x) -> float:
    """g = 1 + 2 sum_{t>=1} (1 - t/N) C(t)/C(0), stopped at the first C(t) <= 0 (Chodera et al. 2007); >= 1."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    d = x - x.mean()
    c0 = float(d @ d) / n
    if n < 3 or c0 <= 0:
        return 1.0
    g = 1.0
    for t in range(1, n - 1):
        c = float(d[:-t] @ d[t:]) / (n - t) / c0
        if c <= 0:
            break
        g += 2.0 * c * (1.0 - t / n)
    return max(1.0, g)


def wham(u_kb: np.ndarray, n_kb: np.ndarray, tol: float = 1e-10, max_iter: int = 100000):
    """Binned WHAM: u_kb (K, B) reduced bias at the bin centres, n_kb (K, B) counts. Returns (f_k reduced, f_0 = 0;
    ln P_b normalised, -inf for empty bins; iterations)."""
    u_kb = np.asarray(u_kb, dtype=np.float64)
    n_kb = np.asarray(n_kb, dtype=np.float64)
    ln = np.log(n_kb.sum(1))
    tot = n_kb.sum(0)
    hit = tot > 0
    lnum = np.log(tot[hit])
    u = u_kb[:, hit]
    f = np.zeros(len(ln))
    for it in range(1, max_iter + 1):
        lp = lnum - _lse(ln[:, None] + f[:, None] - u, axis=0)
        f_new = -_lse(lp[None, :] - u, axis=1)
        f_new -= f_new[0]
        if np.max(np.abs(f_new - f)) < tol:
            f = f_new
            break
        f = f_new
    else:
        raise RuntimeError(f"WHAM did not converge in {max_iter} iterations")
    lp = lnum - _lse(ln[:, None] + f[:, None] - u, axis=0)
    out = np.full(n_kb.shape[1], -np.inf)
    out[hit] = lp - _lse(lp)
    return f, out, it


def fes_1d(x: np.ndarray, logw: np.ndarray, edges: np.ndarray, kt: float) -> np.ndarray:
    """F per bin (kJ/mol, min 0, NaN where empty) from frame values x and log weights."""
    idx = np.digitize(x, edges) - 1
    F = np.full(len(edges) - 1, np.nan)
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            F[b] = -kt * _lse(logw[m])
    return F - np.nanmin(F)


def fes_2d(x: np.ndarray, y: np.ndarray, logw: np.ndarray, ex: np.ndarray, ey: np.ndarray, kt: float) -> np.ndarray:
    """F[i, j] on the (x bin i, y bin j) grid (kJ/mol, min 0, NaN where empty); 2026-12-16 (TODOLIST 1215 H16)."""
    ix, iy = np.digitize(x, ex) - 1, np.digitize(y, ey) - 1
    nx, ny = len(ex) - 1, len(ey) - 1
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    flat = ix[ok] * ny + iy[ok]
    lw = logw[ok]
    F = np.full(nx * ny, np.nan)
    m = lw.max() if len(lw) else 0.0
    acc = np.zeros(nx * ny)
    np.add.at(acc, flat, np.exp(lw - m))
    hit = acc > 0
    F[hit] = -kt * (np.log(acc[hit]) + m)
    F = F.reshape(nx, ny)
    return F - np.nanmin(F)


def load_windows(run_dirs, discard: float):
    """[(name, cfg, names, data_kept)] with identical colvar columns."""
    from ..spec.config import load_config
    out = []
    for d in run_dirs:
        cfg = load_config(os.path.join(d, "config.resolved.yaml"))
        names, data = read_colvar(os.path.join(d, "colvar.dat"))
        if out and names != out[0][2]:
            raise ValueError(f"{d}: colvar columns {names} differ from {out[0][2]} ({run_dirs[0]})")
        k0 = int(round(discard * len(data)))
        out.append((d, cfg, names, data[k0:]))
    if not out:
        raise ValueError("no windows")
    return out


def _wham_fes(windows, sel, names, cv, edges, kt):
    """(f_k reduced, F per bin kJ/mol min 0 NaN where empty, iterations) by binned WHAM on frames sel[k] of window k."""
    centres = 0.5 * (edges[1:] + edges[:-1])
    probe = np.zeros((len(centres), len(names)))
    probe[:, names.index(cv)] = centres
    u = np.array([static_energy(w[1], names, probe)[0] for w in windows]) / kt
    n = np.array([np.histogram(w[3][s, names.index(cv)], edges)[0] for w, s in zip(windows, sel)])
    if np.any(n.sum(1) == 0):
        raise ValueError("a window has no frames inside the histogram range")
    f, lp, it = wham(u, n)
    F = np.where(np.isfinite(lp), -kt * lp, np.nan)
    return f, F - np.nanmin(F), it


def analyse(windows, cv: str, kt: float, bins: int = 50, rng=None, blocks: int = 4, cv2=None, rng2=None,
            method: str = "mbar", states=None) -> dict:
    names = windows[0][2]
    if cv not in names:
        raise ValueError(f"CV {cv!r} not in colvar columns {names}")
    if method == "wham":
        if cv2 is not None:
            raise ValueError("--method wham: 1-D only (no --cv2)")
        other = sorted({c for w in windows for b in w[1].biases for c in b.cvs} - {cv})
        if other:
            raise ValueError(f"--method wham: the windows' biases also act on {other} (WHAM on --cv needs biases "
                             f"of --cv only; use MBAR)")
    data = np.vstack([w[3] for w in windows])
    n_k = np.array([len(w[3]) for w in windows])
    if np.any(n_k == 0):
        raise ValueError("a window has no frames after the discard")
    x = data[:, names.index(cv)]
    lo, hi = (float(x.min()), float(x.max())) if rng is None else rng
    edges = np.linspace(lo, hi, bins + 1)
    edges[-1] = np.nextafter(edges[-1], np.inf)                      # the maximum falls in the last bin
    n_eff = None
    if method == "wham":
        f, F, it = _wham_fes(windows, [slice(None)] * len(windows), names, cv, edges, kt)
    else:
        u = np.array([static_energy(w[1], names, data)[0] for w in windows]) / kt
        f, logw, it = mbar(u, n_k)
        F = fes_1d(x, logw, edges, kt)
        n_eff = kish(logw)
    if states is not None and method == "wham":
        raise ValueError("--state needs MBAR frame weights (not --method wham)")
    dg = None if states is None else state_dg(names, data, logw, states, kt)
    dgb, fkb = [], []
    Fb = []
    for b in range(blocks):                                          # block b of every window
        sel = [np.array_split(np.arange(len(w[3])), blocks)[b] for w in windows]
        if method == "wham":
            fw, Fw, _ = _wham_fes(windows, sel, names, cv, edges, kt)
            fkb.append(fw * kt)
            Fb.append(Fw)
            continue
        db = np.vstack([w[3][s] for w, s in zip(windows, sel)])
        ub = np.array([static_energy(w[1], names, db)[0] for w in windows]) / kt
        fbk, lw, _ = mbar(ub, np.array([len(s) for s in sel]))
        fkb.append(fbk * kt)
        Fb.append(fes_1d(db[:, names.index(cv)], lw, edges, kt))
        if states is not None:
            dgb.append(state_dg(names, db, lw, states, kt))
    Fb = np.array(Fb)
    ok = np.all(np.isfinite(Fb), axis=0)
    err = np.where(ok, np.std(Fb, axis=0, ddof=1) / np.sqrt(blocks), np.nan) if blocks > 1 else np.full(bins, np.nan)
    nan = lambda a: [None if not np.isfinite(v) else float(v) for v in a]   # noqa: E731
    fes2 = None
    if cv2 is not None:                                              # 2-D F(cv, cv2), same weights (H16)
        if cv2 not in names:
            raise ValueError(f"CV {cv2!r} not in colvar columns {names}")
        y = data[:, names.index(cv2)]
        lo2, hi2 = (float(y.min()), float(y.max())) if rng2 is None else rng2
        e2 = np.linspace(lo2, hi2, bins + 1)
        e2[-1] = np.nextafter(e2[-1], np.inf)
        F2 = fes_2d(x, y, logw, edges, e2, kt)
        fes2 = {"cv2": cv2, "bins2": [float(v) for v in 0.5 * (e2[1:] + e2[:-1])], "F": [nan(r) for r in F2],
                "frames": np.histogram2d(x, y, bins=[edges, e2])[0].astype(int).tolist()}
    return {"fes2": fes2, "windows": [w[0] for w in windows], "f_k": [float(v * kt) for v in f], "cv": cv, "kT": kt,
            "bins": [float(v) for v in 0.5 * (edges[1:] + edges[:-1])], "F": nan(F), "F_err": nan(err),
            "n_frames": [int(n) for n in n_k], "iterations": int(it), "blocks": blocks, "method": method, "n_eff": n_eff,
            "f_k_err": (np.std(fkb, axis=0, ddof=1) / np.sqrt(blocks)).tolist() if len(fkb) > 1 else None,
            "dG": None if states is None else {"states": [st[0] for st in states], "dG": dg, "dG_err": _block_err(dgb)}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--cv", required=True)
    ap.add_argument("--bins", type=int, default=50)
    ap.add_argument("--range", default=None, help="lo,hi of the histogram (default: data range)")
    ap.add_argument("--discard", type=float, default=0.1)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--cv2", default=None, help="second CV: also the 2-D F(cv, cv2) (same bins count)")
    ap.add_argument("--range2", default=None, help="lo,hi for --cv2 (use --range2=lo,hi for negative lo)")
    ap.add_argument("--method", choices=("mbar", "wham"), default="mbar")
    ap.add_argument("--subsample", action="store_true", help="thin each window by its statistical inefficiency")
    ap.add_argument("--convergence", type=int, default=None, help="F from the first k/n of each window, k = 1..n")
    ap.add_argument("--state", action="append", default=None,
                    help='"NAME:cv=lo,hi[&cv=lo,hi]", twice: dG = G_second - G_first with block error')
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    wins = load_windows(a.run_dirs, a.discard)
    gs = None
    if a.subsample:
        gs = []
        for i, (d, cfg, names, data) in enumerate(wins):
            if a.cv not in names:
                raise ValueError(f"CV {a.cv!r} not in colvar columns {names}")
            g = statistical_inefficiency(data[:, names.index(a.cv)])
            gs.append(g)
            wins[i] = (d, cfg, names, data[::int(np.ceil(g))])
    t = a.temperature if a.temperature is not None else (wins[0][1].extra.get("run") or {}).get("temperature_K")
    if t is None:
        raise SystemExit("no temperature: pass --temperature (the first window's run.temperature_K is missing)")
    rng = None if a.range is None else tuple(float(v) for v in a.range.split(","))
    rng2 = None if a.range2 is None else tuple(float(v) for v in a.range2.split(","))
    states = None
    if a.state:
        from .opes_dg import parse_state
        if len(a.state) != 2:
            raise SystemExit("--state: exactly two")
        states = [parse_state(x) for x in a.state]
    res = analyse(wins, a.cv, KB * float(t), a.bins, rng, a.blocks, a.cv2, rng2, a.method, states)
    if gs is not None:
        res["g"] = gs
    if a.convergence:
        Ffull = np.array([np.nan if v is None else v for v in res["F"]])
        conv = []
        rng_used = (res["bins"][0] - 0.5 * (res["bins"][1] - res["bins"][0]),
                    res["bins"][-1] + 0.5 * (res["bins"][1] - res["bins"][0])) if rng is None else rng
        for k in range(1, a.convergence + 1):
            part = [(d, cfg, names, data[: max(1, int(len(data) * k / a.convergence))]) for d, cfg, names, data in wins]
            rk = analyse(part, a.cv, KB * float(t), a.bins, rng_used, 1, None, None, a.method)
            Fk = np.array([np.nan if v is None else v for v in rk["F"]])
            ok = np.isfinite(Fk) & np.isfinite(Ffull)
            conv.append({"fraction": k / a.convergence, "F": rk["F"],
                         "max_abs_diff": float(np.abs(Fk - Ffull)[ok].max()) if ok.any() else None})
        res["convergence"] = conv
    txt = json.dumps(res, indent=1)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
