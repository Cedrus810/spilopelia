"""Compare two 1-D free-energy profiles from this package's analyses (2026-12-16, TODOLIST 1215 H78). No OpenMM.

    PYTHONPATH=src python -m om_sampling.analysis.fes_compare A.json B.json [--range=lo,hi] [--out cmp.json]

Each JSON: {"bins", "F"[, "F_err"]} (umbrella / remd / hrex / gamd / ...) or {"fes": {"bins", "F_mean"}} (opes_dg
--fes). B is linearly interpolated onto A's bin centres inside B's range (no extrapolation); bins where either is
null are dropped; --range restricts the comparison. The free-energy offset is arbitrary: B is shifted by the
(weighted, 1 / (err_A^2 + err_B^2) when both carry F_err, else uniform) mean difference, then reported: the number of
bins, RMSD, max |A - B|, and with errors the max |z| = |A - B| / sqrt(err_A^2 + err_B^2) and chi^2 / dof (dof = n - 1:
one offset fitted). No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def _load(path):
    d = json.load(open(path))
    if "fes" in d and isinstance(d["fes"], dict):
        b, F, E = d["fes"]["bins"], d["fes"]["F_mean"], None
    else:
        b, F, E = d["bins"], d["F"], d.get("F_err")
    f = lambda a: np.array([np.nan if v is None else v for v in a], dtype=np.float64)   # noqa: E731
    return np.asarray(b, dtype=np.float64), f(F), None if E is None else f(E)


def compare(ba, Fa, Ea, bb, Fb, Eb, rng=None) -> dict:
    order = np.argsort(bb)
    bb, Fb = bb[order], Fb[order]
    Eb = None if Eb is None else Eb[order]
    okb = np.isfinite(Fb)
    inside = (ba >= bb[okb].min()) & (ba <= bb[okb].max())
    Fi = np.full(len(ba), np.nan)
    Fi[inside] = np.interp(ba[inside], bb[okb], Fb[okb])
    Ei = None
    if Eb is not None:
        oke = okb & np.isfinite(Eb)
        Ei = np.full(len(ba), np.nan)
        Ei[inside] = np.interp(ba[inside], bb[oke], Eb[oke]) if oke.any() else np.nan
    ok = np.isfinite(Fa) & np.isfinite(Fi)
    if rng is not None:
        ok &= (ba >= rng[0]) & (ba <= rng[1])
    if Ea is not None and Ei is not None:
        ok &= np.isfinite(Ea) & np.isfinite(Ei)
    if ok.sum() < 2:
        raise ValueError(f"fes_compare: {int(ok.sum())} common bins (need >= 2)")
    d = Fa[ok] - Fi[ok]
    if Ea is not None and Ei is not None:
        var = Ea[ok] ** 2 + Ei[ok] ** 2
        w = 1.0 / np.maximum(var, 1e-300)
        off = float((w * d).sum() / w.sum())
    else:
        var, off = None, float(d.mean())
    r = d - off
    out = {"bins_compared": int(ok.sum()), "offset": off, "rmsd": float(np.sqrt(np.mean(r * r))),
           "max_abs": float(np.abs(r).max()), "bins": ba[ok].tolist(), "diff": r.tolist()}
    if var is not None:
        z = r / np.sqrt(var)
        out.update({"max_abs_z": float(np.abs(z).max()), "chi2_per_dof": float((z * z).sum() / (len(z) - 1))})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--range", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rng = None if a.range is None else tuple(float(v) for v in a.range.split(","))
    res = compare(*_load(a.a), *_load(a.b), rng=rng)
    txt = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
