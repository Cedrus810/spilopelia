"""Basins of a 1-D or 2-D free-energy surface and the path of lowest barrier between two of them (2026-12-23, TODOLIST 18).
No OpenMM, no torch.

    PYTHONPATH=src python -m om_sampling.analysis.fes_path FES.json [--periodic cv=6.283185307179586 ...] [--kt X | --temperature T]
        [--min-depth D] [--from I|x,y --to J|x,y] [--colvar RUN_DIR ...] [--out path.json]

FES.json: the output of analysis.sum_hills, analysis.umbrella (F, or fes2 with --cv2) or analysis.opes_dg (fes, or fes2:
the mean over its runs), or {"cvs", "axes", "F"} with F nested [i][j]. Cells without a value (null) are unknown: they
belong to no basin and no path crosses them, nor passes diagonally between two of them.

--min-frames N (2-D surfaces of analysis.umbrella): cells with fewer than N frames count as unknown. Needed after umbrella windows along a path: a single frame far from every
window carries a huge weight, its cell looks deep, and it can become the zero of F and the start of the path. The error of a cell with N independent frames is about kT / sqrt(N).

--periodic: that axis wraps if the last bin's next neighbour is the first one (distance <= 1.5 bins); otherwise the two ends
stay apart and "wrapped" says false.

Basins: cells are taken in order of rising F and each joins its lowest neighbour's basin. Where two basins meet for the
first time, F is the saddle between them; a basin whose saddle is less than --min-depth (default kT) above its own minimum
is part of the other one. G of a basin = -kT ln sum exp(-F / kT) over its cells, lowest = 0. saddles[i][j] = the lowest
maximum of F over all grid paths from i to j.

Path from --from to --to (basin numbers of the output, or points; default the two basins of lowest G): first the smallest
possible maximum F* is found (minimax Dijkstra, 8 neighbours in 2-D); among all paths that stay at or below F*, the one with the
smallest sum of exp(F / kT) dl is taken (dl in bins), which keeps it in the valley away from the saddle. "barrier" = F* - F
at the starting cell, "barrier_back" the same at the last one: the noise of these single cells goes straight in. "barrier_basin" / "barrier_basin_back" = F* minus the free energy of
the whole basin around that cell, -kT ln sum exp(-F / kT) over its cells, "dG_basins" = last minus first: use these on sampled surfaces (F* still belongs to a cell, so finer
bins raise barrier_basin by kT ln of the ratio of cell areas; dG_basins does not depend on the bins). --colvar RUN_DIR (or colvar-style files): for each path cell the frame closest to its centre among
the frames inside the cell, null if no frame was ever there. The grid sets the resolution: F is not interpolated. No
conclusions are written.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import sys

import numpy as np

KB = 0.0083144626


def _arr(F):
    return np.array([[np.nan if v is None else v for v in r] if isinstance(r, list) else (np.nan if r is None else r) for r in F],
                    dtype=np.float64)


def _runs_mean(Fs):
    A = np.array([_arr(F) for F in Fs])
    n = np.isfinite(A).sum(0)
    return np.where(n > 0, np.where(np.isfinite(A), A, 0.0).sum(0) / np.maximum(n, 1), np.nan)


def load(path, min_frames=0) -> tuple:
    """(names, axes, F, kT or None) of the JSONs in the module docstring; cells with fewer than min_frames frames become unknown"""
    d = json.load(open(path))
    kt = d.get("kT")
    f2 = d.get("fes2")
    if f2 and "F_runs" in f2:
        return list(f2["cvs"]), [np.array(f2["bins1"]), np.array(f2["bins2"])], _runs_mean(f2["F_runs"]), kt
    if f2:
        F = _arr(f2["F"])
        if min_frames:
            if "frames" not in f2:
                raise ValueError(f"{path}: no frames per cell in the file (run analysis.umbrella again)")
            F = np.where(np.array(f2["frames"]) >= min_frames, F, np.nan)
        return [d["cv"], f2["cv2"]], [np.array(d["bins"]), np.array(f2["bins2"])], F, kt
    if min_frames:
        raise ValueError(f"{path}: --min-frames needs the 2-D surface of analysis.umbrella")
    if d.get("fes") and "F_runs" in d["fes"]:
        return [d["fes"]["cv"]], [np.array(d["fes"]["bins"])], _runs_mean(d["fes"]["F_runs"]), kt
    if "axes" in d:
        ax = [np.array(a, dtype=np.float64) for a in d["axes"]]
        F = _arr(d["F"])
        if F.ndim == 1 and len(ax) == 2:                      # sum_hills: first CV fastest
            F = F.reshape(len(ax[1]), len(ax[0])).T
        return list(d["cvs"]), ax, F, kt
    if "bins" in d:
        return [d["cv"]], [np.array(d["bins"])], _arr(d["F"]), kt
    raise ValueError(f"{path}: no free-energy surface found")


class Grid:
    def __init__(self, axes, F, periods):
        self.axes, self.F, self.shape = axes, np.asarray(F, dtype=np.float64), np.asarray(F).shape
        if len(axes) not in (1, 2) or self.shape != tuple(len(a) for a in axes):
            raise ValueError(f"F has shape {self.shape} for axes of {[len(a) for a in axes]} points (1-D or 2-D)")
        self.periods = [float(p or 0.0) for p in periods]
        self.dx = [float(np.median(np.diff(a))) if len(a) > 1 else 1.0 for a in axes]
        self.wrap = [p > 0 and 0 < a[0] + p - a[-1] <= 1.5 * h for a, p, h in zip(axes, self.periods, self.dx)]
        self.ok = np.isfinite(self.F)

    def _shift(self, c, d):
        out = []
        for i, k, n, w in zip(c, d, self.shape, self.wrap):
            j = i + k
            if not 0 <= j < n:
                if not w:
                    return None
                j %= n
            out.append(j)
        return tuple(out)

    def neighbours(self, c):
        """[(cell, step length in bins)] of the known cells next to c"""
        out = []
        dirs = [(-1,), (1,)] if len(c) == 1 else [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
        for d in dirs:
            q = self._shift(c, d)
            if q is None or q == c or not self.ok[q]:
                continue
            if len(d) == 2 and d[0] and d[1] and not (self.ok[self._shift(c, (d[0], 0))] or self.ok[self._shift(c, (0, d[1]))]):
                continue
            out.append((q, math.sqrt(sum(k * k for k in d))))
        return out

    def cell(self, x):
        """known cell that contains the point x, or an error"""
        c = []
        for v, a, p, h, w in zip(x, self.axes, self.periods, self.dx, self.wrap):
            d = np.abs(a - v) if p <= 0 else np.abs(np.remainder(a - v + p / 2, p) - p / 2)
            c.append(int(np.argmin(d)))
            if d[c[-1]] > 0.75 * h:
                raise ValueError(f"point {list(x)} is outside the grid")
        if not self.ok[tuple(c)]:
            raise ValueError(f"point {list(x)}: F is unknown there")
        return tuple(c)

    def point(self, c):
        return [float(a[i]) for a, i in zip(self.axes, c)]


def basins(g: Grid, kt, min_depth) -> dict:
    """{label (shape, -1 unknown), minima [cell], saddles (n, n) inf where not connected}, basins sorted by G"""
    F = g.F
    cells = [tuple(int(v) for v in c) for c in np.argwhere(g.ok)]
    cells.sort(key=lambda c: F[c])
    label = np.full(g.shape, -1)
    minima, merged, comp, sad = [], [], [], {}               # merged[b] = basin b now belongs to; comp[b] = connected set

    def top(b):
        while merged[b] != b:
            b = merged[b]
        return b
    for c in cells:
        nb = [q for q, _ in g.neighbours(c) if label[q] >= 0]
        if not nb:
            label[c] = len(minima)
            merged.append(len(minima))
            comp.append({len(minima)})
            minima.append(c)
            continue
        low = min(nb, key=lambda q: F[q])
        label[c] = label[low]
        for q in sorted(nb, key=lambda q: F[q]):
            a, b = top(label[c]), top(label[q])
            if b in comp[a]:
                continue
            for i in comp[a]:
                for j in comp[b]:
                    sad[(i, j)] = sad[(j, i)] = F[c]
            both = comp[a] | comp[b]
            ra, rb = (min(comp[k], key=lambda i: F[minima[i]]) for k in (a, b))
            hi, lo = (b, a) if F[minima[rb]] >= F[minima[ra]] else (a, b)
            if F[c] - F[minima[hi]] < min_depth and len(comp[hi]) == 1:
                merged[hi] = lo
                both = both - {hi}
            for i in both:
                comp[i] = both
    keep = [b for b in range(len(minima)) if merged[b] == b]
    full = np.array([top(b) for b in range(len(minima))] + [-1])
    label = np.where(label >= 0, full[label], -1)
    G = {b: -kt * (np.log(np.sum(np.exp(-(F[label == b] - F[minima[b]]) / kt))) - F[minima[b]] / kt) for b in keep}
    keep.sort(key=lambda b: G[b])
    out = np.full(g.shape, -1)
    for k, b in enumerate(keep):
        out[label == b] = k
    S = np.array([[F[minima[a]] if a == b else sad.get((a, b), np.inf) for b in keep] for a in keep])
    return {"label": out, "minima": [minima[b] for b in keep], "G": np.array([G[b] - G[keep[0]] for b in keep]), "saddles": S}


def lowest_barrier(g: Grid, a, b, kt):
    """(cells of the path, F*) or (None, None) if the known cells do not connect a and b"""
    F = g.F
    best, heap = {a: F[a]}, [(F[a], a)]
    while heap:
        v, c = heapq.heappop(heap)
        if c == b:
            break
        if v > best[c]:
            continue
        for q, _ in g.neighbours(c):
            w = max(v, F[q])
            if w < best.get(q, np.inf):
                best[q] = w
                heapq.heappush(heap, (w, q))
    if b not in best:
        return None, None
    top = best[b]
    e = lambda c: math.exp((F[c] - top) / kt)                                              # noqa: E731
    cost, prev, heap = {a: 0.0}, {}, [(0.0, a)]
    while heap:
        v, c = heapq.heappop(heap)
        if c == b:
            break
        if v > cost[c]:
            continue
        for q, dl in g.neighbours(c):
            if F[q] > top:
                continue
            w = v + 0.5 * dl * (e(c) + e(q))
            if w < cost.get(q, np.inf):
                cost[q], prev[q] = w, c
                heapq.heappush(heap, (w, q))
    path = [b]
    while path[-1] != a:
        path.append(prev[path[-1]])
    return path[::-1], float(top)


def cell_frames(g: Grid, names, sources, path):
    """for every path cell the frame nearest to its centre, scaled by the bin width"""
    from .opes_dg import read_colvar
    best = [None] * len(path)
    where = {c: k for k, c in enumerate(path)}
    for src in sources:
        cols, data = read_colvar(src if os.path.isfile(src) else os.path.join(src, "colvar.dat"))
        miss = [n for n in names if n not in cols]
        if miss:
            raise ValueError(f"{src}: CVs {miss} not in colvar columns {cols}")
        X = data[:, [cols.index(n) for n in names]]
        idx, off = [], np.zeros(len(X))
        for j, (ax, p, h) in enumerate(zip(g.axes, g.periods, g.dx)):
            d = X[:, j, None] - ax[None]
            d = np.remainder(d + p / 2, p) - p / 2 if p > 0 else d
            i = np.argmin(np.abs(d), axis=1)
            u = np.abs(d[np.arange(len(X)), i]) / h
            idx.append(np.where(u <= 0.5 + 1e-9, i, -1))
            off += u * u
        for r in range(len(X)):
            k = where.get(tuple(int(i[r]) for i in idx))
            if k is not None and (best[k] is None or off[r] < best[k][0]):
                step = int(data[r, cols.index("step")]) if "step" in cols else None
                best[k] = (float(off[r]), {"source": str(src), "row": int(r), "step": step, "cvs": [float(v) for v in X[r]]})
    return [None if b is None else b[1] for b in best]


def analyse(names, axes, F, kt, periods=None, min_depth=None, start=None, end=None, sources=()) -> dict:
    periods = periods or {}
    g = Grid(axes, F, [periods.get(n, 0.0) for n in names])
    if not g.ok.any():
        raise ValueError("F has no known cell")
    bs = basins(g, kt, kt if min_depth is None else float(min_depth))
    n = len(bs["minima"])
    out = {"cvs": names, "kT": kt, "min_depth": kt if min_depth is None else float(min_depth), "periods": g.periods,
           "wrapped": [bool(w) for w in g.wrap], "bin_width": g.dx, "unknown_cells": int((~g.ok).sum()),
           "basins": [{"basin": k, "minimum": g.point(c), "F_min": float(g.F[c]), "G": float(bs["G"][k]),
                       "cells": int((bs["label"] == k).sum())} for k, c in enumerate(bs["minima"])],
           "saddles": [[None if not np.isfinite(v) else float(v) for v in r] for r in bs["saddles"]],
           "label": bs["label"].tolist(), "path": None}

    def where(v, dflt):
        if v is None:
            return bs["minima"][dflt] if dflt < n else None
        if isinstance(v, (int, np.integer)):
            if not 0 <= v < n:
                raise ValueError(f"basin {v}: there are {n}")
            return bs["minima"][v]
        return g.cell(v)
    a, b = where(start, 0), where(end, 1)
    if a is None or b is None:
        return out
    path, top = lowest_barrier(g, a, b, kt)
    if path is None:
        out["path"] = {"from": g.point(a), "to": g.point(b), "connected": False}
        return out
    Fp = [float(g.F[c]) for c in path]
    k = int(np.argmax(Fp))
    fr = cell_frames(g, names, sources, path) if sources else None
    whole = lambda c: float(g.F[c] - kt * np.log(np.sum(np.exp(-(g.F[bs["label"] == bs["label"][c]] - g.F[c]) / kt))))      # noqa: E731
    ga, gb = whole(a), whole(b)
    out["path"] = {"from": g.point(a), "to": g.point(b), "connected": True, "points": [g.point(c) for c in path], "F": Fp,
                   "saddle_index": k, "saddle": g.point(path[k]), "barrier": top - Fp[0], "barrier_back": top - Fp[-1],
                   "barrier_basin": top - ga, "barrier_basin_back": top - gb, "dG_basins": gb - ga, "frames": fr}
    return out


def _where(text):
    return None if text is None else int(text) if text.strip().isdigit() else [float(v) for v in text.split(",")]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("fes")
    ap.add_argument("--periodic", action="append", default=[], help="cv=period")
    ap.add_argument("--kt", type=float, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--min-depth", type=float, default=None, help="kJ/mol (default kT)")
    ap.add_argument("--from", dest="start", default=None, help="basin number or x[,y] (use --from=-1.2,0.5)")
    ap.add_argument("--to", dest="end", default=None)
    ap.add_argument("--min-frames", type=int, default=0)
    ap.add_argument("--colvar", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    names, axes, F, kt = load(a.fes, a.min_frames)
    kt = a.kt if a.kt is not None else KB * a.temperature if a.temperature is not None else kt
    if kt is None:
        raise SystemExit("kT is not in the file: pass --temperature or --kt")
    per = {k: float(v) for k, v in (p.split("=") for p in a.periodic)}
    if set(per) - set(names):
        raise SystemExit(f"--periodic {sorted(set(per) - set(names))}: the surface has {names}")
    txt = json.dumps(analyse(names, axes, F, kt, per, a.min_depth, _where(a.start), _where(a.end), a.colvar), indent=1)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
