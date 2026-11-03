"""Subsampled eABF + CZAR on the Sidecar (design v0.3 §7.3 ②-a; proposal docs/design_abf.md, user decisions A1-A6,
2026-10-20; two CVs: docs/design_abf_2d.md, user decisions B1-B6, 2026-11-03). numpy / math, and scipy.sparse for the
two-CV table (the Sidecar does not import torch).

Each CV xi has an extended variable lambda (an OpenMM dummy pair, runtime PathBEABF) coupled by 0.5 kappa (xi - lambda)^2.
The MD sends (xi, lambda) at every segment boundary (lambda in the sample's `aux`); this method accumulates
  * the ABF grid over lambda: count and sum of the spring force kappa (xi - lambda) acting on lambda; the ABF bias
    force on lambda in a bin is -factor * sum / count, factor = clamp(2 count / FULLSAMPLES - 1, 0, MAXFACTOR);
  * the CZAR grid over xi: count and sum of the same spring force; dA/dxi = -sum / count - kT d ln count / dxi.
Both are a port of PLUMED 2.10 src/drr (line numbers of 2.10.1): DynamicReferenceRestraining::calculate (:753-791:
spring length = difference(fict, real), stored force kappa (real - fict), fict brought back into the periodic domain
before it is binned), ABF::store_getbias (DRR.cpp:429), DRRForceGrid::store / getGradient / getCountsLogDerivative
(DRR.cpp:164-298), CZAR::getGradient (DRR.cpp:479), index1D (DRR.cpp:73: floor((x - min) / width), x = max goes to the
last bin), isInBoundary (closed [min, max]), defaults (DynamicReferenceRestraining.cpp:584 kappa = kT / width^2 with
kT through EXTTEMP = kT / kB, :600 mass = kappa tau^2 / (4 pi^2)).
Differences from PLUMED DRR (stated, design §1/§3): samples only at segment boundaries (FULLSAMPLES counts boundary
samples); lambda is integrated by the system's integrator (its temperature and friction); the bias reaches the MD as a
potential table over lambda; one CV (this paragraph): nodes at the bin edges, U(e_{j+1}) = U(e_j) + b_j width with
b_j = factor_j sum_j / count_j (the exact integral of PLUMED's piecewise-constant bias force); for a periodic CV the
mean of b_j is removed so the table closes over the period (PLUMED applies the force directly and needs no closure).
Two CVs (EABF2DMethod): the same estimators on PLUMED's N-D grid layout (DRRGridND); the table is the least-squares
potential of the ABF bias field (GradientIntegrator), so only its conservative part acts on lambda (decision B2).
No PLUMED oracle: the local PLUMED build has no DRR action (boost_serialization off); validation in tests/eabf.
"""
from __future__ import annotations

import math

from .metad import KB_PLUMED


def _pbc(x: float) -> float:
    """Tools::pbc, round-toward-zero branch (as sidecar/methods/metad.py)."""
    y = x + 100.0
    return y - int(y + 0.5) if y >= 0 else y - int(y - 0.5)


class Axis:
    """DRRAxis + the periodic Value operations PLUMED applies to the CV / fictitious variable."""

    def __init__(self, lo: float, hi: float, nbins: int, period: float):
        self.min, self.max, self.nbins = float(lo), float(hi), int(nbins)
        self.width = (self.max - self.min) / float(self.nbins)
        self.periodic = period > 0
        # the domain of a periodic CV is [-pi, pi] (PathBEABF requires the grid to be that domain)
        self.dmin, self.dmax = (-math.pi, math.pi) if self.periodic else (0.0, 0.0)
        self.real_periodic = self.periodic and abs(self.dmax - self.max) < self.width and \
            abs(self.dmin - self.min) < self.width

    def difference(self, a: float, b: float) -> float:
        """Value::difference(a, b) = b - a, wrapped for a periodic CV."""
        if not self.periodic:
            return b - a
        mmm = self.dmax - self.dmin
        return _pbc((b - a) * (1.0 / mmm)) * mmm

    def bring_back(self, x: float) -> float:
        """Value::bringBackInPbc: min + (max-min)/2 + difference(min + (max-min)/2, x)."""
        if not self.periodic:
            return x
        mid = self.dmin + (self.dmax - self.dmin) / 2.
        return mid + self.difference(mid, x)

    def inside(self, x: float) -> bool:
        return not (x < self.min or x > self.max)

    def index(self, x: float) -> int:
        idx = int(math.floor((x - self.min) / self.width))
        return self.nbins - 1 if idx == self.nbins else idx


class DRRGrid:
    """DRRForceGrid for one CV (A3): per bin a sample count and the accumulated force."""

    def __init__(self, axis: Axis):
        self.ax = axis
        self.counts = [0] * axis.nbins
        self.forces = [0.0] * axis.nbins

    def store(self, x: float, f: float) -> bool:
        if not self.ax.inside(x):
            return False
        k = self.ax.index(x)
        self.counts[k] += 1
        self.forces[k] += f
        return True

    def store_getbias(self, x: float, f: float, fullsamples: float, maxfactor: float) -> float:
        """ABF::store_getbias: accumulate, return the bias force on the variable (0 outside the grid)."""
        if not self.ax.inside(x):
            return 0.0
        k = self.ax.index(x)
        self.counts[k] += 1
        factor = 2 * float(self.counts[k]) / fullsamples - 1
        factor = 0 if factor < 0 else maxfactor if factor > maxfactor else factor
        self.forces[k] += f
        return factor * self.forces[k] * (-1.0) / float(self.counts[k])

    def factor(self, k: int, fullsamples: float, maxfactor: float) -> float:
        factor = 2 * float(self.counts[k]) / fullsamples - 1
        return 0 if factor < 0 else maxfactor if factor > maxfactor else factor

    def gradient(self, k: int) -> float:
        """DRRForceGrid::getGradient of bin k: -sum / count (0 for an empty bin)."""
        c = self.counts[k]
        return 0.0 if c == 0 else (-1.0) * self.forces[k] / c

    def log_count_derivative(self, k: int) -> float:
        """getCountsLogDerivative (DRR.cpp:298) for bin k."""
        c, n, w = self.counts, self.ax.nbins, self.ax.width
        this = c[k]
        if k == 0:
            if self.ax.real_periodic:
                nxt, prv = c[1], c[n - 1]
                return (math.log(nxt) - math.log(prv)) / (2 * w) if nxt != 0 and prv != 0 else 0.0
            nxt, nxt2 = c[1], c[2]
            if nxt != 0 and this != 0 and nxt2 != 0:
                return (math.log(nxt2) * (-1.0) + math.log(nxt) * 4.0 - math.log(this) * 3.0) / (2.0 * w)
            return 0.0
        if k == n - 1:
            if self.ax.real_periodic:
                prv, nxt = c[k - 1], c[0]
                return (math.log(nxt) - math.log(prv)) / (2 * w) if nxt != 0 and prv != 0 else 0.0
            prv, prv2 = c[k - 1], c[k - 2]
            if prv != 0 and this != 0 and prv2 != 0:
                return (math.log(this) * 3.0 - math.log(prv) * 4.0 + math.log(prv2)) / (2.0 * w)
            return 0.0
        prv, nxt = c[k - 1], c[k + 1]
        return (math.log(nxt) - math.log(prv)) / (2 * w) if nxt != 0 and prv != 0 else 0.0

    def czar_gradient(self, k: int, kbt: float) -> float:
        """CZAR::getGradient of bin k: -sum / count - kT d ln count / dx (0 for an empty bin)."""
        if self.counts[k] == 0:
            return 0.0
        return self.forces[k] * (-1.0) / self.counts[k] - kbt * self.log_count_derivative(k)

    def state(self) -> dict:
        return {"counts": list(self.counts), "forces": list(self.forces)}

    def load(self, st: dict) -> None:
        self.counts = [int(c) for c in st["counts"]]
        self.forces = [float(f) for f in st["forces"]]


class DRRGridND:
    """DRRForceGrid for several CVs (docs/design_abf_2d.md): PLUMED's layout, address = sum_i shifts[i] index_i with
    shifts[0] = 1 (the first CV varies fastest, DRR.cpp:104-160); per bin a count and nd accumulated force components
    at forces[address * nd + i]."""

    def __init__(self, axes: list):
        self.axes, self.nd = list(axes), len(axes)
        self.shifts = [1]
        for ax in self.axes[:-1]:
            self.shifts.append(self.shifts[-1] * ax.nbins)
        self.size = self.shifts[-1] * self.axes[-1].nbins
        self.counts = [0] * self.size
        self.forces = [0.0] * (self.size * self.nd)

    def inside(self, pos) -> bool:
        return all(ax.inside(x) for ax, x in zip(self.axes, pos))

    def address(self, pos) -> int:
        return sum(s * ax.index(x) for s, ax, x in zip(self.shifts, self.axes, pos))

    def store(self, pos, f) -> bool:
        if not self.inside(pos):
            return False
        a = self.address(pos)
        self.counts[a] += 1
        for i in range(self.nd):
            self.forces[a * self.nd + i] += f[i]
        return True

    def store_getbias(self, pos, f, fullsamples: float, maxfactors) -> list:
        """ABF::store_getbias (DRR.cpp:429): accumulate, return the bias force on each variable (0 outside the grid).
        As PLUMED, `factor` is clamped by MAXFACTORS[i] one component after the other."""
        if not self.inside(pos):
            return [0.0] * self.nd
        a = self.address(pos)
        self.counts[a] += 1
        count = self.counts[a]
        factor = 2 * float(count) / fullsamples - 1
        out = []
        for i in range(self.nd):
            factor = 0 if factor < 0 else maxfactors[i] if factor > maxfactors[i] else factor
            self.forces[a * self.nd + i] += f[i]
            out.append(factor * self.forces[a * self.nd + i] * (-1.0) / float(count))
        return out

    def factors(self, a: int, fullsamples: float, maxfactors) -> list:
        factor = 2 * float(self.counts[a]) / fullsamples - 1
        out = []
        for i in range(self.nd):
            factor = 0 if factor < 0 else maxfactors[i] if factor > maxfactors[i] else factor
            out.append(factor)
        return out

    def log_count_derivative(self, a: int) -> list:
        """getCountsLogDerivative (DRR.cpp:298): along each axis i, the 1D stencils of DRRGrid with neighbours at
        a -/+ shifts[i]."""
        c, this = self.counts, self.counts[a]
        out = [0.0] * self.nd
        for i, ax in enumerate(self.axes):
            s, n, w = self.shifts[i], ax.nbins, ax.width
            first = a - s * ((a // s) % n)
            last = first + s * (n - 1)
            if a == first:
                if ax.real_periodic:
                    nxt, prv = c[a + s], c[last]
                    if nxt != 0 and prv != 0:
                        out[i] = (math.log(nxt) - math.log(prv)) / (2 * w)
                else:
                    nxt, nxt2 = c[a + s], c[a + 2 * s]
                    if nxt != 0 and this != 0 and nxt2 != 0:
                        out[i] = (math.log(nxt2) * (-1.0) + math.log(nxt) * 4.0 - math.log(this) * 3.0) / (2.0 * w)
            elif a == last:
                if ax.real_periodic:
                    prv, nxt = c[a - s], c[first]
                    if nxt != 0 and prv != 0:
                        out[i] = (math.log(nxt) - math.log(prv)) / (2 * w)
                else:
                    prv, prv2 = c[a - s], c[a - 2 * s]
                    if prv != 0 and this != 0 and prv2 != 0:
                        out[i] = (math.log(this) * 3.0 - math.log(prv) * 4.0 + math.log(prv2)) / (2.0 * w)
            else:
                prv, nxt = c[a - s], c[a + s]
                if nxt != 0 and prv != 0:
                    out[i] = (math.log(nxt) - math.log(prv)) / (2 * w)
        return out

    def gradient(self, a: int) -> list:
        """DRRForceGrid::getGradient: -sum / count per component (0 for an empty bin)."""
        cnt = self.counts[a]
        return [0.0] * self.nd if cnt == 0 else [(-1.0) * self.forces[a * self.nd + i] / cnt for i in range(self.nd)]

    def czar_gradient(self, a: int, kbt: float) -> list:
        """CZAR::getGradient (DRR.cpp:479): -sum / count - kT d ln count / dx_i (0 for an empty bin)."""
        cnt = self.counts[a]
        if cnt == 0:
            return [0.0] * self.nd
        ld = self.log_count_derivative(a)
        return [self.forces[a * self.nd + i] * (-1.0) / cnt - kbt * ld[i] for i in range(self.nd)]

    def state(self) -> dict:
        return {"counts": list(self.counts), "forces": list(self.forces)}

    def load(self, st: dict) -> None:
        if len(st["counts"]) != self.size or len(st["forces"]) != self.size * self.nd:
            raise ValueError(f"eabf grid state has {len(st['counts'])} bins, expected {self.size}")
        self.counts = [int(c) for c in st["counts"]]
        self.forces = [float(f) for f in st["forces"]]


class GradientIntegrator:
    """U on the bin-edge nodes whose differences best match a per-bin gradient field b (docs/design_abf_2d.md §2.1).

    Nodes: n_i + 1 per non-periodic axis, n_i per periodic axis (the table repeats the first). A "face" joins two
    neighbouring nodes along axis k; it spans bin a along k and lies on node index c_j of every other axis j. Its target
    difference is width_k times the mean of b_k over the bins adjacent to c_j on every other axis (one bin at a
    non-periodic grid edge, two inside); its weight is the product over j of 1/2 at a non-periodic edge node, else 1
    (the face's share of the cell area): the consistent discretisation of min int |grad U - b|^2. The normal equations
    are the node Laplacian (Neumann at non-periodic edges, periodic otherwise); the constant is fixed by U(node 0) = 0.
    In 1D every face is one bin and the solution is the exact cumulative integral.
    The matrix depends only on the grid: it is factorised once (scipy splu), each solve is one back-substitution
    (direct: no convergence threshold; the same right-hand side gives the same result bit for bit).
    `mask` (offline use, e.g. a CZAR FES): bins outside it are not used; a face with no adjacent bin in the mask is
    dropped, its weight scales with the fraction of adjacent bins kept; nodes outside the largest connected set of
    faces get NaN."""

    def __init__(self, nbins, widths, periodic, mask=None):
        import itertools
        import numpy as np
        import scipy.sparse as sp
        from scipy.sparse.linalg import splu
        self.nbins, self.widths, self.periodic = [int(n) for n in nbins], [float(w) for w in widths], list(periodic)
        d = self.d = len(self.nbins)
        self.nnodes = [n if p else n + 1 for n, p in zip(self.nbins, self.periodic)]
        nnode = int(np.prod(self.nnodes))
        bin_shift = [int(np.prod(self.nbins[:i])) for i in range(d)]      # PLUMED bin address, first axis fastest
        node_shift = [int(np.prod(self.nnodes[:i])) for i in range(d)]

        def adjacent(j, c):  # bins adjacent to node index c on axis j, and the node's weight factor
            n = self.nbins[j]
            if self.periodic[j]:
                return [(c - 1) % n, c % n], 1.0
            if c == 0:
                return [0], 0.5
            if c == n:
                return [n - 1], 0.5
            return [c - 1, c], 1.0

        rows, cols, vals, w, axis, bins = [], [], [], [], [], []
        npad = 2 ** (d - 1)
        for k in range(d):
            others = [j for j in range(d) if j != k]
            for a in range(self.nbins[k]):
                for cs in itertools.product(*[range(self.nnodes[j]) for j in others]):
                    adj, wt = [[]], 1.0
                    for j, c in zip(others, cs):
                        b, f = adjacent(j, c)
                        adj = [x + [(j, y)] for x in adj for y in b]
                        wt *= f
                    blist = [a * bin_shift[k] + sum(y * bin_shift[j] for j, y in t) for t in adj]
                    if mask is not None:
                        kept = [x for x in blist if mask[x]]
                        if not kept:
                            continue
                        wt *= len(kept) / len(blist)
                        blist = kept
                    node0 = a * node_shift[k] + sum(c * node_shift[j] for j, c in zip(others, cs))
                    a1 = (a + 1) % self.nnodes[k] if self.periodic[k] else a + 1
                    node1 = a1 * node_shift[k] + sum(c * node_shift[j] for j, c in zip(others, cs))
                    f = len(w)
                    rows += [f, f]
                    cols += [node1, node0]
                    vals += [1.0, -1.0]
                    w.append(wt)
                    axis.append(k)
                    bins.append(list(np.resize(blist, npad)) if mask is None else blist)
        nface = len(w)
        D = sp.csr_matrix((vals, (rows, cols)), shape=(nface, nnode))
        self.face_axis, self.face_w = np.array(axis), np.array(w)
        self.face_h = np.array([self.widths[k] for k in axis])
        self.face_bins = bins
        self.Dt_W = (D.T @ sp.diags(self.face_w)).tocsr()
        A = (self.Dt_W @ D).tocsc()
        self.active = np.ones(nnode, bool)
        if mask is not None:  # keep the largest connected component of the face graph
            from scipy.sparse.csgraph import connected_components
            touched = np.zeros(nnode, bool)
            touched[np.unique(cols)] = True
            ncomp, lab = connected_components(A, directed=False)
            sizes = np.bincount(lab[touched], minlength=ncomp)
            self.active = (lab == int(np.argmax(sizes))) & touched
        idx = np.flatnonzero(self.active)
        self.pin, self.free = idx[0], idx[1:]
        self.lu = splu(A[self.free][:, self.free].tocsc())

    def solve(self, b):
        """b: per-bin gradient, shape (n_bins_total, d) in PLUMED bin order. Returns U at the unique nodes, shape
        (n_nodes_total,) in node order (first axis fastest); NaN off the active set."""
        import numpy as np
        b = np.asarray(b, dtype=np.float64).reshape(-1, self.d)
        if self.face_bins and isinstance(self.face_bins[0], list) and len({len(x) for x in self.face_bins}) == 1:
            fb = np.array(self.face_bins)
            t = self.face_h * b[fb, self.face_axis[:, None]].mean(axis=1)
        else:
            t = np.array([h * np.mean([b[x, k] for x in bl]) for h, k, bl in
                          zip(self.face_h, self.face_axis, self.face_bins)])
        rhs = self.Dt_W @ t
        u = np.full(self.active.size, np.nan)
        u[self.pin] = 0.0
        u[self.free] = self.lu.solve(rhs[self.free])
        return u

    def table(self, b) -> list:
        """The OpenMM table values: U at every node, periodic axes closed by repeating the first node, first axis
        fastest (Continuous2DFunction values[i + nx j])."""
        import numpy as np
        u = self.solve(b).reshape(self.nnodes[::-1]).T            # index [i0, i1, ...]
        for k, p in enumerate(self.periodic):
            if p:
                first = np.take(u, [0], axis=k)
                u = np.concatenate([u, first], axis=k)
        return [float(x) for x in u.flatten(order="F")]


def eabf_constants_nd(p: dict, nd: int) -> dict:
    """Per-CV kappa, tau, mass, maxfactor for several CVs (PLUMED DRR defaults per CV, :578-604)."""
    kbt = KB_PLUMED * float(p["temperature"])
    ekbt = (kbt / KB_PLUMED) * KB_PLUMED
    widths = [(float(p["grid_max"][i]) - float(p["grid_min"][i])) / float(p["grid_bin"][i]) for i in range(nd)]
    kappa = [float(p["kappa"][i]) if p.get("kappa") is not None else ekbt / (w * w) for i, w in enumerate(widths)]
    tau = [float(p["tau"][i]) if p.get("tau") is not None else 0.5 for i in range(nd)]
    return {"kbt": kbt, "kappa": kappa, "tau": tau,
            "mass": [k * t * t / (4 * math.pi * math.pi) for k, t in zip(kappa, tau)],
            "fullsamples": float(p.get("fullsamples", 500)),
            "maxfactor": [float(p["maxfactor"][i]) if p.get("maxfactor") is not None else 1.0 for i in range(nd)]}


def eabf_constants(p: dict) -> dict:
    """kT, kappa, tau, mass of the extended variable (PLUMED DRR defaults, DynamicReferenceRestraining.cpp:578-604)."""
    kbt = KB_PLUMED * float(p["temperature"])
    width = (float(p["grid_max"][0]) - float(p["grid_min"][0])) / float(p["grid_bin"][0])
    ekbt = (kbt / KB_PLUMED) * KB_PLUMED          # EXTTEMP default kbt / kB, then ekbt = etemp * kB (as PLUMED)
    kappa = float(p["kappa"]) if p.get("kappa") is not None else ekbt / (width * width)
    tau = float(p.get("tau", 0.5))
    return {"kbt": kbt, "kappa": kappa, "tau": tau, "mass": kappa * tau * tau / (4 * math.pi * math.pi),
            "fullsamples": float(p.get("fullsamples", 500)), "maxfactor": float(p.get("maxfactor", 1.0))}


class EABFMethod:
    """Sidecar method "eabf": one bias of kind "eabf" on one CV (A3), one walker (A1).

    Every CV sample (every segment boundary, including the initial one, as PLUMED stores at every step) feeds both
    grids; at an update boundary the target is the bias table over lambda (bin edges), committed at b + 1 (A2 = D1).
    """

    def __new__(cls, config, options: dict = None):
        """Two CVs: an EABF2DMethod (docs/design_abf_2d.md); one CV: this class, unchanged."""
        bs = [b for b in config.biases if b.kind == "eabf"]
        if cls is EABFMethod and len(bs) == 1 and len(bs[0].cvs) == 2:
            return EABF2DMethod(config, options)
        return super().__new__(cls)

    def __init__(self, config, options: dict):
        bs = [b for b in config.biases if b.kind == "eabf"]
        if len(bs) != 1:
            raise ValueError(f"method eabf needs exactly one bias of kind 'eabf', got {[b.name for b in bs]}")
        if int((options or {}).get("walkers", 1)) > 1:
            raise ValueError("method eabf: one walker only (decision A1, 2026-10-20)")
        self.bias = b = bs[0]
        p = b.parameters
        if len(b.cvs) != 1:
            raise ValueError("method eabf: one CV only (decision A3)")
        period = {c.name: c.period for c in config.cvs}
        names = [c.name for c in config.cvs]
        self.idx = names.index(b.cvs[0])
        self.axis = Axis(p["grid_min"][0], p["grid_max"][0], p["grid_bin"][0], period[b.cvs[0]])
        c = eabf_constants(p)
        self.kbt, self.kappa, self.fullsamples, self.maxfactor = c["kbt"], c["kappa"], c["fullsamples"], c["maxfactor"]
        self._reset()

    def _reset(self) -> None:
        self.abf = DRRGrid(self.axis)
        self.czar = DRRGrid(self.axis)   # ZGRID_* default to GRID_*
        self.n_samples = 0
        self.last_bias_force = 0.0

    def on_sample(self, sample: dict) -> None:
        xi = float(sample["cv"][self.idx])
        lam = float(sample["aux"]["lambda"][0])
        spring = self.axis.difference(lam, xi)        # springlength = difference(fict, real) = real - fict (wrapped)
        f = -self.kappa * spring                      # PLUMED's f; the stored force is ffict_measured = -f
        fm = -f
        lam_b = self.axis.bring_back(lam)             # fict brought back into the domain before it is binned
        self.last_bias_force = self.abf.store_getbias(lam_b, fm, self.fullsamples, self.maxfactor)
        self.czar.store(xi, fm)
        self.n_samples += 1

    def bias_slopes(self) -> list:
        """b_j = dU/dlambda in bin j = -(ABF bias force) = factor_j * sum_j / count_j (0 for an empty bin)."""
        out = []
        for k in range(self.axis.nbins):
            cnt = self.abf.counts[k]
            out.append(0.0 if cnt == 0 else self.abf.factor(k, self.fullsamples, self.maxfactor) * self.abf.forces[k]
                       / float(cnt))
        return out

    def table_values(self) -> list:
        """U at the nbins + 1 bin edges: U(e_0) = 0, U(e_{j+1}) = U(e_j) + b_j width (periodic: mean of b removed)."""
        b = self.bias_slopes()
        if self.axis.periodic:
            mean = sum(b) / len(b)
            b = [x - mean for x in b]
        u, out = 0.0, [0.0]
        for x in b:
            u += x * self.axis.width
            out.append(u)
        if self.axis.periodic:
            out[-1] = out[0]                          # closes up to rounding; the table repeats the first node
        return out

    def czar_gradient(self) -> list:
        return [self.czar.czar_gradient(k, self.kbt) for k in range(self.axis.nbins)]

    def abf_gradient(self) -> list:
        """The naive (ABF) estimate over lambda: -sum / count per bin."""
        return [self.abf.gradient(k) for k in range(self.axis.nbins)]

    def czar_pmf(self) -> list:
        """write1DPMF of the CZAR gradient: the PMF at the bin edges, cumulative grad * width from 0."""
        pmf, out = 0.0, [0.0]
        for g in self.czar_gradient():
            pmf += g * self.axis.width
            out.append(pmf)
        return out

    def prepare(self, step: int) -> dict:
        return {self.bias.name: self.table_values()}

    def summary(self, target: dict) -> dict:
        return {"samples": self.n_samples, "abf_bins_sampled": sum(1 for c in self.abf.counts if c),
                "abf_bins_full": sum(1 for k in range(self.axis.nbins)
                                     if self.abf.factor(k, self.fullsamples, self.maxfactor) >= self.maxfactor),
                "table_points": len(target[self.bias.name])}

    def on_commit(self, msg: dict) -> None:
        pass

    def state(self) -> dict:
        return {"abf": self.abf.state(), "czar": self.czar.state(), "n_samples": self.n_samples}

    def load(self, state: dict) -> None:
        self._reset()
        self.abf.load(state["abf"])
        self.czar.load(state["czar"])
        self.n_samples = int(state["n_samples"])


class EABF2DMethod:
    """Sidecar method "eabf" for a bias on two CVs (docs/design_abf_2d.md, user decisions B1-B6 2026-11-03); created
    by EABFMethod(config, options) when the bias has two CVs. Same per-sample logic as EABFMethod, per CV:
    spring_i = difference(lambda_i, xi_i), stored force kappa_i spring_i; lambda brought back per axis; the ABF grid over
    (lambda_1, lambda_2) and the CZAR grid over (xi_1, xi_2) are DRRGridND (PLUMED layout). The bias table is the
    least-squares potential of the ABF bias field b_i = factor_i <f_i> (GradientIntegrator, design §2.1-§2.2): only
    its conservative part acts on lambda (decision B2, a stated difference from PLUMED DRR, which applies the
    per-bin force directly). Tables at bin-edge nodes; periodic CVs need [-pi, pi] on both axes (B3)."""

    def __init__(self, config, options: dict):
        bs = [b for b in config.biases if b.kind == "eabf"]
        if len(bs) != 1:
            raise ValueError(f"method eabf needs exactly one bias of kind 'eabf', got {[b.name for b in bs]}")
        if int((options or {}).get("walkers", 1)) > 1:
            raise ValueError("method eabf: one walker only (decision A1, 2026-10-20)")
        self.bias = b = bs[0]
        p = b.parameters
        if len(b.cvs) != 2:
            raise ValueError("EABF2DMethod: two CVs")
        period = {c.name: c.period for c in config.cvs}
        names = [c.name for c in config.cvs]
        self.idx = [names.index(cv) for cv in b.cvs]
        self.axes = [Axis(p["grid_min"][i], p["grid_max"][i], p["grid_bin"][i], period[cv]) for i, cv in enumerate(b.cvs)]
        per = [ax.periodic for ax in self.axes]
        if any(per) and not all(per):
            raise ValueError(f"eabf {b.name}: CVs {list(b.cvs)} mix periodic and non-periodic (decision B3: refused)")
        c = eabf_constants_nd(p, 2)
        self.kbt, self.kappa, self.fullsamples, self.maxfactor = c["kbt"], c["kappa"], c["fullsamples"], c["maxfactor"]
        self.integrator = GradientIntegrator([ax.nbins for ax in self.axes], [ax.width for ax in self.axes], per)
        self._reset()

    def _reset(self) -> None:
        self.abf = DRRGridND(self.axes)
        self.czar = DRRGridND(self.axes)
        self.n_samples = 0
        self.last_bias_force = [0.0, 0.0]

    def on_sample(self, sample: dict) -> None:
        xi = [float(sample["cv"][i]) for i in self.idx]
        lam = [float(x) for x in sample["aux"]["lambda"]]
        fm, lam_b = [], []
        for i, ax in enumerate(self.axes):
            spring = ax.difference(lam[i], xi[i])
            f = -self.kappa[i] * spring
            fm.append(-f)
            lam_b.append(ax.bring_back(lam[i]))
        self.last_bias_force = self.abf.store_getbias(lam_b, fm, self.fullsamples, self.maxfactor)
        self.czar.store(xi, fm)
        self.n_samples += 1

    def bias_slopes(self) -> list:
        """Per bin (PLUMED order) [b_1, b_2], b_i = factor_i sum_i / count (0 for an empty bin)."""
        out = []
        for a in range(self.abf.size):
            cnt = self.abf.counts[a]
            if cnt == 0:
                out.append([0.0, 0.0])
                continue
            fac = self.abf.factors(a, self.fullsamples, self.maxfactor)
            out.append([fac[i] * self.abf.forces[a * 2 + i] / float(cnt) for i in range(2)])
        return out

    def table_values(self) -> list:
        return self.integrator.table(self.bias_slopes())

    def czar_gradient(self) -> list:
        return [self.czar.czar_gradient(a, self.kbt) for a in range(self.czar.size)]

    def abf_gradient(self) -> list:
        return [self.abf.gradient(a) for a in range(self.abf.size)]

    def prepare(self, step: int) -> dict:
        return {self.bias.name: self.table_values()}

    def summary(self, target: dict) -> dict:
        return {"samples": self.n_samples, "abf_bins_sampled": sum(1 for c in self.abf.counts if c),
                "abf_bins_full": sum(1 for a in range(self.abf.size)
                                     if min(self.abf.factors(a, self.fullsamples, self.maxfactor)) >= min(self.maxfactor)),
                "table_points": len(target[self.bias.name])}

    def on_commit(self, msg: dict) -> None:
        pass

    def state(self) -> dict:
        return {"abf": self.abf.state(), "czar": self.czar.state(), "n_samples": self.n_samples}

    def load(self, state: dict) -> None:
        self._reset()
        self.abf.load(state["abf"])
        self.czar.load(state["czar"])
        self.n_samples = int(state["n_samples"])


def czar_fes_2d(methods, min_count: int):
    """Offline CZAR FES (decision B5): the CZAR gradient integrated with GradientIntegrator.

    `methods`: one EABF2DMethod, or a list of them (replicas on the same grid). With a list, every replica is
    integrated over ONE common mask: the bins with at least `min_count` CZAR samples in every replica (largest
    connected set). `min_count` has no default: bins with very few samples carry an unreliable -kT d ln(count) term,
    and on B-V6 v2 (experiments/2026-11-04_eabf_2d_fes_v2/RESULTS.md, 38 replicas) per-replica masks with min_count 1
    gave rms z 2.6 against the exact FES, a common mask with min_count 5 gave 1.13 (5 was picked after trying 1 and 5,
    not derived; choose it for your own data).
    Returns (node values, NaN outside the mask; node coordinates per axis). Node values: shape (n1 + 1, n2 + 1)
    indexed [i1, i2] for one method, (n_replicas, n1 + 1, n2 + 1) for a list. A periodic axis repeats its first node."""
    import numpy as np
    single = not isinstance(methods, (list, tuple))
    ms = [methods] if single else list(methods)
    axes = ms[0].axes
    for m in ms[1:]:
        if [(a.min, a.max, a.nbins, a.periodic) for a in m.axes] != [(a.min, a.max, a.nbins, a.periodic) for a in axes]:
            raise ValueError("czar_fes_2d: all replicas must have the same grid")
    mask = np.all([np.array(m.czar.counts) >= int(min_count) for m in ms], axis=0)
    integ = GradientIntegrator([ax.nbins for ax in axes], [ax.width for ax in axes], [ax.periodic for ax in axes],
                               mask=mask)
    shape = [ax.nbins + 1 for ax in axes]
    vals = np.stack([np.array(integ.table(m.czar_gradient())).reshape(shape[::-1]).T for m in ms])
    grids = [np.linspace(ax.min, ax.max, ax.nbins + 1) for ax in axes]
    return (vals[0] if single else vals), grids


__all__ = ["EABFMethod", "EABF2DMethod", "DRRGrid", "DRRGridND", "GradientIntegrator", "Axis", "eabf_constants",
           "eabf_constants_nd", "czar_fes_2d"]
