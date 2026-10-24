"""Subsampled eABF + CZAR on the Sidecar (design v0.3 §7.3 ②-a; proposal docs/design_abf.md, user decisions A1-A6,
2026-10-20). numpy / math only (the Sidecar does not import torch).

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
potential table over lambda: one dimension only (A3), nodes at the bin edges, U(e_{j+1}) = U(e_j) + b_j width with
b_j = factor_j sum_j / count_j (the exact integral of PLUMED's piecewise-constant bias force); for a periodic CV the
mean of b_j is removed so the table closes over the period (PLUMED applies the force directly and needs no closure).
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


__all__ = ["EABFMethod", "DRRGrid", "Axis", "eabf_constants"]
