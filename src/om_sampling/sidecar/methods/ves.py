"""VES_LINEAR_EXPANSION on the Sidecar, PLUMED 2.10 semantics (src/ves; design docs/design_ves.md, decisions V1-V6
drafted by Claude with the user's authorisation 2026-11-18, §7 review). numpy + math only (no torch).

One bias of kind "ves" on 1-3 CVs: V(s; a) = sum_i a_i prod_k f_{i_k}(s_k), with per-CV basis functions
  * BF_LEGENDRE (non-periodic CV): intrinsic interval [-1, 1], P_0 = 1, P_1 = t, recursion (BF_Legendre.cpp:131-164),
  * BF_FOURIER (periodic CV, interval [-pi, pi]): [1, cos t, sin t, cos 2t, sin 2t, ...] (BF_Fourier.cpp:116-137),
t = (s - mean) * (intrinsic range / range) (periodic s first through PLUMED's applyPeriodicity), clamped to the intrinsic interval outside [min, max] (then "outside":
BasisFunctions.h:316-328). The table committed to the MD is V at the table nodes of the basis interval (path B,
PathBMetaD host, table name ves_<bias>); a CV outside the interval keeps the boundary value with zero force (the clamp)
and does NOT stop the run (PLUMED VES keeps running; design §7.2).

Optimisation (OPT_AVERAGED_SGD; Optimizer.cpp:998-1066, VesBias.cpp:409-458, Opt_BachAveragedSGD.cpp:275-297):
  * every sample with all CVs inside the interval enters running means of f_i and f_i^2 (VesBias::addToSampledAverages,
    the online formula xm += (x - xm)/(n+1)); samples outside are dropped (VesLinearExpansion.cpp:451-453);
  * at every update sample except the initial one: gradient = <f>_p - <f>_pi, diagonal Hessian = beta (<f^2> - <f>^2);
    if no sample was accumulated the coefficients are not updated (gradient inactive) but the iteration counter still
    advances; aux -= mu (g + H (aux - a)); a += (aux - a) / (n + 1); the means are reset;
  * the MD sees a (the averaged coefficients).
Target distributions: TD_UNIFORM (<f>_p = products of the analytic uniform integrals: 1 for f_0, 0 otherwise) and
TD_WELLTEMPERED (dynamic; every targetdist_stride iterations: F = -V(a) + kT * logp_prev on the target grid, shifted to
min 0; logp = (beta/gamma) F; p = exp(-logp) normalised with trapezoid weights (periodic: all dx; non-periodic: half
weights at the ends); logp shifted to min 0; <f>_p = sum_l w_l p_l f(s_l), with <f_0>_p forced to the constant 1).
Initially p is uniform (F grid 0). The target grid = the table grid (PLUMED GRID_BINS): non-periodic nbin + 1 points,
periodic nbin points.

The samples are the segment-boundary readouts (one per boundary; design §7.3/§7.4): each iteration averages
update_stride samples (the first one update_stride + 1, the initial sample included, as PLUMED accumulates step 0).
"""
from __future__ import annotations

import itertools
import math

from ._logs import HillsLog
from .metad import KB_PLUMED, PlumedGrid

PI = math.pi


class Basis:
    """One CV's basis functions (BF_LEGENDRE or BF_FOURIER) on [min, max], PLUMED's arithmetic."""

    def __init__(self, kind: str, order: int, lo: float, hi: float):
        self.kind, self.order, self.lo, self.hi = kind, int(order), float(lo), float(hi)
        if kind == "legendre":
            self.imin, self.imax, self.n, self.periodic = -1.0, 1.0, self.order + 1, False
        elif kind == "fourier":
            self.imin, self.imax, self.n, self.periodic = -PI, PI, 2 * self.order + 1, True
        else:
            raise ValueError(f"basis {kind!r}: legendre or fourier")
        irange = self.imax - self.imin          # BasisFunctions::setupInterval (BasisFunctions.cpp:165-169)
        # periodic CVs go through Value::applyPeriodicity first (the +100-offset Tools::pbc; moves a value by up to
        # 2 pi ulp(100) = 9e-14), as every PLUMED argument does; the same port as MetaD's hill centres
        self._wrap = PlumedGrid([self.lo], [self.hi], [1], [True]) if self.periodic else None
        self.mean = 0.5 * (self.hi + self.lo)
        self.derivf = irange / (self.hi - self.lo)
        self.uniform = [1.0] + [0.0] * (self.n - 1)   # setupUniformIntegrals (unscaled Legendre, Fourier)

    def values(self, x: float):
        """(values, derivatives d/dx, inside) as BF_*::getAllValues."""
        inside = True
        if self._wrap is not None:
            x = self._wrap.bring_back(0, x)
        t = (x - self.mean) * self.derivf
        if t < self.imin:
            inside, t = False, self.imin
        elif t > self.imax:
            inside, t = False, self.imax
        v = [0.0] * self.n
        d = [0.0] * self.n
        if self.kind == "legendre":
            dt = [0.0] * self.n
            v[0], dt[0], d[0] = 1.0, 0.0, 0.0
            if self.n > 1:
                v[1], dt[1], d[1] = t, 1.0, self.derivf
            for i in range(1, self.order):
                io = float(i)
                v[i + 1] = ((2.0 * io + 1.0) / (io + 1.0)) * t * v[i] - (io / (io + 1.0)) * v[i - 1]
                dt[i + 1] = ((2.0 * io + 1.0) / (io + 1.0)) * (v[i] + t * dt[i]) - (io / (io + 1.0)) * dt[i - 1]
                d[i + 1] = self.derivf * dt[i + 1]
        else:
            v[0], d[0] = 1.0, 0.0
            for i in range(1, self.order + 1):
                io = float(i)
                c, s = math.cos(io * t), math.sin(io * t)
                v[2 * i - 1], d[2 * i - 1] = c, -io * s * self.derivf
                v[2 * i], d[2 * i] = s, io * c * self.derivf
        if not inside:
            d = [0.0] * self.n
        return v, d, inside


def coeff_indices(bases) -> list:
    """Multi-indices of the coefficients in PLUMED's CoeffsVector order (first argument fastest)."""
    ranges = [range(b.n) for b in bases]
    return [tuple(reversed(t)) for t in itertools.product(*reversed(ranges))]


def target_grid(bases, nbins):
    """PLUMED Grid points of the target distribution (first argument fastest) and their trapezoid weights."""
    axes, weights = [], []
    for b, nb in zip(bases, nbins):
        dx = (b.hi - b.lo) / nb
        npts = nb if b.periodic else nb + 1
        axes.append([b.lo + i * dx for i in range(npts)])
        w = [dx] * npts
        if not b.periodic:
            w[0] = w[-1] = 0.5 * dx
        weights.append(w)
    pts, wts = [], []
    for idx in itertools.product(*[range(len(a)) for a in reversed(axes)]):
        idx = tuple(reversed(idx))
        pts.append([axes[k][idx[k]] for k in range(len(axes))])
        w = 1.0
        for k in range(len(axes)):
            w *= weights[k][idx[k]]
        wts.append(w)
    return pts, wts


class VESMethod(HillsLog):
    """Sidecar method "ves" (sidecar.methods). One bias of kind "ves", one walker."""

    def __init__(self, config, options: dict):
        vb = [b for b in config.biases if b.kind == "ves"]
        if len(vb) != 1:
            raise ValueError(f"method ves needs exactly one bias of kind 'ves', got {[b.name for b in vb]}")
        if int((options or {}).get("walkers", 1)) > 1:
            raise ValueError("method ves: one walker only in this version (docs/design_ves.md §6)")
        self.bias = b = vb[0]
        p = b.parameters
        names = [c.name for c in config.cvs]
        self.idx = [names.index(cv) for cv in b.cvs]
        self.bases = [Basis(p["basis"][k], p["order"][k], p["grid_min"][k], p["grid_max"][k]) for k in range(len(b.cvs))]
        self.nbins = [int(x) for x in p["grid_bin"]]
        self.indices = coeff_indices(self.bases)
        self.nc = len(self.indices)
        self.kbt = KB_PLUMED * float(p["temperature"])
        self.beta = 1.0 / self.kbt
        self.mu = float(p["stepsize"])
        self.target = p["target"]
        self.gamma = float(p["biasfactor"]) if self.target == "welltempered" else None
        self.td_stride = int(p.get("targetdist_stride") or 0)
        self.pts, self.wts = target_grid(self.bases, self.nbins)
        self._grid_f = None   # basis products on the target grid (cached, deterministic)
        self._reset()

    # ---- basis products
    def _f(self, s):
        """(f_i(s) for every coefficient, all inside) - VesLinearExpansion's coeffsderivs_values."""
        per = [b.values(x) for b, x in zip(self.bases, s)]
        inside = all(q[2] for q in per)
        out = []
        for ind in self.indices:
            v = 1.0
            for k, i in enumerate(ind):
                v *= per[k][0][i]
            out.append(v)
        return out, inside

    def bias_value(self, s) -> float:
        """V(s) with PLUMED's summation order (LinearBasisSetExpansion::getBiasAndForces)."""
        f, _ = self._f(s)
        v = 0.0
        for c, x in zip(self.coeffs, f):
            v += c * x
        return v

    def bias_and_derivatives(self, s):
        """(V, dV/ds_k, all inside) with getBiasAndForces' loops; derivatives as -forces (0 outside: PLUMED applies no
        force when a CV is outside, VesLinearExpansion.cpp:433-438)."""
        per = [b.values(x) for b, x in zip(self.bases, s)]
        inside = all(q[2] for q in per)
        n = len(self.bases)
        bias, forces = 0.0, [0.0] * n
        for c, ind in zip(self.coeffs, self.indices):
            cur = 1.0
            for k in range(n):
                cur *= per[k][0][ind[k]]
            bias += c * cur
            for k in range(n):
                der = 1.0
                for l in range(n):
                    der *= per[l][1][ind[l]] if l == k else per[l][0][ind[l]]
                forces[k] -= c * der
        return bias, ([-f for f in forces] if inside else [0.0] * n), inside

    def _grid_fvals(self):
        if self._grid_f is None:
            self._grid_f = [self._f(pt)[0] for pt in self.pts]
        return self._grid_f

    # ---- target distribution
    def _td_from_grid(self):
        """calculateTargetDistAveragesFromGrid: sum_l w_l p_l f(s_l), <f_0> = the basis constant 1."""
        av = [0.0] * self.nc
        for fl, w, p in zip(self._grid_fvals(), self.wts, self.p):
            weight = w * p
            for i in range(self.nc):
                av[i] += weight * fl[i]
        av[0] = 1.0
        return av

    def _update_wt_target(self):
        """LinearBasisSetExpansion::updateFesGrid + TD_WellTempered::updateGrid."""
        fes = []
        for fl, lp in zip(self._grid_fvals(), self.logp):
            v = 0.0
            for c, x in zip(self.coeffs, fl):
                v += c * x
            fes.append(-1.0 * v + self.kbt * lp)
        fmin = min(fes)
        fes = [x - fmin for x in fes]
        bprime = self.beta / self.gamma
        logp, p, norm = [], [], 0.0
        for x, w in zip(fes, self.wts):
            val = bprime * x
            logp.append(val)
            e = math.exp(-val)
            norm += w * e
            p.append(e)
        self.p = [x * (1.0 / norm) for x in p]
        lmin = min(logp)
        self.logp = [x - lmin for x in logp]
        self.td_aver = self._td_from_grid()

    def _reset(self):
        self.coeffs = [0.0] * self.nc
        self.aux = [0.0] * self.nc
        self.iteration = 0
        self.aver = [0.0] * self.nc
        self.cross = [0.0] * self.nc
        self.count = 0
        if self.target == "uniform":
            self.p = self.logp = None
            av = []
            for ind in self.indices:
                v = 1.0
                for k, i in enumerate(ind):
                    v *= self.bases[k].uniform[i]
                av.append(v)
            self.td_aver = av
        else:   # setupTargetDistribution: the FES grid starts at 0 -> uniform p, then the averages from the grid
            self.logp = [0.0] * len(self.pts)
            norm = 0.0
            for w in self.wts:
                norm += w * 1.0
            self.p = [1.0 * (1.0 / norm) for _ in self.pts]
            self.td_aver = self._td_from_grid()
        self.last = None   # diagnostics of the last iteration (gradient, hessian, samples)
        self.new_hills = []

    # ---- method interface
    def on_sample(self, sample: dict) -> None:
        s = [float(sample["cv"][i]) for i in self.idx]
        f, inside = self._f(s)
        if inside:                               # VesBias::addToSampledAverages
            n1 = float(self.count) + 1.0
            for i in range(self.nc):
                self.aver[i] += (f[i] - self.aver[i]) / n1
                self.cross[i] += (f[i] * f[i] - self.cross[i]) / n1
            self.count += 1
        if not (sample["update"] and not sample["initial"]):
            return
        grad = [self.td_aver[i] - self.aver[i] for i in range(self.nc)]
        hess = [(self.cross[i] - self.aver[i] * self.aver[i]) * self.beta for i in range(self.nc)]
        active = self.count > 0
        if active:                               # Opt_BachAveragedSGD::coeffsUpdate (diagonal Hessian)
            decay = 1.0 / (float(self.iteration) + 1.0)
            for i in range(self.nc):
                self.aux[i] += -self.mu * 1.0 * (grad[i] + hess[i] * (self.aux[i] - self.coeffs[i]))
            for i in range(self.nc):
                self.coeffs[i] += decay * (self.aux[i] - self.coeffs[i])
        if not active:                           # VesBias.cpp:446-451: an inactive gradient / Hessian is cleared
            grad, hess = [0.0] * self.nc, [0.0] * self.nc
        self.last = {"step": int(sample["step"]), "iteration": self.iteration + 1, "samples": self.count,
                     "active": active, "gradient": grad, "hessian": hess}
        self.new_hills.append({"step": int(sample["step"]), "time_ps": float(sample["sim_time_ps"]),
                               "iteration": self.iteration + 1, "samples": self.count, "updated": active,
                               "coeffs": list(self.coeffs)})
        self.aver = [0.0] * self.nc
        self.cross = [0.0] * self.nc
        self.count = 0
        self.iteration += 1
        if self.target == "welltempered" and self.td_stride > 0 and self.iteration % self.td_stride == 0:
            self._update_wt_target()

    def table(self, grid_shape) -> list:
        """V at the path B table nodes (first CV fastest; a periodic axis has nbin + 1 nodes with the last = the first)."""
        axes = []
        for b, n in zip(self.bases, grid_shape):
            dx = (b.hi - b.lo) / (n - 1)
            axes.append([b.lo + i * dx for i in range(n)])
        out = []
        for idx in itertools.product(*[range(len(a)) for a in reversed(axes)]):
            idx = tuple(reversed(idx))
            pt = [axes[k][idx[k]] for k in range(len(axes))]
            for k, b in enumerate(self.bases):
                if b.periodic and idx[k] == len(axes[k]) - 1:
                    pt[k] = axes[k][0]          # wrap: the periodic table's last node is the first one
            out.append(self.bias_value(pt))
        return out

    def prepare(self, step: int) -> dict:
        shape = [nb + 1 for nb in self.nbins]   # PlumedGrid.table_shape: nbin + 1 nodes per axis
        return {self.bias.name: self.table(shape)}

    def summary(self, target: dict) -> dict:
        return {"iterations": self.iteration, "coefficients": self.nc, "table_points": len(target[self.bias.name])}

    def on_commit(self, msg: dict) -> None:
        pass

    def state(self) -> dict:
        st = {"coeffs": self.coeffs, "aux": self.aux, "iteration": self.iteration, "aver": self.aver,
              "cross": self.cross, "count": self.count}
        if self.target == "welltempered":
            st.update({"p": self.p, "logp": self.logp, "td_aver": self.td_aver})
        return st

    def load(self, state: dict) -> None:
        self._reset()
        self.coeffs, self.aux = list(state["coeffs"]), list(state["aux"])
        self.iteration, self.count = int(state["iteration"]), int(state["count"])
        self.aver, self.cross = list(state["aver"]), list(state["cross"])
        if self.target == "welltempered":
            self.p, self.logp, self.td_aver = list(state["p"]), list(state["logp"]), list(state["td_aver"])
