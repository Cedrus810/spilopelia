"""MetaD / well-tempered MetaD on a grid, PLUMED METAD semantics with GRID_* (v0.3 §7.2, §10 Phase 3; contract in
docs/physics_contract.md §5). numpy only (the Sidecar does not import torch).

Canonical state = the hills list (center, sigma, height, step) in deposition order. The grid is derived from it: on
load the hills are re-added in the same order, which reproduces the grid bit for bit.

What is ported from PLUMED 2.10 (src/bias/MetaD.cpp, src/tools/Grid.cpp, src/tools/Tools.{h,cpp}, src/core/Value.h):
  * kernel (MetaD::evaluateGaussianAndDerivatives, diagonal sigma): dp_i = difference(center_i, x_i) / sigma_i,
    dp2 = 0.5 * sum dp_i^2; if dp2 < 6.25: v = h * (A * exp(-dp2) + B), dv/dx_i = -h exp(-dp2) dp_i / sigma_i * A,
    with the "stretch" A = 1/(1 - e^-6.25), B = -e^-6.25/(1 - e^-6.25) so the kernel reaches 0 at the cutoff;
  * support (MetaD::getGaussianSupport, Grid getNeighbors): ceil(sqrt(2 * 6.25) * sigma_i / dx_i) points either
    side of floor((center - min) / dx), wrapped (periodic) or clipped; grid points hold value and derivatives;
  * periodic difference (Value::difference, Tools::pbc with the +100 offset rounding);
  * grid geometry (GridBase::Init): dx = (max - min) / nbin; periodic: nbin points min + i dx; non-periodic: nbin + 1;
  * bias at a CV value (GridBase::getValueAndDerivatives with spline): PLUMED's product-form cubic Hermite
    interpolation over the 2^d corners of the cell, using the stored derivatives;
  * height (MetaD::getHeight): h0, or h0 * exp(-V(s) / (kB T (gamma - 1))) for well-tempered, V from the grid;
  * kB = 0.0083144621 kJ/mol/K (PLUMED tools/Tools.h);
  * INTERVAL (one non-periodic CV; MetaD::evaluateGaussianAndDerivatives with doInt_, MetaD::getGaussianSupport): a
    grid point x outside [lo, hi] gets the kernel evaluated at the nearest limit and derivative 0; a hill whose support
    (center +- sqrt(12.5) sigma) crosses a limit updates every grid point.
A CV value outside the grid is an error, as in PLUMED (Grid::getValue): CVOutsideGridError.
Bit-for-bit identity with PLUMED is not claimed (numpy's vectorised exp may differ from libm by an ulp); the replay
test (tests/metad) compares hills against `plumed driver` with a rounding-derived tolerance.

Config: one bias with kind "metad" (spec.bias). The OpenMM table committed to the MD (path B, v0.3 §4.2) holds the grid
values at the same nodes; for a periodic CV the table has nbin + 1 points (the last repeats the first).
"""
from __future__ import annotations

import math

import numpy as np
from molink.runtime.interfaces import MethodError

from ._logs import HillsLog

KB_PLUMED = 0.0083144621                 # kJ/mol/K, PLUMED tools/Tools.h kBoltzmann
DP2CUTOFF = 6.25                         # PLUMED tools/Tools.h dp2cutoff
STRETCH_A = 1.00193418799744762399       # PLUMED dp2cutoffA = 1 / (1 - exp(-dp2cutoff))
STRETCH_B = -.00193418799744762399       # PLUMED dp2cutoffB = -exp(-dp2cutoff) / (1 - exp(-dp2cutoff))
SUPPORT = math.sqrt(2.0 * DP2CUTOFF)


class CVOutsideGridError(MethodError, ValueError):
    """A CV value outside the MetaD grid (PLUMED stops with "Looking for a value outside the grid").
    MethodError with code CV_OUTSIDE_GRID (R5 / R2): the molink worker answers ERROR CV_OUTSIDE_GRID, so the MD stops
    instead of relaunching the Sidecar (docs/protocol.md §3), as the openmm-ES worker did."""

    code = "CV_OUTSIDE_GRID"


def _pbc(x):
    """Tools::pbc (round_style == toward_zero branch, the one compiled on x86-64 / gcc)."""
    y = np.asarray(x, dtype=np.float64) + 100.0
    pos = y >= 0
    return np.where(pos, y - np.trunc(y + 0.5), y - np.trunc(y - 0.5))


class PlumedGrid:
    """Value + derivative grid with PLUMED's layout (column-major: index = i0 + n0 * (i1 + n1 * i2))."""

    def __init__(self, gmin, gmax, nbin, periodic):
        self.d = len(nbin)
        self.min = np.array(gmin, dtype=np.float64)
        self.max_domain = np.array(gmax, dtype=np.float64)
        self.periodic = [bool(p) for p in periodic]
        self.dx = (self.max_domain - self.min) / np.array(nbin, dtype=np.float64)
        self.nbin = [int(n) if p else int(n) + 1 for n, p in zip(nbin, self.periodic)]
        self.mmm = self.max_domain - self.min               # Value::max_minus_min (periodic domain = grid range)
        self.inv_mmm = 1.0 / self.mmm
        size = int(np.prod(self.nbin))
        self.value = np.zeros(size)
        self.der = np.zeros((size, self.d))
        self.axes = [self.min[i] + np.arange(self.nbin[i]) * self.dx[i] for i in range(self.d)]

    def difference(self, i: int, a, b):
        """Value::difference(a, b) = b - a, wrapped for periodic dimensions."""
        if not self.periodic[i]:
            return np.asarray(b, dtype=np.float64) - a
        s = (np.asarray(b, dtype=np.float64) - a) * self.inv_mmm[i]
        return _pbc(s) * self.mmm[i]

    def bring_back(self, i: int, x: float) -> float:
        """Value::applyPeriodicity, which PLUMED applies whenever a periodic value is set (TORSION, READ, ...):
        min + difference(min, x), plus one period if that is below min. Puts the value in [min, max) the way PLUMED
        stores it (a CV exactly at +pi becomes -pi; otherwise floor((x - min) / dx) = nbin would leave the grid)."""
        if not self.periodic[i]:
            return float(x)
        v = float(self.min[i] + self.difference(i, self.min[i], x))
        if v < self.min[i]:
            v += float(self.mmm[i])
        return v

    def flat_index(self, idx) -> int:
        k = idx[self.d - 1]
        for i in range(self.d - 1, 0, -1):
            k = k * self.nbin[i - 1] + idx[i - 1]
        return int(k)

    def cell(self, x) -> list:
        """GridBase::getIndices(x): floor((x - min) / dx); outside the grid is an error, as in PLUMED."""
        idx = [int(math.floor((x[i] - self.min[i]) / self.dx[i])) for i in range(self.d)]
        for i, k in enumerate(idx):
            if not 0 <= k < self.nbin[i]:
                raise CVOutsideGridError(f"CV {i} = {x[i]!r} is outside the MetaD grid [{self.min[i]}, "
                                         f"{self.max_domain[i]}]")
        return idx

    def add_hill(self, center, sigma, height, interval=None, stretch=None) -> None:
        """MetaD::addGaussian on a grid: value and derivatives of the kernel at every grid point of its support.
        interval (lo, hi): PLUMED INTERVAL on a one-dimensional non-periodic grid (module docstring).
        stretch (A, B): the kernel is A*h*exp(-dp2) + B*h inside the cutoff; default MetaD's (STRETCH_A, STRETCH_B).
        PBMetaD passes (1.0, 0.0): PLUMED 2.10 PBMetaD.cpp keeps stretchA = 1, stretchB = 0 (:306-307, never set)."""
        sa, sb = (STRETCH_A, STRETCH_B) if stretch is None else stretch
        c = self.cell(center)
        inv = [1.0 / s for s in sigma]
        per_axis = []
        outside = None
        for i in range(self.d):
            nn = int(math.ceil(SUPPORT * sigma[i] / self.dx[i]))
            if interval is not None and (center[0] + SUPPORT * sigma[0] > interval[1]
                                         or center[0] - SUPPORT * sigma[0] < interval[0]):
                k = np.arange(self.nbin[i])        # getGaussianSupport returns getNbin(): every grid point
            else:
                k = np.arange(c[i] - nn, c[i] + nn + 1)
            if self.periodic[i]:
                k = np.where(k < 0, self.nbin[i] - (-k) % self.nbin[i], k)
                k = np.where(k >= self.nbin[i], k % self.nbin[i], k)
            else:
                k = k[(k >= 0) & (k < self.nbin[i])]
            xx = self.min[i] + k.astype(np.float64) * self.dx[i]   # GridBase::getPoint
            if interval is not None:  # evaluate at the nearest limit; derivative 0 outside (PLUMED int_der)
                outside = (xx < interval[0]) | (xx > interval[1])
                xx = np.where(xx < interval[0], interval[0], np.where(xx > interval[1], interval[1], xx))
            per_axis.append((k, self.difference(i, center[i], xx) * inv[i]))
        # every combination of axis neighbours (PLUMED's loop order does not matter for the per-point sums)
        mesh_k = np.meshgrid(*[a[0] for a in per_axis], indexing="ij")
        mesh_dp = np.meshgrid(*[a[1] for a in per_axis], indexing="ij")
        dp2 = mesh_dp[0] * mesh_dp[0]
        for i in range(1, self.d):
            dp2 = dp2 + mesh_dp[i] * mesh_dp[i]
        dp2 = dp2 * 0.5
        inside = dp2 < DP2CUTOFF
        bias = height * np.exp(-dp2)
        der = [np.where(inside, 0.0 - bias * mesh_dp[i] * inv[i] * sa, 0.0) for i in range(self.d)]
        if outside is not None:
            der[0] = np.where(outside, 0.0, der[0])
        bias = np.where(inside, sa * bias + height * sb, 0.0)
        flat = mesh_k[self.d - 1]
        for i in range(self.d - 1, 0, -1):
            flat = flat * self.nbin[i - 1] + mesh_k[i - 1]
        flat = flat.ravel()
        np.add.at(self.value, flat, bias.ravel())  # add.at: a wrapped support may list a point twice (PLUMED too)
        for i in range(self.d):
            np.add.at(self.der[:, i], flat, der[i].ravel())

    def get_value(self, x) -> float:
        """GridBase::getValue(x) with spline."""
        return self.get_value_and_derivatives(x)[0]

    def get_value_and_derivatives(self, x):
        """GridBase::getValueAndDerivatives(x) with spline, a direct port: (V, [dV/dx_j])."""
        idx = self.cell(x)
        xfloor = [self.min[i] + idx[i] * self.dx[i] for i in range(self.d)]
        value = 0.0
        der = [0.0] * self.d
        for corner in range(1 << self.d):
            tmp, nidx = corner, []
            for j in range(self.d):
                i0 = tmp % 2 + idx[j]
                tmp //= 2
                if i0 == self.nbin[j]:
                    if not self.periodic[j]:
                        break
                    i0 = 0
                nidx.append(i0)
            if len(nidx) != self.d:
                continue
            k = self.flat_index(nidx)
            grid, dder = float(self.value[k]), self.der[k]
            ff = 1.0
            C, D = [0.0] * self.d, [0.0] * self.d
            for j in range(self.d):
                x0 = 0 if nidx[j] == idx[j] else 1
                dx = float(self.dx[j])
                X = abs((x[j] - xfloor[j]) / dx - float(x0))
                X2 = X * X
                X3 = X2 * X
                yy = 0.0 if abs(grid) < 0.0000001 else -float(dder[j]) / grid
                sgn = -1.0 if x0 else 1.0
                C[j] = (1.0 - 3.0 * X2 + 2.0 * X3) - sgn * yy * (X - 2.0 * X2 + X3) * dx
                D[j] = (-6.0 * X + 6.0 * X2) - sgn * yy * (1.0 - 4.0 * X + 3.0 * X2) * dx
                D[j] *= sgn / dx
                ff *= C[j]
            for j in range(self.d):
                fd = D[j]
                for i in range(self.d):
                    if i != j:
                        fd *= C[i]
                der[j] += grid * fd
            value += grid * ff
        return value, der

    def table_values(self) -> np.ndarray:
        """Node values for an OpenMM Continuous{1,2,3}DFunction (x fastest). Periodic axes repeat the first node.
        2026-11-27 (1126-01, docs/design_boundary_binary.md C1): a 1-D float64 ndarray (a copy), not a Python list:
        the molink protocol sends it as a binary frame and the MD takes it as is (the same doubles)."""
        v = self.value.reshape(self.nbin[::-1])               # C-order view of the column-major layout: [..., i1, i0]
        for ax in range(self.d):
            if self.periodic[ax]:
                a = self.d - 1 - ax
                first = np.take(v, [0], axis=a)
                v = np.concatenate([v, first], axis=a)
        return np.array(v.ravel(), dtype=np.float64)

    def table_shape(self) -> list:
        return [n + 1 if p else n for n, p in zip(self.nbin, self.periodic)]


class MetaDMethod(HillsLog):
    """Sidecar method "metad" (sidecar.methods). One bias of kind "metad" in the config.

    Deposition: one hill at every update sample that is not the initial one (the MD flags update boundaries every
    update_stride segments, so PACE = segment_steps * update_stride; the initial sample of a fresh run is PLUMED's
    first step, which deposits nothing). The hill centre is the CV value of that sample (§5.5 float64 readout).
    Target at an update boundary b: the full table {bias name: node values} including the hill of b.
    """

    def __init__(self, config, options: dict):
        mt = [b for b in config.biases if b.kind == "metad"]
        if len(mt) != 1:
            raise ValueError(f"method metad needs exactly one bias of kind 'metad', got {[b.name for b in mt]}")
        self.bias = b = mt[0]
        p = b.parameters
        period = {c.name: c.period for c in config.cvs}
        names = [c.name for c in config.cvs]
        self.idx = [names.index(cv) for cv in b.cvs]  # the sample carries every CV of the config
        self.sigma = [float(s) for s in p["sigma"]]
        self.biasfactor = p.get("biasfactor")
        self.kbt = KB_PLUMED * float(p["temperature"]) if "temperature" in p else None
        self.damp = float(p.get("dampfactor", 0.0))          # PLUMED DAMPFACTOR (TODOLIST 1215 H115)
        self.calc_max_bias = bool(p.get("calc_max_bias", False))
        self.max_bias = 0.0
        self.acceleration = bool(p.get("acceleration", False))   # PLUMED ACCELERATION (TODOLIST 1215 H116)
        self.acc, self.acc_step, self.mean_acc = 0.0, None, 1.0
        if "tau" in p:              # PLUMED MetaD TAU (TODOLIST 1215 H114): height from tau, timestep and PACE
            dt = (config.extra.get("run") or {}).get("timestep_ps")
            if dt is None:
                raise ValueError(f"metad {b.name}: tau needs run.timestep_ps in the config")
            if self.biasfactor is not None:
                g = float(self.biasfactor)
                self.height0 = ((self.kbt * (g - 1.0)) / float(p["tau"]) if g != 1.0 else self.kbt / float(p["tau"])) \
                    * float(dt) * int(p["pace"])
            else:                   # damped only
                self.height0 = (self.kbt * self.damp) / float(p["tau"]) * float(dt) * int(p["pace"])
        else:
            self.height0 = float(p["height"])
        self.welltemp = self.biasfactor is not None
        self.grid_args = (list(p["grid_min"]), list(p["grid_max"]), [int(n) for n in p["grid_bin"]],
                          [period[cv] > 0 for cv in b.cvs])
        self.interval = tuple(p["interval"]) if p.get("interval") is not None else None
        if self.interval is not None and period[b.cvs[0]] > 0:
            raise ValueError(f"metad {b.name}: interval cannot be used with a periodic CV (as PLUMED)")
        self.grid = PlumedGrid(*self.grid_args)
        self.calc_rct = bool(p.get("calc_rct", False))      # PLUMED CALC_RCT (TODOLIST 1215 H109)
        self.rct_every = int(p["pace"]) * int(p.get("rct_ustride", 1))
        self.rct = 0.0
        self.hills = []          # [step, time_ps, center, height, walker]
        self.new_hills = []      # hills deposited since the worker last collected them (for the HILLS log)

    def height(self, center) -> float:
        """PLUMED MetaD::getHeight: well-tempering, then DAMPFACTOR."""
        h = self.height0
        if self.welltemp:
            v = self.grid.get_value(center)
            if self.biasfactor > 1.0:
                h = self.height0 * math.exp(-v / (self.kbt * (self.biasfactor - 1.0)))
            else:
                h = self.height0 * math.exp(-v / self.kbt)
        if self.damp > 0.0:
            h *= math.exp(-float(self.grid.value.max()) / (self.kbt * self.damp))
        return h

    def on_sample(self, sample: dict) -> None:
        """Single walker (or async multi-walker: each walker's hill as its sample arrives)."""
        self.on_round([sample], rescale=False)

    def on_round(self, samples, rescale: bool) -> None:
        """One deposition round (PLUMED METAD with WALKERS_MPI, MetaD::update): every walker's height is computed on
        the grid before any hill of this round is added, then the hills are added in the order given (walker order).
        rescale: reproduce the WALKERS_MPI round trip of the WT height through h * gamma/(gamma - 1) and back
        (all_height * fact), which can change it by an ulp; PLUMED does it only with WALKERS_MPI."""
        if self.acceleration:       # PLUMED MetaD::calculate, before this step's hill; the first step only sets the origin
            for s in samples:
                if int(s.get("walker_id", 0)) != 0:
                    continue
                st = int(s["step"])
                if self.acc_step is not None and st > self.acc_step:
                    c = [self.grid.bring_back(k, float(s["cv"][i])) for k, i in enumerate(self.idx)]
                    ene = 0.0 if (self.welltemp and self.biasfactor == 1.0) else self.grid.get_value(c)
                    self.acc += (st - self.acc_step) * math.exp(ene / self.kbt)
                    self.mean_acc = self.acc / st
                self.acc_step = st
        dep = [s for s in samples if s["update"] and not s["initial"]]
        if not dep:
            return
        recs = []
        for s in dep:
            center = [self.grid.bring_back(k, float(s["cv"][i])) for k, i in enumerate(self.idx)]
            h = self.height(center)
            if rescale:
                up = self.biasfactor / (self.biasfactor - 1.0) if self.welltemp and self.biasfactor > 1.0 else 1.0
                fact = (self.biasfactor - 1.0) / self.biasfactor if self.welltemp and self.biasfactor > 1.0 else 1.0
                h = (h * up) * fact
            recs.append([int(s["step"]), float(s["sim_time_ps"]), center, h, int(s.get("walker_id", 0))])
        for rec in recs:
            self.grid.add_hill(rec[2], self.sigma, rec[3], self.interval)
            self.hills.append(rec)
            self.new_hills.append(rec)
        if self.calc_rct and recs and recs[-1][0] % self.rct_every == 0:
            self.compute_rct()
        if self.calc_max_bias and recs:
            self.max_bias = float(self.grid.value.max())

    def compute_rct(self) -> float:
        """PLUMED MetaD::computeReweightingFactor on the grid nodes (all of them, PLUMED's index order)."""
        if self.welltemp and self.biasfactor == 1.0:
            self.rct = 0.0
            return self.rct
        if self.welltemp:
            mbf, mbfv = self.biasfactor / (self.biasfactor - 1.0) / self.kbt, 1.0 / (self.biasfactor - 1.0) / self.kbt
        else:
            mbf, mbfv = 1.0 / self.kbt, 0.0
        v = self.grid.value
        vmax = float(v.max())
        z0 = float(np.exp(mbf * (v - vmax)).sum())
        zv = float(np.exp(mbfv * (v - vmax)).sum())
        self.rct = self.kbt * math.log(z0 / zv) + vmax
        return self.rct

    def prepare(self, step: int) -> dict:
        return {self.bias.name: self.grid.table_values()}

    def summary(self, target: dict) -> dict:
        """What the results log keeps instead of the full table."""
        return {"hills": len(self.hills), "table_points": len(target[self.bias.name]),
                **({"rct": self.rct} if self.calc_rct else {}),
                **({"max_bias": self.max_bias} if self.calc_max_bias else {}),
                **({"acc": self.mean_acc} if self.acceleration else {})}

    def on_commit(self, msg: dict) -> None:
        pass

    def state(self) -> dict:
        if self.acceleration:
            return {"hills": self.hills, "acc": [self.acc, self.acc_step, self.mean_acc]}
        return {"hills": self.hills}

    def load(self, state: dict) -> None:
        self.grid = PlumedGrid(*self.grid_args)
        self.hills = []
        for rec in state["hills"]:
            step, t, center, h = rec[:4]
            self.grid.add_hill(center, self.sigma, h, self.interval)
            self.hills.append([step, t, list(center), h, rec[4] if len(rec) > 4 else 0])
        self.new_hills = []
        if self.calc_rct:            # PLUMED recomputes c(t) on a restart
            self.compute_rct()
        if self.calc_max_bias:
            self.max_bias = float(self.grid.value.max())
        if self.acceleration and state.get("acc") is not None:
            self.acc, self.acc_step, self.mean_acc = float(state["acc"][0]), state["acc"][1], float(state["acc"][2])
