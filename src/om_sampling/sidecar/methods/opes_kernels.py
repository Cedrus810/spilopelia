"""Sidecar method "opes_kernels": OPES_METAD without a grid, 1-8 kernel dimensions (2026-12-22, construction plan 12-16
ticket T133). numpy + math only.

Estimator: OPES_METAD's (opes.py: weights exp(V/kT), KDEnorm = sum of weights, Zed = mean over the kernel centres, sigma
rescaled with N_eff unless fixed_sigma, compression), with one difference: a kernel is the plain Gaussian
h exp(-|d/sigma|^2 / 2), not PLUMED's kernel cut at the cutoff and shifted to zero there. The native module evaluates
plain Gaussians over all kernels (bias/kernel_table.py), so the V used for the weights here is the function the MD
feels. In terms of the parent class: cutoff infinite, value at the cutoff 0.

Angles (T145): a periodic bias CV gets the von Mises kernel of bias/kernel_table.py, exp(-(1 - cos d) / sigma^2), in every
sum; merging uses the wrapped difference (as OPES_METAD) for the distance, the mean and the variance.

Coordinates: y = A r + b with the bias's `projection` / `projection_offset` (r = the bias CVs, none periodic), or y = r.
sigma, the kernels and the compression live in y.

Capacity: the module's table has a fixed size. When it is full and the new kernel is not within the compression
threshold of any kernel, it is merged into the nearest one (height, mean and variance conserved, as any OPES merge) and
counted in `forced_merges`; the run goes on and no weight is lost. A growing count means the capacity or sigma is too
small.

Target at an update boundary b: {bias name: {kernels (n x (1 + 2d): h, centre, sigma), zed, kdenorm}} including the
kernel of b, active from b + 1 (contract §5.1).
"""
from __future__ import annotations

import math

import numpy as np

from .opes import OPESMethod, opes_constants


class _NoGrid:
    """The parts of PlumedGrid the OPES loops use, without bounds: the period of the angles, nothing else."""

    def __init__(self, periodic):
        q = np.array(periodic, dtype=bool)
        self.inv_mmm = np.where(q, 1.0 / (2 * math.pi), 0.0)
        self.mmm = np.where(q, 2 * math.pi, 0.0)
        self.min = np.where(q, -math.pi, 0.0)


class KernelOPESMethod(OPESMethod):
    def __init__(self, config, options: dict):
        bs = [b for b in config.biases if b.kind == "opes_kernels"]
        if len(bs) != 1:
            raise ValueError(f"method opes_kernels needs exactly one bias of kind 'opes_kernels', got {[b.name for b in bs]}")
        if int((options or {}).get("walkers", 1)) > 1:
            raise ValueError("method opes_kernels: one walker only (several walkers not implemented)")
        self.bias = b = bs[0]
        p = b.parameters
        names = [c.name for c in config.cvs]
        from ...bias.kernel_table import periodic_flags
        per = periodic_flags(b.name, b.cvs, {c.name: c for c in config.cvs}, p.get("projection") is not None)
        self.idx = [names.index(cv) for cv in b.cvs]
        self.A = None if p.get("projection") is None else np.array(p["projection"], dtype=np.float64)
        self.b = None if self.A is None else np.array(p["projection_offset"], dtype=np.float64)
        self.d = len(b.cvs) if self.A is None else len(self.A)
        self.periodic = list(per) if self.A is None else [False] * self.d
        self._q = np.array(self.periodic, dtype=bool)
        c = opes_constants(p)
        self.kbt, self.biasfactor, self.prefactor = c["kbt"], c["biasfactor"], c["prefactor"]
        self.epsilon, self.threshold2 = c["epsilon"], c["threshold2"]
        self.cutoff2, self.val_at_cutoff = math.inf, 0.0
        self.sigma0 = [float(s) for s in p["sigma"]]
        self.sigma_min = [float(s) for s in p["sigma_min"]] if p.get("sigma_min") is not None else None
        self.fixed_sigma = bool(p.get("fixed_sigma", False))
        self.no_zed = bool(p.get("no_zed", False))
        self.recursive_merge = not bool(p.get("recursive_merge_off", False))
        self.calc_work = False
        self.capacity = int(p["capacity"])
        self.grid = _NoGrid(self.periodic)
        self.track_decisions = False
        self._init_impl()
        self._gpu_table = False
        self._reset()

    def _reset(self) -> None:
        super()._reset()
        self.forced = 0

    def state(self) -> dict:
        return dict(super().state(), forced_merges=self.forced)

    def load(self, state: dict) -> None:
        super().load(state)
        self.forced = int(state["forced_merges"])

    def project(self, r) -> np.ndarray:
        r = np.asarray(r, dtype=np.float64)
        return r if self.A is None else r @ self.A.T + self.b

    def on_round(self, samples, rescale: bool = False) -> None:
        dep = [s for s in samples if s["update"] and not s["initial"]]
        if not dep:
            return
        self._deposit_round([(int(s["step"]), float(s["sim_time_ps"]),
                              self.project([float(s["cv"][i]) for i in self.idx]).tolist(),
                              int(s.get("walker_id", 0))) for s in dep])

    def _add_kernel(self, height, center, sigma) -> list:
        n = len(self.kernels)
        if n < self.capacity or (self.threshold2 != 0 and self._mergeable(center, n) < n):
            return super()._add_kernel(height, center, sigma)
        keep = self.threshold2, self.recursive_merge
        self.threshold2, self.recursive_merge = math.inf, False      # full: into the nearest kernel, once
        try:
            self.forced += 1
            return super()._add_kernel(height, center, sigma)
        finally:
            self.threshold2, self.recursive_merge = keep

    # ---- the kernel sums with angles (the parent's loops wrap a Gaussian); without angles the parent's code runs
    def _vals(self, K, X) -> np.ndarray:
        """kernel values (points, kernels); K rows [h, centre, sigma]"""
        K = np.asarray(K, dtype=np.float64).reshape(-1, 1 + 2 * self.d)
        dy = np.asarray(X, dtype=np.float64).reshape(-1, 1, self.d) - K[None, :, 1:1 + self.d]
        half = np.where(self._q, 2.0 * np.sin(0.5 * dy) ** 2, 0.5 * dy * dy)
        return K[:, 0] * np.exp(-(half / K[:, 1 + self.d:] ** 2).sum(axis=2))

    def _zed_sum(self, old_kdenorm: float, old_nker: int) -> float:
        if not self._q.any():
            return super()._zed_sum(old_kdenorm, old_nker)
        K, D = self._K, np.array([self._row(k) for k in self.delta], dtype=np.float64)
        ks, ds, C = len(K), len(D), slice(1, 1 + self.d)
        if ks * ks < 3 * ks * ds + 2 * ds * ds + 100:                  # the parent's switch
            return float(self._vals(K, K[:, C]).sum())
        sign = np.where(D[:, 0] < 0, -1.0, 1.0)
        return float(self.zed * old_kdenorm * old_nker + self._vals(D, K[:, C]).sum()
                     + (sign[:, None] * self._vals(K, D[:, C])).sum() - (sign[:, None] * self._vals(D, D[:, C])).sum())

    def prob_and_derivatives(self, x):
        if not self._q.any():
            return super().prob_and_derivatives(x)
        if not len(self._K):
            return 0.0, [0.0] * self.d
        v = self._vals(self._K, [x])[0]
        dy = np.asarray(x, dtype=np.float64) - self._K[:, 1:1 + self.d]
        g = -(v[:, None] * np.where(self._q, np.sin(dy), dy) / self._K[:, 1 + self.d:] ** 2).sum(axis=0)
        return float(v.sum()) / self.kdenorm, (g / self.kdenorm).tolist()

    def bias_values(self, r) -> np.ndarray:
        """V at many points r (m, bias CVs) (bias/kernel_table.py, the module's formula)."""
        from ...bias.kernel_table import KernelTable
        return KernelTable.from_method(self, [""] * len(self.idx)).energy(r)[0]

    def grid_values(self):
        raise NotImplementedError("opes_kernels has no grid")

    def prepare(self, step: int) -> dict:
        return {self.bias.name: {"kernels": np.array(self._K, dtype=np.float64), "zed": float(self.zed),
                                 "kdenorm": float(self.kdenorm)}}

    def summary(self, target: dict) -> dict:
        return {"kernels": len(self.kernels), "capacity": self.capacity, "forced_merges": self.forced,
                "deposited": self.counter - 1, "zed": self.zed, "kdenorm": self.kdenorm,
                "rct": self.kbt * math.log(self.sum_weights / self.counter),
                "neff": math.pow(1 + self.sum_weights, 2) / (1 + self.sum_weights2),
                "bias_at_deposit": None if self.last is None else self.last["bias"]}


__all__ = ["KernelOPESMethod"]
