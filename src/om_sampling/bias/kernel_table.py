"""Kernel table: a bias given by a list of Gaussian kernels in 1-8 dimensions, no grid (2026-12-22, construction plan
12-16 tickets T131 / T132). numpy only; the independent reference of the native module's ok_* evaluation
(runtime.molink_force.OpesKernelsNative) and the file format of the static bias kind `kernel_table`.

    B(r) = pref * logaddexp(log p(y) - log_z, log_eps),      y = A r + b  (or y = r without a projection)
    log p(y) = logsumexp_k (logw_k - 1/2 sum_j ((y_j - c_kj) / sigma_kj)^2)

Angle dimensions (`periodic`, radians, period 2 pi; T145): the term is (1 - cos(y_j - c_kj)) / sigma_kj^2 instead of
1/2 ((y_j - c_kj) / sigma_kj)^2, a von Mises kernel: the same for narrow kernels, and value and force are continuous
across +-pi (a wrapped Gaussian has a kink half a turn from its centre). Not with a projection: a linear combination of
angles does not have their period.

Every kernel counts everywhere (no cutoff, no shift). That is not PLUMED's OPES kernel, which is cut at
sqrt(2 barrier / ...) and shifted to zero there, so a table made from an opes_metad run would be a different function;
from_method takes opes_kernels runs only, whose Sidecar uses exactly this definition.

File (.npz, no pickles): cvs (feature order, the bias's cvs), units (per feature), centers (n, d), sigma (n, d),
logw (n), log_z, log_eps, pref (kJ/mol), version (integer, chosen by the writer), optionally periodic (d flags), and with a projection A (d, n_in),
b (d). An empty table (n = 0) gives the constant pref * log_eps.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

MAX_DIM = 8          # native module ok_* (0.8.26)
MAX_INPUTS = 64      # kMaxCV of the module
FIELDS = ("cvs", "units", "centers", "sigma", "logw", "log_z", "log_eps", "pref", "A", "b", "version", "periodic")


def kernel_bias(y, centers, inv_s2, logw, log_z, log_eps, pref, periodic=None):
    """(B(y), dB/dy) for points y (m, d): the formula above, log-sum-exp in double."""
    y = np.asarray(y, dtype=np.float64)
    m, d = y.shape
    if len(logw) == 0:
        return np.full(m, pref * log_eps), np.zeros((m, d))
    out, grad = np.empty(m), np.empty((m, d))
    step = max(1, (1 << 22) // (len(logw) * d))
    for a in range(0, m, step):
        dy = y[a:a + step, None, :] - centers[None]
        half = 0.5 * dy * dy
        if periodic is not None and any(periodic):
            q = np.asarray(periodic, dtype=bool)
            half[:, :, q] = 2.0 * np.sin(0.5 * dy[:, :, q]) ** 2
            dy[:, :, q] = np.sin(dy[:, :, q])
        t = logw[None] - (inv_s2[None] * half).sum(axis=2)
        top = t.max(axis=1, keepdims=True)
        w = np.exp(t - top)
        s = w.sum(axis=1)
        x = top[:, 0] + np.log(s) - log_z
        g = -(w[:, :, None] * inv_s2[None] * dy).sum(axis=1) / s[:, None]
        out[a:a + step] = pref * np.logaddexp(x, log_eps)
        with np.errstate(over="ignore"):                 # far below the floor: the factor is 0
            grad[a:a + step] = (pref / (1.0 + np.exp(log_eps - x)))[:, None] * g
    return out, grad


def periodic_flags(name: str, cv_names, byname: dict, projected: bool) -> tuple:
    """which bias CVs are angles; refuses what the kernels cannot represent."""
    per = tuple(byname[c].period > 0 for c in cv_names)
    if any(per) and projected:
        raise ValueError(f"bias {name}: periodic CVs {[c for c, q in zip(cv_names, per) if q]} cannot go through a projection "
                         "(a linear combination does not have their period); use their cos and sin (kind trig) as CVs")
    odd = [c for c, q in zip(cv_names, per) if q and abs(byname[c].period - 2 * np.pi) > 1e-12]
    if odd:
        raise ValueError(f"bias {name}: CVs {odd} have a period other than 2 pi")
    return per


@dataclass(frozen=True)
class KernelTable:
    cvs: tuple
    units: tuple
    centers: np.ndarray
    sigma: np.ndarray
    logw: np.ndarray
    log_z: float
    log_eps: float
    pref: float
    A: np.ndarray | None = None
    b: np.ndarray | None = None
    version: int = 1
    periodic: tuple | None = None

    def __post_init__(self):
        s = object.__setattr__
        s(self, "cvs", tuple(str(c) for c in self.cvs))
        s(self, "units", tuple(str(c) for c in self.units))
        n_in = len(self.cvs)
        if not 1 <= n_in <= MAX_INPUTS or len(set(self.cvs)) != n_in or len(self.units) != n_in:
            raise ValueError(f"kernel table: 1-{MAX_INPUTS} distinct cvs with one unit each, got {self.cvs} / {self.units}")
        if (self.A is None) != (self.b is None):
            raise ValueError("kernel table: A and b come together")
        if self.A is not None:
            A = np.array(self.A, dtype=np.float64)
            if A.ndim != 2 or A.shape[1] != n_in:
                raise ValueError(f"kernel table: A is (kernel dimensions, {n_in}), got {A.shape}")
            s(self, "A", A)
            s(self, "b", np.array(self.b, dtype=np.float64).reshape(-1))
            if len(self.b) != len(A):
                raise ValueError(f"kernel table: b has {len(self.b)} values for {len(A)} rows of A")
        d = n_in if self.A is None else len(self.A)
        if not 1 <= d <= MAX_DIM:
            raise ValueError(f"kernel table: 1-{MAX_DIM} kernel dimensions, got {d}")
        for k in ("centers", "sigma"):
            a = np.array(getattr(self, k), dtype=np.float64)
            if a.size == 0:
                a = a.reshape(0, d)
            if a.ndim != 2 or a.shape[1] != d:
                raise ValueError(f"kernel table: {k} is (kernels, {d}), got {a.shape}")
            s(self, k, a)
        s(self, "logw", np.array(self.logw, dtype=np.float64).reshape(-1))
        if not len(self.centers) == len(self.sigma) == len(self.logw):
            raise ValueError("kernel table: centers, sigma and logw have different lengths")
        for k in ("log_z", "log_eps", "pref"):
            s(self, k, float(getattr(self, k)))
        s(self, "version", int(self.version))
        per = (False,) * d if self.periodic is None else tuple(bool(v) for v in self.periodic)
        if len(per) != d or (any(per) and self.A is not None):
            raise ValueError("kernel table: periodic takes one flag per kernel dimension, and none with a projection")
        s(self, "periodic", per)
        arrs = [self.centers, self.sigma, self.logw, np.array([self.log_z, self.log_eps, self.pref])]
        arrs += [] if self.A is None else [self.A, self.b]
        if not all(np.isfinite(a).all() for a in arrs) or not (self.sigma > 0).all():
            raise ValueError("kernel table: values must be finite and sigma > 0")

    @property
    def d(self) -> int:
        return self.centers.shape[1]

    @property
    def n(self) -> int:
        return len(self.logw)

    def project(self, r) -> np.ndarray:
        r = np.asarray(r, dtype=np.float64).reshape(-1, len(self.cvs))
        return r if self.A is None else r @ self.A.T + self.b

    def energy(self, r):
        """(B, dB/dr) at feature values r (m, n_in) in the order of `cvs`; kJ/mol and kJ/mol per feature unit."""
        e, g = kernel_bias(self.project(r), self.centers, 1.0 / self.sigma ** 2, self.logw, self.log_z, self.log_eps,
                           self.pref, self.periodic)
        return e, (g if self.A is None else g @ self.A)

    def differences(self, other: "KernelTable") -> list:
        """names of the fields that are not identical (values compared, no hashes)."""
        out = []
        for k in FIELDS:
            a, b = getattr(self, k), getattr(other, k)
            same = (a is None) == (b is None) if a is None or b is None else (
                np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b)
            if not same:
                out.append(k)
        return out

    def save(self, path: str) -> None:
        d = {k: getattr(self, k) for k in FIELDS if getattr(self, k) is not None}
        d["cvs"], d["units"] = np.array(self.cvs), np.array(self.units)
        tmp = path + ".tmp.npz"
        np.savez(tmp, **d)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "KernelTable":
        with np.load(path, allow_pickle=False) as z:
            missing = [k for k in FIELDS if k not in z.files and k not in ("A", "b", "version", "periodic")]
            if missing:
                raise ValueError(f"{path}: kernel table lacks {missing}")
            d = {k: z[k] for k in FIELDS if k in z.files}
        for k in ("log_z", "log_eps", "pref", "version"):
            if k in d:
                d[k] = d[k].item()
        return cls(**d)

    def check_bias(self, spec, cvs) -> None:
        """the table belongs to this bias: same features in the same order, same units, none periodic, capacity."""
        if self.cvs != tuple(spec.cvs):
            raise ValueError(f"bias {spec.name}: the kernel table's features are {list(self.cvs)}, the bias's cvs "
                             f"{list(spec.cvs)} (the order counts)")
        by = {c.name: c for c in cvs}
        units = tuple(by[c].units for c in self.cvs)
        if units != self.units:
            raise ValueError(f"bias {spec.name}: the kernel table was made with units {list(self.units)}, the CVs have "
                             f"{list(units)}")
        per = periodic_flags(spec.name, self.cvs, by, self.A is not None)
        if per != self.periodic and self.A is None:
            raise ValueError(f"bias {spec.name}: the kernel table's periodic flags are {list(self.periodic)}, the CVs' {list(per)}")
        cap = spec.parameters.get("capacity")
        if cap is not None and self.n > cap:
            raise ValueError(f"bias {spec.name}: {self.n} kernels exceed capacity {cap}")

    @classmethod
    def from_method(cls, m, units, version: int = 1) -> "KernelTable":
        """the current bias of a Sidecar method opes_kernels (sidecar.methods.opes_kernels) as a frozen table."""
        if m.bias.kind != "opes_kernels":
            raise ValueError(f"kernel table: bias kind {m.bias.kind} has cut and shifted kernels, another function")
        K = np.asarray(m._K, dtype=np.float64).reshape(-1, 1 + 2 * m.d)
        return cls(cvs=tuple(m.bias.cvs), units=tuple(units), centers=K[:, 1:1 + m.d], sigma=K[:, 1 + m.d:],
                   logw=np.log(K[:, 0]) - np.log(m.kdenorm), log_z=float(np.log(m.zed)),
                   log_eps=float(np.log(m.epsilon)), pref=m.kbt * m.prefactor, A=m.A, b=m.b, version=version,
                   periodic=m.periodic)
