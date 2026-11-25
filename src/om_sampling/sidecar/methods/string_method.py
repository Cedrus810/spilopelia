"""Restrained string in collective variables: the numerical core (design docs/design_string.md, user decisions S1-S6,
2026-10-20; algorithm as restated in Maragliano, Roux, Vanden-Eijnden, J. Chem. Theory Comput. 10, 524 (2014) §3.1).
numpy only (the Sidecar does not import torch).

One iteration, for images z_0 .. z_{N-1} in d-dimensional CV space:
  evolve        z_i <- z_i - h M_i g_i          (Eq. 19; g_i = estimated grad W at z_i, M_i the CV metric tensor)
  reparametrize equal arc length along the piecewise-linear curve through the images (Eq. 20-21); the arc length uses
                Delta theta / scale per CV (decision S5: CVs of different units need explicit scales); the two end
                images keep their evolved positions (decision S4, free end points; [MRV14] does not state it)
Periodic CVs: images are stored unwrapped along the string (each image within half a period of its predecessor), so
the polyline does not jump across the branch cut; the MD's harmonic restraint wraps differences itself (contract §2).
Free energy along the string: trapezoidal integral of g along the polyline (profile()).
"""
from __future__ import annotations

import math

import numpy as np

from ._logs import RecordsLog


def wrap(d, periods):
    """Differences wrapped into [-P/2, P/2) for periodic CVs (period > 0), unchanged otherwise."""
    d = np.array(d, dtype=np.float64)
    for k, p in enumerate(periods):
        if p > 0:
            d[..., k] = d[..., k] - p * np.floor(d[..., k] / p + 0.5)
    return d


def unwrap_path(z, periods) -> np.ndarray:
    """Make consecutive images continuous: z_k = z_{k-1} + wrap(z_k - z_{k-1})."""
    z = np.array(z, dtype=np.float64)
    for k in range(1, len(z)):
        z[k] = z[k - 1] + wrap(z[k] - z[k - 1], periods)
    return z


def arc_lengths(z, scales) -> np.ndarray:
    """Cumulative arc length l_0 = 0, l_k = sum_{m <= k} |(z_m - z_{m-1}) / scale| (Eq. 20 with scaled CVs)."""
    seg = np.sqrt((((np.diff(z, axis=0)) / np.asarray(scales, dtype=np.float64)) ** 2).sum(axis=1))
    out = np.zeros(len(z))
    for k in range(len(seg)):
        out[k + 1] = out[k] + seg[k]
    return out


def reparametrize(z, scales) -> np.ndarray:
    """New images at equal arc length along the polyline through z (Eq. 21); end images unchanged."""
    z = np.asarray(z, dtype=np.float64)
    n = len(z)
    lengths = arc_lengths(z, scales)
    total = lengths[-1]
    out = np.empty_like(z)
    out[0], out[-1] = z[0], z[-1]
    seg = 0
    for i in range(1, n - 1):
        target = total * i / (n - 1)
        while seg < n - 2 and lengths[seg + 1] < target:
            seg += 1
        span = lengths[seg + 1] - lengths[seg]
        t = 0.0 if span == 0 else (target - lengths[seg]) / span
        out[i] = z[seg] + t * (z[seg + 1] - z[seg])
    return out


def evolve(z, grad, metric, h: float, fixed_ends: bool = False) -> np.ndarray:
    """z_i - h M_i g_i (Eq. 19); fixed_ends keeps the end images (option of decision S4)."""
    z = np.asarray(z, dtype=np.float64)
    step = h * np.einsum("iab,ib->ia", np.asarray(metric, dtype=np.float64), np.asarray(grad, dtype=np.float64))
    out = z - step
    if fixed_ends:
        out[0], out[-1] = z[0], z[-1]
    return out


def iterate(z, grad, metric, h: float, scales, periods, fixed_ends: bool = False) -> np.ndarray:
    """One string iteration: evolve, unwrap, reparametrize."""
    return reparametrize(unwrap_path(evolve(z, grad, metric, h, fixed_ends), periods), scales)


def profile(z, grad) -> np.ndarray:
    """W(z_i) - W(z_0) = sum_k 0.5 (g_k + g_{k+1}) . (z_{k+1} - z_k) along the (unwrapped) string."""
    z, g = np.asarray(z, dtype=np.float64), np.asarray(grad, dtype=np.float64)
    out = np.zeros(len(z))
    for k in range(len(z) - 1):
        out[k + 1] = out[k] + 0.5 * float(np.dot(g[k] + g[k + 1], z[k + 1] - z[k]))
    return out


def step_fraction(h: float, kappa, metric) -> np.ndarray:
    """lambda_i = largest eigenvalue of h kappa^(1/2) M_i kappa^(1/2) (kappa per CV): the fraction of the way to the
    restrained average one evolution step takes (1D, constant M: z <- z + lambda (<theta> - z)); reported, not gated."""
    k = np.sqrt(np.asarray(kappa, dtype=np.float64))
    m = np.asarray(metric, dtype=np.float64)
    return np.array([h * float(np.linalg.eigvalsh(k[:, None] * mi * k[None, :]).max()) for mi in m])


def linear_string(points, n: int, scales, periods) -> np.ndarray:
    """Initial string (decision S6): n images at equal arc length on the polyline through the given points."""
    p = unwrap_path(np.asarray(points, dtype=np.float64), periods)
    dense = np.concatenate([np.linspace(p[k], p[k + 1], 200, endpoint=False) for k in range(len(p) - 1)] + [p[-1:]])
    lengths = arc_lengths(dense, scales)
    targets = lengths[-1] * np.arange(n) / (n - 1)
    return np.stack([np.interp(targets, lengths, dense[:, j]) for j in range(p.shape[1])], axis=1)


__all__ = ["wrap", "unwrap_path", "arc_lengths", "reparametrize", "evolve", "iterate", "profile", "step_fraction",
           "linear_string", "StringMethod"]


class StringMethod(RecordsLog):
    """Sidecar method "string": restrained string with mean forces and metric (decisions S1-S6), one image per walker
    of a shared Sidecar (sidecar/multi.py, strict rounds). Options (config `sidecar.string`):
      bias          name of the harmonic bias whose `at` are the image centres (its kappa is the restraint)
      points        [[z...], ...] end points (and optional intermediate points) of the initial string (S6)
      h             evolution step (S6; no default)
      discard_steps steps after each iteration start whose samples are not averaged (S6; no default)
      scales        per-CV arc-length scales; required when the CVs' units differ (S5)
      fixed_ends    keep the end images (S4 option; default false = free ends)
      fixed_metric  d x d matrix used for every image instead of the readout average <M> (negative controls such as
                    the wrong-metric run of S-V3, docs/STATUS.md T2); default: absent = readout metric (S3). The
                    readout average is still logged (metric_readout)
    Iteration k: centres z^k committed at update boundary b_k (path A, lag 0) govern (b_k, b_{k+1}]; the samples with
    b_k + discard_steps < step <= b_{k+1} (including the update sample at b_{k+1}) are averaged; at b_{k+1}:
    g_i = -kappa <wrap(theta - z_i)> (Eq. 26), M_i = <M(x)> (Eq. 27), z <- iterate(z, g, M, h) (Eq. 19-21).
    """

    per_walker_targets = True
    log_name = "string"

    def __init__(self, config, options: dict):
        options = options or {}
        self.nw = int(options.get("walkers", 1))
        if self.nw < 2:
            raise ValueError("method string needs several walkers (one per image): sidecar.walkers >= 2")
        so = dict(options.get("string") or {})
        for k in ("bias", "points", "h", "discard_steps"):
            if k not in so:
                raise ValueError(f"method string needs sidecar.string.{k} (design S6: no default)")
        bs = [b for b in config.biases if b.name == so["bias"]]
        if len(bs) != 1 or bs[0].kind != "harmonic":
            raise ValueError(f"sidecar.string.bias {so['bias']!r} must name one harmonic bias")
        self.bias = b = bs[0]
        cvs = {c.name: c for c in config.cvs}
        names = [c.name for c in config.cvs]
        self.cv_names = list(b.cvs)
        self.idx = [names.index(cv) for cv in self.cv_names]
        self.periods = [cvs[cv].period for cv in self.cv_names]
        units = {cvs[cv].units for cv in self.cv_names}
        if so.get("scales") is None:
            if len(units) > 1:
                raise ValueError(f"string CVs {self.cv_names} have different units {sorted(units)}: equal arc length "
                                 "needs sidecar.string.scales (design S5)")
            self.scales = [1.0] * len(self.cv_names)
        else:
            self.scales = [float(x) for x in so["scales"]]
            if len(self.scales) != len(self.cv_names) or any(x <= 0 for x in self.scales):
                raise ValueError("sidecar.string.scales: one positive value per CV")
        self.kappa = np.array(b.parameters["kappa"], dtype=np.float64)
        self.h = float(so["h"])
        self.discard = int(so["discard_steps"])
        self.fixed_ends = bool(so.get("fixed_ends", False))
        fm = so.get("fixed_metric")
        self.fixed_metric = None
        if fm is not None:
            self.fixed_metric = np.asarray(fm, dtype=np.float64)
            d = len(self.cv_names)
            if self.fixed_metric.shape != (d, d) or not np.allclose(self.fixed_metric, self.fixed_metric.T) \
                    or np.linalg.eigvalsh(self.fixed_metric).min() <= 0:
                raise ValueError(f"sidecar.string.fixed_metric: a symmetric positive definite {d} x {d} matrix")
        pts = np.asarray(so["points"], dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] != len(self.cv_names):
            raise ValueError(f"sidecar.string.points: at least two points of {len(self.cv_names)} values")
        self.z0 = linear_string(pts, self.nw, self.scales, self.periods)
        self._reset()

    def _reset(self) -> None:
        d = len(self.cv_names)
        self.z = self.z0.copy()
        self.iteration = 0
        self.iter_start = None
        self.n = [0] * self.nw
        self.sum_d = np.zeros((self.nw, d))
        self.sum_m = np.zeros((self.nw, d, d))
        self.new_records = []

    # ---- samples and rounds
    def on_walker_sample(self, m: dict) -> None:
        if self.iter_start is None or m.get("initial") or m["step"] - self.iter_start <= self.discard:
            return
        w = int(m["walker_id"])
        theta = np.array([float(m["cv"][i]) for i in self.idx])
        self.sum_d[w] += wrap(theta - self.z[w], self.periods)
        met = np.asarray(m["metric"], dtype=np.float64)
        self.sum_m[w] += met[np.ix_(self.idx, self.idx)]
        self.n[w] += 1

    def on_round(self, samples, rescale: bool) -> None:
        step = int(samples[0]["step"])
        if self.iter_start is not None:
            empty = [w for w in range(self.nw) if self.n[w] == 0]
            if empty:
                raise ValueError(f"string iteration {self.iteration} (steps {self.iter_start}..{step}): images {empty} "
                                 f"have no sample after discard_steps {self.discard}; lengthen the iteration")
            cnt = np.array(self.n, dtype=np.float64)
            mean_d = self.sum_d / cnt[:, None]
            g = -self.kappa[None, :] * mean_d
            met_readout = self.sum_m / cnt[:, None, None]
            met = met_readout if self.fixed_metric is None else np.broadcast_to(self.fixed_metric, met_readout.shape)
            z_old = self.z.copy()
            self.z = iterate(z_old, g, met, self.h, self.scales, self.periods, self.fixed_ends)
            rec = {
                "iteration": self.iteration, "start": self.iter_start, "end": step, "samples": self.n,
                "z": z_old.tolist(), "mean_theta": (z_old + mean_d).tolist(), "grad": g.tolist(),
                "metric": met.tolist(), "step_fraction": step_fraction(self.h, self.kappa, met).tolist(),
                "free_energy": profile(z_old, g).tolist(), "z_new": self.z.tolist(),
                "displacement": float(np.abs(wrap(self.z - z_old, self.periods)).max())}
            if self.fixed_metric is not None:
                rec["metric_readout"] = met_readout.tolist()
            self.new_records.append(rec)
            self.iteration += 1
        self.iter_start = step
        self.n = [0] * self.nw
        self.sum_d[:] = 0.0
        self.sum_m[:] = 0.0

    def on_sample(self, sample: dict) -> None:
        raise ValueError("method string runs with several walkers only (sidecar/multi.py)")

    def prepare(self, step: int) -> dict:
        zw = wrap(self.z, self.periods)   # the MD restraint wraps differences; send values inside the domain
        return {str(w): {self.bias.global_name("at", cv): float(zw[w, a]) for a, cv in enumerate(self.cv_names)}
                for w in range(self.nw)}

    def summary(self, target: dict) -> dict:
        return {"iteration": self.iteration, "images": self.nw}

    def on_commit(self, msg: dict) -> None:
        pass

    def state(self) -> dict:
        return {"z": self.z.tolist(), "iteration": self.iteration, "iter_start": self.iter_start, "n": list(self.n),
                "sum_d": self.sum_d.tolist(), "sum_m": self.sum_m.tolist()}

    def load(self, state: dict) -> None:
        self._reset()
        self.z = np.array(state["z"], dtype=np.float64)
        self.iteration = int(state["iteration"])
        self.iter_start = state["iter_start"]
        self.n = [int(x) for x in state["n"]]
        self.sum_d = np.array(state["sum_d"], dtype=np.float64)
        self.sum_m = np.array(state["sum_m"], dtype=np.float64)
