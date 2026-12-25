"""Sidecar method "lowrank_opes" (docs/design_lowrank_opes.md, 2026-12-07; toy reference
experiments/2026-12-07_lowrank_bias/run_lowrank.py CPLocal).

Bias V(s) = kT (1 - 1/gamma) ln(p(s)/Z + eps) with the OPES_METAD constants (gamma = barrier/kT unless biasfactor,
eps = exp(-barrier/((1-1/gamma) kT)) unless epsilon). Density: a mixture of R non-negative CP components in K local
frames, p(s) = sum_r pi_r prod_j g_rj(z_{k(r), j}), z_k = Q_k^T (u - mu_k), u = s / scale (per CV), g_rj = sum_b w_rjb
N(z; c_b, h) on a fixed 1D basis. Fitted by streaming weighted EM (cumulative sufficient statistics on a log scale;
weight of sample b = exp(V_b(s_b)/kT) before the update, as OPES). Frames (k-means on a reservoir of samples, rotation
= eigenvectors of the reweighted within-cluster covariance) are re-estimated every frame_every update boundaries up to
step freeze_after, then frozen; a frame change rebuilds the statistics from the reservoir (batch EM) scaled to the total
weight. Z = mean p over the reservoir.

Timing as OPES (contract §5.1): every update sample that is not the initial one updates the model; the target at
boundary b includes it and is committed at b + 1. Target: {bias name: {"mu", "Q", "pi", "w", "zed"}} (ndarrays: binary
frames, design_boundary_binary.md C1). State: every array, the reservoir, the counters and the RNG state, so a resume
continues bit for bit.

subspace_estimator event (2026-12-22, T151): cdiff, plus sidecar/event_direction.py watching the update samples. The frames that
stay are made at the first update boundary at or after freeze_after (also when frame_every does not fall on it), and there the last
of the dz directions is replaced by that of the strongest event seen (scaled so that the event stays inside the density basis); no
event: cdiff. The state keeps the watcher and the W in use.

Periodic CVs (2026-12-07, after the cos/sin toy D failed): kept as angles, never rotated (z = wrap(s)), with a periodic
basis (NB wrapped Gaussians on [-pi, pi), width 2 pi / NB); the frames rotate the non-periodic block only; k-means
clusters on [u_nonperiodic, cos(angles), sin(angles)].
"""
from __future__ import annotations

import math

import numpy as np

from ..slow_subspace import kmeans, slow_subspace

KB = 0.0083144621   # kJ/mol/K (PLUMED's kB, as opes.py)


def lowrank_constants(p: dict) -> dict:
    kbt = KB * float(p["temperature"])
    barrier = float(p["barrier"])
    bf = p.get("biasfactor")
    gamma = barrier / kbt if bf is None else float(bf)
    if not gamma > 1.0:
        raise ValueError(f"lowrank_opes: biasfactor {gamma!r} must be > 1 (barrier / kT when not given)")
    pref = 1.0 - 1.0 / gamma
    eps = float(p["epsilon"]) if p.get("epsilon") is not None else math.exp(-barrier / pref / kbt)
    return {"kbt": kbt, "pref": pref, "eps": eps}


class LowRankOPESMethod:
    def __init__(self, config, options: dict):
        bs = [b for b in config.biases if b.kind == "lowrank_opes"]
        if len(bs) != 1:
            raise ValueError(f"method lowrank_opes needs exactly one bias of kind 'lowrank_opes', got "
                             f"{[b.name for b in bs]}")
        self.bias = b = bs[0]
        p = b.parameters
        names = [c.name for c in config.cvs]
        period = {c.name: c.period for c in config.cvs}
        self.idx = [names.index(cv) for cv in b.cvs]
        self.dcv = len(b.cvs)                           # CVs (readouts in subspace mode)
        self.per = np.array([period[cv] > 0 for cv in b.cvs])
        self.pi_ = np.flatnonzero(self.per)             # CV indices: periodic / non-periodic
        self.ni = np.flatnonzero(~self.per)
        self.dn = len(self.ni)
        self.sub = p.get("subspace")
        if self.sub is not None:                        # subspace mode (design 子空间模式): factors = dz projections
            if len(self.pi_):
                raise ValueError(f"lowrank_opes {b.name}: subspace needs non-periodic CVs only")
            self.dz = int(self.sub)
            self.est = p.get("subspace_estimator") or "cdiff"   # slow_subspace.py; cdiff = the 12-09 behaviour
            self.ev_p = p.get("subspace_events")
            Wf = p.get("subspace_W")                            # fixed W (dz, dn) on u = s / scale: never refitted
            self.W_fixed = None if Wf is None else np.array(Wf, dtype=np.float64).reshape(self.dz, self.dn)
            self.fn, self.fp = np.arange(self.dz), np.zeros(0, dtype=int)
        else:                                           # factors = CVs: rotated non-periodic block, angles as is
            self.dz = self.dn
            self.fn, self.fp = self.ni, self.pi_
        self.d = len(self.fn) + len(self.fp)            # factors per component
        c = lowrank_constants(p)
        self.kbt, self.pref, self.eps = c["kbt"], c["pref"], c["eps"]
        self.R, self.K = int(p["rank"]), int(p["clusters"])
        self.cl = np.repeat(np.arange(self.K), self.R // self.K)
        self.scale = np.where(self.per, 1.0, np.asarray(p["scale"], dtype=np.float64))
        nb = int(p["basis_n"])
        self.c = np.linspace(p["basis_lo"], p["basis_hi"], nb)
        self.h = float(p["basis_width"])
        self.cp = -np.pi + 2 * np.pi * np.arange(nb) / nb          # periodic basis centres and width
        self.hp = 2 * np.pi / nb
        self.nres, self.em_sweeps, self.prior = int(p["reservoir"]), int(p["em_sweeps"]), float(p["prior"])
        self.frame_every, self.freeze_after = int(p["frame_every"]), int(p["freeze_after"])
        self.seed = int(p["seed"])
        self._reset()

    # ------------------------------------------------------------------------------------------------- state
    def _reset(self) -> None:
        d, R, NB = self.d, self.R, len(self.c)
        self.rng = np.random.default_rng(self.seed)
        self.mu = np.zeros((self.K, self.dn))
        self.Q = np.repeat(np.eye(self.dn)[None, :, :self.dz], self.K, axis=0)   # (K, dn, dz)
        self.pi = np.full(R, 1.0 / R)
        self.w = np.full((R, d, NB), 1.0 / NB)
        self.zed = 1.0
        self.L = None                                   # log scale of every weighted sum
        self.W, self.A, self.B = 0.0, np.zeros(R), np.zeros((R, d, NB))
        self.res_u = np.zeros((0, self.dcv))
        self.res_lw = np.zeros(0)
        self.nseen, self.nupd, self.fitted, self.frozen = 0, 0, False, False
        self._ph = None                                 # basis values of the reservoir per cluster frame (cache)
        self.ev = self.W_used = self.ev_used = None
        if self.sub is not None and self.ev_p is not None:
            from ..event_direction import EventDirection
            self.ev = EventDirection(self.dn, self.ev_p)
        self.freezing = False

    def state(self) -> dict:
        return {"mu": self.mu.copy(), "Q": self.Q.copy(), "pi": self.pi.copy(), "w": self.w.copy(), "zed": self.zed,
                "L": self.L, "W": self.W, "A": self.A.copy(), "B": self.B.copy(), "res_u": self.res_u.copy(),
                "res_lw": self.res_lw.copy(), "nseen": self.nseen, "nupd": self.nupd, "fitted": self.fitted,
                "frozen": self.frozen, "rng": self.rng.bit_generator.state,
                **({} if self.ev is None else {"events": self.ev.state(), "W_used": None if self.W_used is None else self.W_used.copy(),
                                               "event_used": self.ev_used})}

    def load(self, state: dict) -> None:
        self._reset()
        for k in ("mu", "Q", "pi", "w", "A", "B", "res_u", "res_lw"):
            setattr(self, k, np.array(state[k], dtype=np.float64))
        self.res_u = self.res_u.reshape(-1, self.dcv)
        self.zed, self.W = float(state["zed"]), float(state["W"])
        self.L = None if state["L"] is None else float(state["L"])
        self.nseen, self.nupd = int(state["nseen"]), int(state["nupd"])
        self.fitted, self.frozen = bool(state["fitted"]), bool(state["frozen"])
        self.rng.bit_generator.state = state["rng"]
        if self.ev is not None:
            self.ev.load(state["events"])
            self.W_used = None if state["W_used"] is None else np.array(state["W_used"], dtype=np.float64).reshape(self.dz, self.dn)
            self.ev_used = state["event_used"]

    # ------------------------------------------------------------------------------------------------- model
    def _z(self, U):
        """component frames (N, R, d): the non-periodic block rotated per cluster, angles wrapped to [-pi, pi)."""
        Z = np.empty((len(U), self.R, self.d))
        Zn = np.einsum("nkd,kde->nke", U[:, None, self.ni] - self.mu[None], self.Q)[:, self.cl, :]
        Z[:, :, self.fn] = Zn
        if len(self.fp):
            Z[:, :, self.fp] = (U[:, None, self.pi_] + np.pi) % (2 * np.pi) - np.pi
        return Z

    def _phi(self, Z):
        ph, dph = np.empty(Z.shape + (len(self.c),)), np.empty(Z.shape + (len(self.c),))
        x = (Z[..., self.fn, None] - self.c) / self.h
        g = np.exp(-0.5 * x * x) / (self.h * math.sqrt(2 * math.pi))
        ph[..., self.fn, :], dph[..., self.fn, :] = g, -x / self.h * g
        if len(self.fp):
            gp, dgp = 0.0, 0.0
            for m in (-1, 0, 1):
                x = (Z[..., self.fp, None] + 2 * np.pi * m - self.cp) / self.hp
                e = np.exp(-0.5 * x * x) / (self.hp * math.sqrt(2 * math.pi))
                gp, dgp = gp + e, dgp - x / self.hp * e
            ph[..., self.fp, :], dph[..., self.fp, :] = gp, dgp
        return ph, dph

    def _ph_row(self, u):
        """basis values (K, d, NB) of one scaled sample in every cluster frame. The reservoir cache is built row by
        row with this, so a rebuilt cache (resume, new frame) equals an incrementally kept one bit for bit."""
        Z = np.empty((1, self.K, self.d))
        Z[:, :, self.fn] = np.einsum("nkd,kde->nke", u[None, None, self.ni] - self.mu[None], self.Q)
        if len(self.fp):
            Z[:, :, self.fp] = (u[None, None, self.pi_] + np.pi) % (2 * np.pi) - np.pi
        return self._phi(Z)[0][0]

    def _res_ph(self):
        """the reservoir's basis values (n, K, d, NB): cached while the frames stay; rows follow the reservoir."""
        n = len(self.res_u)
        if self._ph is None:
            self._ph = np.empty((self.nres, self.K, self.d, len(self.c)))
            for i in range(n):
                self._ph[i] = self._ph_row(self.res_u[i])
        return self._ph[:n]

    def _zed(self) -> float:
        """Z = mean p over the reservoir (as _density(res_u).mean(), from the cached basis values)."""
        ph = self._res_ph()[:, self.cl]                                    # (n, R, d, NB)
        g = np.maximum(np.einsum("rjb,nrjb->nrj", self.w, ph), 1e-300)
        return float((np.exp(np.log(g).sum(axis=2)) @ self.pi).mean())

    def _density(self, U, grad=False):
        ph, dph = self._phi(self._z(U))
        g = np.maximum(np.einsum("rjb,nrjb->nrj", self.w, ph), 1e-300)
        prod = np.exp(np.log(g).sum(axis=2))
        p = prod @ self.pi
        if not grad:
            return p
        dg = np.einsum("rjb,nrjb->nrj", self.w, dph)
        a = (self.pi * prod)[:, :, None] * dg / g                         # dp/dz (N, R, d)
        dpu = np.zeros((len(U), self.dcv))
        dpu[:, self.ni] = np.einsum("nrj,rdj->nd", a[:, :, self.fn], self.Q[self.cl])
        if len(self.fp):
            dpu[:, self.pi_] = a[:, :, self.fp].sum(axis=1)
        return p, dpu

    def bias_and_derivatives(self, s):
        """V(s) and dV/ds (direct evaluation; the MD side tabulates the same model)."""
        if not self.fitted:
            return 0.0, [0.0] * self.dcv
        u = np.asarray(s, dtype=np.float64)[None, :] / self.scale
        p, dpu = self._density(u, grad=True)
        q = p[0] / self.zed + self.eps
        dv = self.kbt * self.pref / q * dpu[0] / self.zed / self.scale
        return self.kbt * self.pref * math.log(q), [float(x) for x in dv]

    def bias_values(self, x, chunk=4096) -> np.ndarray:
        """V of frames x (n, CVs), vectorised (analysis.opes_dg); bias_and_derivatives frame by frame"""
        U = np.asarray(x, dtype=np.float64).reshape(-1, self.dcv) / self.scale
        if not self.fitted:
            return np.zeros(len(U))
        p = np.concatenate([self._density(U[a:a + chunk]) for a in range(0, len(U), chunk)]) if len(U) else np.zeros(0)
        return self.kbt * self.pref * np.log(p / self.zed + self.eps)

    def _estep(self, U):
        ph, _ = self._phi(self._z(U))
        g = np.maximum(np.einsum("rjb,nrjb->nrj", self.w, ph), 1e-300)
        logl = np.log(g).sum(axis=2) + np.log(self.pi)
        gam = np.exp(logl - logl.max(axis=1, keepdims=True))
        gam /= gam.sum(axis=1, keepdims=True)
        return gam, np.einsum("nrj,rjb,nrjb->nrjb", gam[:, :, None] / g, self.w, ph, optimize=True)

    def _mstep(self) -> None:
        tot = self.A.sum()
        self.pi = self.A / tot + 1e-12
        self.pi /= self.pi.sum()
        self.w = self.B + self.prior * tot
        self.w /= self.w.sum(axis=2, keepdims=True)

    def _rescale(self, lw: float) -> None:
        if self.L is None:
            self.L = lw
        elif lw > self.L:
            f = math.exp(self.L - lw)
            self.W *= f
            self.A *= f
            self.B *= f
            self.L = lw

    def _kmeans(self, U, k=None):
        return kmeans(U, self.K if k is None else k, self.rng)

    def _subspace(self, U, om):
        """W (dz, dn) from the reservoir (design 子空间模式): the slow-subspace bus estimator (sidecar/slow_subspace.py)."""
        if self.sub is not None and self.W_fixed is not None:          # subspace_W given: the same W every frame
            return self.W_fixed.copy()
        if self.ev is None:
            return slow_subspace(U, om, self.dz, self.rng, self.est)
        W = slow_subspace(U, om, self.dz, self.rng, "cdiff")
        e = self.ev.best() if self.freezing else None
        if e is not None:
            w = e["direction"]
            # unit sd over the reservoir as the other rows; a short visit would then lie outside the density basis: keep its
            # shift within 0.8 of the half range (12-22, ala2: a 12 ps visit in 2.3 ns lies 6 sd out)
            W = np.vstack([W[:-1], w / max((U @ w).std() + 1e-12, e["shift"] / (0.4 * (self.c[-1] - self.c[0])))])
            self.ev_used = [e["first"], e["last"], e["peak"]]
        self.W_used = W.copy()
        return W

    def _new_frame(self) -> None:
        self._ph = None                                                   # the frames change: rebuild on next use
        U, lw = self.res_u, self.res_lw
        om = np.exp(lw - lw.max())
        if self.sub is None:
            W = None
            feat = np.hstack([U[:, self.ni], np.cos(U[:, self.pi_]), np.sin(U[:, self.pi_])])
            P = U = U[:, self.ni]                                         # frames: the non-periodic block
        else:                                                             # subspace mode: P = W u (dz)
            U = U[:, self.ni]
            W = self._subspace(U, om)
            P = U @ W.T
            feat = P
        lab, _ = self._kmeans(feat)
        mug = (om[:, None] * U).sum(0) / om.sum()
        Pg = mug if W is None else mug @ W.T
        Cg = np.einsum("n,ni,nj->ij", om, P - Pg, P - Pg) / om.sum()
        for k in range(self.K):
            m = lab == k
            if m.sum() < 2 * max(self.dz, 1):
                Rk = np.linalg.eigh(Cg)[1]
                self.mu[k], self.Q[k] = mug, (Rk if W is None else W.T @ Rk)
                continue
            wk = om[m] / om[m].sum()
            self.mu[k] = (wk[:, None] * U[m]).sum(0)
            D = P[m] - (self.mu[k] if W is None else self.mu[k] @ W.T)
            Rk = np.linalg.eigh(np.einsum("n,ni,nj->ij", wk, D, D))[1]
            self.Q[k] = Rk if W is None else W.T @ Rk
        # batch EM on the reservoir in the new frames, components initialised from their own cluster
        U = self.res_u
        omL = np.exp(lw - self.L)
        ph, _ = self._phi(self._z(U))
        idx = []
        for r in range(self.R):
            pool = np.flatnonzero(lab == self.cl[r])
            idx.append(int(self.rng.choice(pool)) if len(pool) else int(self.rng.integers(len(U))))
        self.w = ph[idx, np.arange(self.R)] + self.prior
        self.w /= self.w.sum(axis=2, keepdims=True)
        self.pi = np.full(self.R, 1.0 / self.R)
        for _ in range(self.em_sweeps):
            gam, rb = self._estep(U)
            self.A = (omL[:, None] * gam).sum(axis=0)
            self.B = np.einsum("n,nrjb->rjb", omL, rb)
            self._mstep()
        f = self.W / omL.sum()
        self.A *= f
        self.B *= f
        self.fitted = True

    def _add_sample(self, u, lw: float) -> None:
        self._rescale(lw)
        om = math.exp(lw - self.L)
        self.W += om
        self.nseen += 1
        if len(self.res_u) < self.nres:                         # reservoir sampling, uniform over time
            self.res_u = np.vstack([self.res_u, u[None]])
            self.res_lw = np.append(self.res_lw, lw)
            if self._ph is not None:
                self._ph[len(self.res_u) - 1] = self._ph_row(u)
        else:
            k = int(self.rng.integers(self.nseen))
            if k < self.nres:
                self.res_u[k], self.res_lw[k] = u, lw
                if self._ph is not None:
                    self._ph[k] = self._ph_row(u)
        if self.fitted:
            gam, rb = self._estep(u[None])
            self.A += om * gam[0]
            self.B += om * rb[0]

    # --------------------------------------------------------------------------------------- method interface
    def on_sample(self, sample: dict) -> None:
        self.on_round([sample])

    def on_round(self, samples, rescale: bool = False) -> None:
        dep = [s for s in samples if s["update"] and not s["initial"]]
        if not dep:
            return
        recs = []
        for smp in dep:   # all biases before the round (as OPES WALKERS_MPI)
            s = np.array([float(smp["cv"][i]) for i in self.idx])
            recs.append((int(smp["step"]), s, self.bias_and_derivatives(s)[0] / self.kbt))
        for _, s, lw in recs:
            self._add_sample(s / self.scale, lw)
            if self.ev is not None and not self.frozen:
                self.ev.add(s / self.scale)
        step = recs[-1][0]
        self.freezing = self.ev is not None and not self.frozen and step >= self.freeze_after
        self.nupd += 1
        if not self.fitted:
            if len(self.res_u) >= 20 * self.K:
                self._new_frame()
        elif not self.frozen and (self.nupd % self.frame_every == 0 or self.freezing):
            self._new_frame()
        else:
            self._mstep()
        if self.fitted:
            if step >= self.freeze_after:
                self.frozen = True
            self.zed = self._zed()

    def prepare(self, step: int) -> dict:
        return {self.bias.name: {"mu": self.mu.copy(), "Q": self.Q.copy(), "pi": self.pi.copy(), "w": self.w.copy(),
                                 "zed": self.zed, "fitted": self.fitted}}

    def summary(self, target: dict) -> dict:
        return {"samples": self.nseen, "updates": self.nupd, "fitted": self.fitted, "frozen": self.frozen,
                "zed": self.zed, **({} if self.ev is None else {"events": self.ev.events, "event_used": self.ev_used})}

    def on_commit(self, msg: dict) -> None:
        pass
