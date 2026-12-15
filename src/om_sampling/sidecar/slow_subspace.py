"""Slow-subspace bus (2026-12-10, user "慢子空间总线、 可以做哦"; idea from the 12-08 toy round: ADCG kernels, low-rank
OPES frames and WE bins all need the same low-dimensional slow subspace, so one component estimates it).

Estimator (the one lowrank_opes subspace mode has used since 12-09, moved here unchanged): readouts standardized over
the samples, weighted PCA, k-means (dz + 1 clusters) centre differences; QR of [differences, PCs] -> the first dz
directions; each projection scaled to unit sd over the samples. The centre differences carry the slow directions once
two states have been visited; PCA only fills the remaining columns.

kmeans / slow_subspace are the functions lowrank_opes calls (same RNG draws, so its replays and resumes are bit for
bit as before). SlowSubspace is the online form for other consumers: a reservoir of readout samples (uniform over
time), a refit every `refit_every` added samples until `freeze_after` samples, then frozen; state() / load() resume it
bit for bit.
"""
from __future__ import annotations

import numpy as np


def kmeans(U, K, rng, iters=30):
    """k-means++ seeding then `iters` Lloyd steps; returns (labels, centres)."""
    n = len(U)
    cen = [U[rng.integers(n)]]
    for _ in range(1, K):
        d2 = np.min(((U[:, None, :] - np.array(cen)[None]) ** 2).sum(-1), axis=1)
        cen.append(U[rng.choice(n, p=d2 / d2.sum())] if d2.sum() > 0 else U[rng.integers(n)])
    cen = np.array(cen)
    for _ in range(iters):
        lab = np.argmin(((U[:, None, :] - cen[None]) ** 2).sum(-1), axis=1)
        cen = np.array([U[lab == k].mean(axis=0) if np.any(lab == k) else cen[k] for k in range(K)])
    return lab, cen


def slow_subspace(U, om, dz, rng, estimator="cdiff"):
    """W (dz, n) from samples U (N, n) with weights om (N,): projection P = U @ W.T, unit sd per column over U.
    estimator "cdiff" (lowrank_opes since 12-09): QR of the standardized centre differences, mapped back as W = V.T / sd.
    That map gives W ~ c / sd^2 for a centre difference c, so readouts that carry more of the split (larger sd) are
    weighted down (12-10: two states 2 nm apart in 12 rotated dims, overlap 0.72). "lda": the same k-means clusters,
    directions = generalized eigenvectors of (between, within) cluster covariance in standardized readouts (Fisher LDA,
    whitens the within-state noise); remaining columns (rank of between < dz) from the PCs as before."""
    mu0, sd = U.mean(0), U.std(0) + 1e-12
    X = (U - mu0) / sd
    omn = om / om.sum()
    D = X - (omn[:, None] * X).sum(0)
    pcs = np.linalg.eigh(np.einsum("n,ni,nj->ij", omn, D, D))[1][:, ::-1]
    lab, cen = kmeans(X, dz + 1, rng)
    if estimator == "cdiff":
        V = np.linalg.qr(np.hstack([(cen[1:] - cen[0]).T, pcs[:, :dz]]))[0][:, :dz]
        W = V.T / sd
    elif estimator == "lda":
        n = X.shape[1]
        xm = (omn[:, None] * X).sum(0)
        Sw, Sb = np.zeros((n, n)), np.zeros((n, n))
        for k in range(dz + 1):
            m = lab == k
            if not m.any():
                continue
            wk = omn[m].sum()
            ck = (omn[m, None] * X[m]).sum(0) / wk
            E = X[m] - ck
            Sw += np.einsum("n,ni,nj->ij", omn[m], E, E)
            Sb += wk * np.outer(ck - xm, ck - xm)
        Sw += 1e-9 * np.trace(Sw) / n * np.eye(n)            # conditioning only (constant readouts)
        Lc = np.linalg.cholesky(Sw)
        Li = np.linalg.inv(Lc)
        ev, Y = np.linalg.eigh(Li @ Sb @ Li.T)
        V = Li.T @ Y[:, ::-1]                                 # Sb v = lam Sw v, descending
        r = int((ev > 1e-12 * max(ev.max(), 1e-300)).sum())
        V = np.hstack([V[:, :min(r, dz)], pcs[:, :dz]])[:, :dz]
        W = V.T / sd
    else:
        raise ValueError(f"slow_subspace: estimator {estimator!r} must be 'cdiff' or 'lda'")
    return W / (((U - mu0) @ W.T).std(0) + 1e-12)[:, None]


class SlowSubspace:
    """Online slow subspace over n readouts. add(F, lw) streams samples (rows of F; lw = log weights, default 0);
    W refits every refit_every samples (first fit at refit_every) until freeze_after samples (None: never freezes).
    project(F) = (F - mu0) @ W.T; jacobian() = W (dz, n). Before the first fit W = None.
    within_scale (None: off, unit total sd per projection as before): after every refit each projection is rescaled to a
    within-state sd of within_scale, states = k-means (2 clusters) on the projected reservoir, pooled within-cluster sd
    per direction (2026-12-15, experiments/2026-12-15_bus_dz_scale: with unit total sd a fast second direction is as
    wide as the slow one and absorbs a distance kernel; ADCG dz 2 went from 3-5 to 5-16 crossings per replica). Rows of
    W are scaled only: span and overlap() unchanged."""

    def __init__(self, n, dz, reservoir=4000, refit_every=1000, freeze_after=None, seed=0, estimator="cdiff",
                 within_scale=None):
        if not 1 <= dz < n:
            raise ValueError(f"SlowSubspace: dz {dz} must be in [1, n = {n})")
        self.n, self.dz, self.nres = int(n), int(dz), int(reservoir)
        self.estimator = estimator
        self.within_scale = None if within_scale is None else float(within_scale)
        self.refit_every = int(refit_every)
        self.freeze_after = None if freeze_after is None else int(freeze_after)
        self.rng = np.random.default_rng(seed)
        self.res = np.zeros((0, self.n))
        self.res_lw = np.zeros(0)
        self.nseen, self.nfit, self.frozen = 0, 0, False
        self.W, self.mu0 = None, np.zeros(self.n)

    def add(self, F, lw=None) -> bool:
        """stream rows; returns True when W changed during this call."""
        F = np.atleast_2d(np.asarray(F, dtype=np.float64))
        lw = np.zeros(len(F)) if lw is None else np.broadcast_to(np.asarray(lw, dtype=np.float64), (len(F),))
        changed = False
        for f, l in zip(F, lw):
            self.nseen += 1
            if len(self.res) < self.nres:
                self.res = np.vstack([self.res, f[None]])
                self.res_lw = np.append(self.res_lw, l)
            else:
                j = int(self.rng.integers(self.nseen))
                if j < self.nres:
                    self.res[j], self.res_lw[j] = f, l
            if not self.frozen and self.nseen % self.refit_every == 0:
                self.refit()
                changed = True
                if self.freeze_after is not None and self.nseen >= self.freeze_after:
                    self.frozen = True
        return changed

    def refit(self) -> None:
        om = np.exp(self.res_lw - self.res_lw.max())
        self.W = slow_subspace(self.res, om, self.dz, self.rng, self.estimator)
        self.mu0 = self.res.mean(0)
        if self.within_scale is not None:
            P = (self.res - self.mu0) @ self.W.T
            lab, cen = kmeans(P, 2, self.rng)
            sw = np.sqrt(((P - cen[lab]) ** 2).mean(0)) + 1e-12
            self.W = self.W * (self.within_scale / sw)[:, None]
        self.nfit += 1

    def project(self, F):
        return (np.asarray(F, dtype=np.float64) - self.mu0) @ self.W.T

    def jacobian(self):
        return self.W

    def overlap(self, B):
        """subspace overlap with the column space of B (n, m): mean squared cosine of the principal angles."""
        Qa = np.linalg.qr(self.W.T)[0]
        Qb = np.linalg.qr(np.asarray(B, dtype=np.float64))[0]
        s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
        return float((s ** 2).sum() / min(Qa.shape[1], Qb.shape[1]))

    def state(self) -> dict:
        return {"res": self.res.copy(), "res_lw": self.res_lw.copy(), "nseen": self.nseen, "nfit": self.nfit,
                "frozen": self.frozen, "W": None if self.W is None else self.W.copy(), "mu0": self.mu0.copy(),
                "rng": self.rng.bit_generator.state}

    def load(self, st: dict) -> None:
        self.res = np.array(st["res"], dtype=np.float64).reshape(-1, self.n)
        self.res_lw = np.array(st["res_lw"], dtype=np.float64)
        self.nseen, self.nfit, self.frozen = int(st["nseen"]), int(st["nfit"]), bool(st["frozen"])
        self.W = None if st["W"] is None else np.array(st["W"], dtype=np.float64).reshape(self.dz, self.n)
        self.mu0 = np.array(st["mu0"], dtype=np.float64)
        self.rng.bit_generator.state = st["rng"]
