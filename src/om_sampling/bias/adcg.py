"""Determinant repulsion between replicas (ADCG; ROADMAP v2 section 6, toy experiments/2026-12-08_adcg; 2026-12-22). numpy only.

K replicas with features z_i (d values each) and strengths 0 <= c_i < 1:
    M_ij = delta_ij + (1 - delta_ij) c_i c_j k(z_i, z_j),    U = -alpha kT ln det M
    k = exp(-sum_n e_n),  e_n = (dz_n)^2 / (2 l_n^2), along an angle (1 - cos dz_n) / l_n^2
M = diag(1 - c^2) + C K C is positive definite because k is a positive semidefinite kernel (Schur), so U is finite and
0 <= U <= -alpha kT sum_i ln(1 - c_i^2). A replica with c = 0 neither feels nor exerts a force: it stays Boltzmann.
"""
from __future__ import annotations

import numpy as np


def kernel(Z, length, period):
    """(k (K, K), dk_ij / dz_i (K, K, d)); period per feature: 0 or 2 pi"""
    Z = np.asarray(Z, dtype=np.float64)
    d = Z[:, None, :] - Z[None, :, :]
    per, l2 = np.asarray(period) > 0, np.asarray(length, dtype=np.float64) ** 2
    e = np.where(per, 1.0 - np.cos(d), 0.5 * d * d) / l2
    k = np.exp(-e.sum(-1))
    return k, -k[..., None] * np.where(per, np.sin(d), d) / l2


def log_det(Z, c, length, period) -> float:
    k, _ = kernel(Z, length, period)
    M = np.outer(c, c) * k
    np.fill_diagonal(M, 1.0)
    return float(np.linalg.slogdet(M)[1])


def log_det_gradient(Z, c, length, period):
    """(ln det M, d ln det M / dz (K, d))"""
    k, dk = kernel(Z, length, period)
    cc = np.outer(c, c)
    M = cc * k
    np.fill_diagonal(M, 1.0)
    A = np.linalg.inv(M) * cc
    np.fill_diagonal(A, 0.0)
    return float(np.linalg.slogdet(M)[1]), 2.0 * np.einsum("ij,ijn->in", A, dk)
