"""PLUMED RMSD / PATHMSD in TorchScript (docs/rmsd_path.md).

One MSDBlock = one atom list with F reference frames (an rmsd CV: F = 1; a path: its frames). forward returns the F mean
squared displacements in float64. No torch.linalg.eigh: it invalidates CUDA-graph capture inside TorchForce
(experiments/2026-10-19_rmsd_path/s0.log); the 4x4 quaternion eigenproblem is solved with fixed shapes and no host
sync: for align = displace weights only the lowest eigenvector is needed (repeated squaring, lowest_eigvec4; 2026-10-31,
~1200 Jacobi kernels per call made RMSD +2.6 ms/step on DHFR, experiments/2026-10-30_openmm_plumed); otherwise a fixed
number of cyclic Jacobi sweeps gives all four eigenpairs.

Gradient stops use torch.no_grad(), never .detach(): openmm-torch applies torch.jit.freeze to every TorchForce module,
and freezing strips .detach() (the gradient then leaks; through the converged Jacobi iterations it becomes NaN on
CUDA), while no_grad survives (experiments/2026-10-19_rmsd_path/s1.log).
"""
from typing import List, Tuple

import numpy as np
import torch

from .geometry import mic

JACOBI_SWEEPS = 10   # see experiments/2026-10-19_rmsd_path: off-diagonal residual vs sweeps
SQUARINGS = 30       # lowest_eigvec4: gap ratio r converges as r^(2^30); not converged only if 1 - r < ~1e-8


@torch.jit.script
def jacobi_eigh4(a: torch.Tensor, sweeps: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batched symmetric 4x4 eigen-decomposition by cyclic Jacobi rotations (Numerical Recipes convention).
    a: (B, 4, 4). Returns eigenvalues (B, 4) ascending and eigenvectors (B, 4, 4) as columns."""
    b = a.shape[0]
    eye = torch.eye(4, dtype=a.dtype, device=a.device).unsqueeze(0).expand(b, 4, 4)
    v = eye.clone()
    pairs: List[Tuple[int, int]] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    for _ in range(sweeps):
        for pq in pairs:
            p, q = pq
            apq = a[:, p, q]
            nz = apq != 0.0
            theta = (a[:, q, q] - a[:, p, p]) / (2.0 * torch.where(nz, apq, torch.ones_like(apq)))
            sgn = torch.where(theta >= 0.0, torch.ones_like(theta), -torch.ones_like(theta))
            t = sgn / (theta.abs() + torch.sqrt(theta * theta + 1.0))
            t = torch.where(nz, t, torch.zeros_like(t))
            c = 1.0 / torch.sqrt(t * t + 1.0)
            s = t * c
            j = eye.clone()
            j[:, p, p] = c
            j[:, q, q] = c
            j[:, p, q] = s
            j[:, q, p] = -s
            a = j.transpose(1, 2) @ a @ j
            v = v @ j
    w = torch.diagonal(a, dim1=1, dim2=2)
    order = torch.argsort(w, dim=1)
    w = torch.gather(w, 1, order)
    v = torch.gather(v, 2, order.unsqueeze(1).expand(b, 4, 4))
    return w, v


@torch.jit.script
def _lowest_eigvec4(m: torch.Tensor, squarings: int) -> torch.Tensor:
    s = torch.sqrt((m * m).sum((1, 2)))
    eye = torch.eye(4, dtype=m.dtype, device=m.device).unsqueeze(0)
    b = s.view(-1, 1, 1) * eye - m
    for _ in range(squarings):
        b = b @ b
        b = b / torch.diagonal(b, dim1=1, dim2=2).sum(1).view(-1, 1, 1)
    d = torch.diagonal(b, dim1=1, dim2=2)
    j = torch.argmax(d, dim=1)
    col = torch.gather(b, 2, j.view(-1, 1, 1).expand(b.shape[0], 4, 1)).squeeze(2)
    return col / torch.sqrt(torch.gather(d, 1, j.view(-1, 1)))


@torch.jit.script
def lowest_eigvec4(m: torch.Tensor, squarings: int) -> torch.Tensor:
    """Eigenvector (B, 4) of the lowest eigenvalue of symmetric m (B, 4, 4), without autograd history, by repeated
    squaring of B = s I - m, s = ||m||_F >= every |lambda| (B is PSD, its top eigenvector = m's lowest): after k
    squarings B^(2^k) / trace -> v v^T (error ~ ((s - l1) / (s - l0))^(2^k)); v = the column with the largest diagonal,
    normalised. ~5 kernels per squaring instead of ~20 per Jacobi rotation (60 rotations); fixed shapes, no host sync.
    Sign of v is arbitrary (the rotation is quadratic in q). Only for w' = w (no eigenvalue gaps needed).
    Same structure as eig_no_grad (no_grad + clone around a separately scripted solver). This does NOT remove a known
    limitation (contract §1.2, 2026-11-01): inlined in a scripted MSDBlock, after calls with grad-requiring positions,
    a plain call outside torch.no_grad() returns requires_grad=True (optimizing graph executor;
    experiments/2026-11-01_perf_S0/repro_requires_grad_leak.py). Call plain evaluations under torch.no_grad()."""
    with torch.no_grad():
        md = m.clone()
        v = _lowest_eigvec4(md, squarings)
    return v


@torch.jit.script
def eig_no_grad(m: torch.Tensor, sweeps: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(copy of m, eigenvalues, eigenvectors), all without autograd history. torch.no_grad, not .detach(): see the
    module docstring. (A no_grad block inline in MSDBlock.forward trips a TorchScript internal assert.)"""
    with torch.no_grad():
        md = m.clone()
        w, v = jacobi_eigh4(md, sweeps)
    return md, w, v


@torch.jit.script
def quaternion_matrix(r: torch.Tensor) -> torch.Tensor:
    """PLUMED's 4x4 matrix m (tools/RMSD.cpp optimalAlignment) from rr01 = sum_i w'_i (x_i - c) (x) y_i, r: (F, 3, 3)."""
    f = r.shape[0]
    m = torch.zeros((f, 4, 4), dtype=r.dtype, device=r.device)
    m[:, 0, 0] = 2.0 * (-r[:, 0, 0] - r[:, 1, 1] - r[:, 2, 2])
    m[:, 1, 1] = 2.0 * (-r[:, 0, 0] + r[:, 1, 1] + r[:, 2, 2])
    m[:, 2, 2] = 2.0 * (r[:, 0, 0] - r[:, 1, 1] + r[:, 2, 2])
    m[:, 3, 3] = 2.0 * (r[:, 0, 0] + r[:, 1, 1] - r[:, 2, 2])
    m[:, 0, 1] = 2.0 * (-r[:, 1, 2] + r[:, 2, 1])
    m[:, 0, 2] = 2.0 * (r[:, 0, 2] - r[:, 2, 0])
    m[:, 0, 3] = 2.0 * (-r[:, 0, 1] + r[:, 1, 0])
    m[:, 1, 2] = 2.0 * (-r[:, 0, 1] - r[:, 1, 0])
    m[:, 1, 3] = 2.0 * (-r[:, 0, 2] - r[:, 2, 0])
    m[:, 2, 3] = 2.0 * (-r[:, 1, 2] - r[:, 2, 1])
    return m + torch.triu(m, 1).transpose(1, 2)


@torch.jit.script
def rotation_from_q(q: torch.Tensor) -> torch.Tensor:
    """PLUMED's rotation (brings the reference onto the positions) from quaternions q (F, 4)."""
    q0, q1, q2, q3 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r = torch.stack([
        q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2.0 * (q0 * q3 + q1 * q2), 2.0 * (-q0 * q2 + q1 * q3),
        2.0 * (-q0 * q3 + q1 * q2), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2.0 * (q0 * q1 + q2 * q3),
        2.0 * (q0 * q2 + q1 * q3), 2.0 * (-q0 * q1 + q2 * q3), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3], dim=1)
    return r.reshape(-1, 3, 3)


def _norm_w(w) -> np.ndarray:
    """PLUMED RMSD::setAlign / setDisplace normalisation (sum 1; uniform if the sum is <= epsilon)."""
    w = np.asarray(w, dtype=np.float64)
    return w / w.sum() if w.sum() > np.finfo(np.float64).eps else np.full(len(w), 1.0 / len(w))


@torch.jit.script
def segment_msd(x: torch.Tensor, ref: torch.Tensor, optimal: bool, squarings: int) -> torch.Tensor:
    """MSD of S conformations x (S, A, 3, already made whole / strand-shifted by the caller) against one centred
    reference ref (A, 3), PLUMED RMSD semantics with uniform align = displace weights; returns (S,) in float64.
    One value per secondary-structure segment (backends/torch/secondary.py)."""
    xc = x - x.mean(1, keepdim=True)
    if not optimal:
        dd = xc - ref
        return (dd * dd).sum(-1).mean(1)
    rr01 = torch.einsum("sai,aj->sij", xc, ref)
    m = quaternion_matrix(rr01)
    q = lowest_eigvec4(m, squarings)   # uniform align = displace: rotation frozen (Hellmann-Feynman, as MSDBlock)
    rot = rotation_from_q(q)
    dd = xc - torch.einsum("sij,aj->sai", rot, ref)
    return (dd * dd).sum(-1).mean(1)


class MSDBlock(torch.nn.Module):
    """F frames over one atom list (local indices into CVSet's gathered atoms)."""

    def __init__(self, local_idx, frames, align, displace, optimal: bool, whole: bool):
        super().__init__()
        wa = np.array([_norm_w(a) for a in align])
        wd = np.array([_norm_w(d) for d in displace])
        ref = np.array(frames, dtype=np.float64)
        ref = ref - np.einsum("fa,fai->fi", wa, ref)[:, None, :]       # stored centred with the align weights
        self.register_buffer("idx", torch.tensor(np.asarray(local_idx, dtype=np.int64)))
        self.register_buffer("ref", torch.tensor(ref))
        self.register_buffer("wa", torch.tensor(wa))
        self.register_buffer("wd", torch.tensor(wd))
        eq = np.array([np.array_equal(a, d) for a, d in zip(wa, wd)])
        self.register_buffer("al_eq_dis", torch.tensor(eq).unsqueeze(1))
        self.any_neq = bool(not eq.all())
        self.optimal = optimal
        self.whole = whole
        self.n_frames = len(frames)
        self.sweeps = JACOBI_SWEEPS
        self.squarings = SQUARINGS

    def forward(self, x_all: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        x = x_all.index_select(0, self.idx).to(torch.float64)
        if self.whole:  # PLUMED makeWhole: chain in the given order
            d = mic(x[1:] - x[:-1], box.to(torch.float64))
            x = torch.cat([x[:1], x[:1] + torch.cumsum(d, 0)], 0)
        c = self.wa @ x                                             # (F, 3) align-weighted centres
        xc = x.unsqueeze(0) - c.unsqueeze(1)                        # (F, A, 3)
        if not self.optimal:
            dd = xc - self.ref
            return (self.wd * (dd * dd).sum(-1)).sum(-1)
        rr01 = torch.einsum("fa,fai,faj->fij", self.wa, xc, self.ref)
        m = quaternion_matrix(rr01)
        if not self.any_neq:
            # w' = w: rotation frozen (Hellmann-Feynman; d MSD / d R = 0 at the optimum, PLUMED alEqDis); only the
            # lowest eigenvector is needed
            q = lowest_eigvec4(m, self.squarings)
        else:
            md, w, v = eig_no_grad(m, self.sweeps)   # not .detach(): torch.jit.freeze (openmm-torch) strips it
            q0 = v[:, :, 0]
            # w' != w: PLUMED's first-order perturbation of the lowest eigenvector, as a value-neutral term whose
            # derivative is sum_{l>=1} v_l (v_l^T dm q0) / (lambda_0 - lambda_l)
            coef = torch.einsum("fil,fij,fj->fl", v, m - md, q0)
            gap = w[:, :1] - w
            keep = torch.arange(4, device=w.device).unsqueeze(0) > 0
            coef = torch.where(keep, coef / torch.where(keep, gap, torch.ones_like(gap)), torch.zeros_like(coef))
            qp = q0 + torch.einsum("fil,fl->fi", v, coef)
            q = torch.where(self.al_eq_dis, q0, qp)
        rot = rotation_from_q(q)
        dd = xc - torch.einsum("fij,faj->fai", rot, self.ref)
        return (self.wd * (dd * dd).sum(-1)).sum(-1)
