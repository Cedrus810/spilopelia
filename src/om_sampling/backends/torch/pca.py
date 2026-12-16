"""pca_projection in TorchScript (2026-12-16, TODOLIST 1215 H101; spec/cv.py).

value = sum_a (R x_c,a - ref_a) . v_a with R the optimal rotation (uniform weights) of the centred positions onto the
centred reference. The quaternion comes from rmsd.py's no-host-sync Jacobi eigensolver (eig_no_grad, no
torch.linalg.eigh: CUDA Graphs). Unlike the MSD, the projection is not stationary in R, so dR/dx is needed: the
lowest eigenvector is q0 plus PLUMED's value-neutral first-order perturbation term sum_{l>=1} v_l (v_l^T dm q0) /
(lambda_0 - lambda_l) (the same construction as MSDBlock's align != displace branch).
"""
import numpy as np
import torch

from .geometry import mic
from .rmsd import JACOBI_SWEEPS, eig_no_grad, quaternion_matrix, rotation_from_q


class PCABlock(torch.nn.Module):
    def __init__(self, local_idx, reference, vector, whole: bool):
        super().__init__()
        ref = np.asarray(reference, dtype=np.float64)
        self.register_buffer("idx", torch.tensor(np.asarray(local_idx, dtype=np.int64)))
        self.register_buffer("ref", torch.tensor(ref - ref.mean(0)))
        self.register_buffer("vec", torch.tensor(np.asarray(vector, dtype=np.float64)))
        self.whole = whole
        self.sweeps = JACOBI_SWEEPS

    def forward(self, x_all: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        x = x_all.index_select(0, self.idx).to(torch.float64)
        if self.whole:
            d = mic(x[1:] - x[:-1], box.to(torch.float64))
            x = torch.cat([x[:1], x[:1] + torch.cumsum(d, 0)], 0)
        xc = x - x.mean(0, keepdim=True)
        m = quaternion_matrix(torch.einsum("ai,aj->ij", xc, self.ref).unsqueeze(0))
        md, w, v = eig_no_grad(m, self.sweeps)
        q0 = v[:, :, 0]
        coef = torch.einsum("fil,fij,fj->fl", v, m - md, q0)
        gap = w[:, :1] - w
        keep = torch.arange(4, device=w.device).unsqueeze(0) > 0
        coef = torch.where(keep, coef / torch.where(keep, gap, torch.ones_like(gap)), torch.zeros_like(coef))
        q = q0 + torch.einsum("fil,fl->fi", v, coef)
        rot = rotation_from_q(q)[0]                  # brings the reference onto the positions: x_c ~ rot ref
        d = xc @ rot - self.ref                      # rows rot^T x_c,a - ref_a
        return (d * self.vec).sum()
