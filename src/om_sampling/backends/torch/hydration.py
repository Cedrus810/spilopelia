"""Pocket hydration number in TorchScript (docs/cv_hydration.md, contract §1.4).

N = sum_i [1 - prod_j q(r_ij)] over solvent atoms i and solute atoms j, q = 1 - S, S = 1 for r <= r_on, 0 for
r >= r_off, the pair-CV quintic smoothstep in r^2 between (contract §1.1); q = t^3 (10 - 15 t + 6 t^2).
The product is exp(sum_j log q) with q floored at Q_FLOOR: torch.prod's backward reads a zero count back to the host
(a sync that breaks CUDA-graph capture). A floored q stands for a q below 1e-30, whose derivative 30 t^2 (1 - t)^2 is
below ~1e-19 there, so the floor changes N and its gradient by less than that per solvent atom.
Every solvent x solute pair is evaluated on every call (fixed shapes, O(W L)); no neighbour list (contract §1.1).
"""
import numpy as np
import torch

from .geometry import mic

Q_FLOOR = 1e-30


class HydrationBlock(torch.nn.Module):
    """One hydration CV over local atom indices into CVSet's gathered atoms."""

    def __init__(self, solvent_local, solute_local, r_on: float, r_off: float, pbc: bool):
        super().__init__()
        self.register_buffer("solvent", torch.tensor(np.asarray(solvent_local, dtype=np.int64)))
        self.register_buffer("solute", torch.tensor(np.asarray(solute_local, dtype=np.int64)))
        self.on2 = float(r_on) ** 2
        self.inv_width = 1.0 / (float(r_off) ** 2 - float(r_on) ** 2)
        self.q_floor = Q_FLOOR
        self.pbc = pbc

    def forward(self, x: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        w = x.index_select(0, self.solvent)
        s = x.index_select(0, self.solute)
        d = s.unsqueeze(0) - w.unsqueeze(1)                               # (W, L, 3)
        if self.pbc:
            d = mic(d.reshape(-1, 3), box).reshape(w.shape[0], s.shape[0], 3)
        t = torch.clamp(((d * d).sum(-1) - self.on2) * self.inv_width, 0.0, 1.0)
        q = t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
        empty = torch.exp(torch.log(torch.clamp(q, min=self.q_floor)).sum(1))  # prod_j q_ij: solvent atom i outside
        return (1.0 - empty).sum()
