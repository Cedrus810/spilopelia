"""Graph and permutation-invariant descriptors in TorchScript (spec/cv.py graph_heat_trace / graph_fiedler / piv;
2026-12-22, plan 12-16 T144). No torch.linalg.eigh (it syncs the host and breaks CUDA-graph capture).

Nodes = points (atoms or group centres), edges A_ij = S(r_ij) (quintic smoothstep in r^2, contract §1.1), L = D - A, not the
normalised Laplacian: with L an isolated node is its own component and lambda_2 goes to 0 smoothly as the last link
breaks; the normalised form gives a pair of nodes the eigenvalues 0 and 2 however weak their link is.
heat trace  Phi = Tr exp(-t L) (scaling and squaring): between the number of components (t large) and the number of nodes
            (t = 0). d Phi / d L = -t exp(-t L), so the gradient needs no pass back through the squarings and is smooth at
            degenerate eigenvalues.
fiedler     lambda_2 as the Rayleigh quotient of the leading vector of (1 - L / c)^(2^SQUARINGS) off the constant vector.
            Its gradient jumps where lambda_2 = lambda_3: a readout only.
piv         over the pair values S(r_ab), a in A, b in B: `power` q -> sum S^q (smooth); `rank` k -> the k-th largest S
            (its gradient jumps where two pairs swap order: a readout only).
"""
import math
from typing import List

import numpy as np
import torch

from .geometry import mic

SQUARINGS = 24


class GraphBlock(torch.nn.Module):
    def __init__(self, nodes: List[List[int]], r_on: float, r_off: float, t: float, fiedler: bool, pbc: bool):
        super().__init__()
        self.register_buffer("first", torch.tensor([g[0] for g in nodes], dtype=torch.int64))
        self.register_buffer("e_atom", torch.tensor([a for g in nodes for a in g], dtype=torch.int64))
        self.register_buffer("e_first", torch.tensor([g[0] for g in nodes for _ in g], dtype=torch.int64))
        self.register_buffer("e_node", torch.tensor([i for i, g in enumerate(nodes) for _ in g], dtype=torch.int64))
        self.register_buffer("e_w", torch.tensor([1.0 / len(g) for g in nodes for _ in g], dtype=torch.float64))
        self.groups = any(len(g) > 1 for g in nodes)
        n = len(nodes)
        self.n = n
        self.register_buffer("eye", torch.eye(n, dtype=torch.float64))
        self.on2, self.inv = float(r_on) ** 2, 1.0 / (float(r_off) ** 2 - float(r_on) ** 2)
        self.t, self.fiedler, self.pbc = float(t), fiedler, pbc
        self.bound = 2.0 * max(1, n - 1)                              # every eigenvalue of L <= 2 max degree <= 2 (n - 1)
        # exp: ||t L / 2^k|| <= 1/8, Taylor to order 10: remainder < 1e-17
        self.k = max(0, int(math.ceil(math.log2(max(self.t * self.bound, 1e-300) * 8.0)))) if not fiedler else SQUARINGS

    def laplacian(self, x: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        p = x.index_select(0, self.first)
        if self.groups:
            d = x.index_select(0, self.e_atom) - x.index_select(0, self.e_first)
            d = (mic(d, box) if self.pbc else d) * self.e_w.to(x.dtype).unsqueeze(1)
            p = p + torch.zeros_like(p).index_add(0, self.e_node, d)
        d = (p.unsqueeze(0) - p.unsqueeze(1)).reshape(-1, 3)
        d = mic(d, box) if self.pbc else d
        r2 = (d * d).sum(-1).reshape(self.n, self.n)
        s = torch.clamp((r2 - self.on2) * self.inv, 0.0, 1.0)
        a = (1.0 - s * s * s * (10.0 + s * (-15.0 + 6.0 * s))) * (1.0 - self.eye.to(x.dtype))
        return torch.diag_embed(a.sum(1)) - a

    def forward(self, x: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        L = self.laplacian(x, box)
        with torch.no_grad():
            one = self.eye                                                 # double: 2^k multiplies the rounding of e
            L0 = L.clone().to(torch.float64)                               # a copy: .to alone returns L itself, and L - L has no gradient
            if self.fiedler:
                proj = one - 1.0 / float(self.n)
                m = proj @ (one - L0 / self.bound) @ proj
                for _ in range(self.k):
                    m = m @ m
                    m = m / torch.clamp(torch.sqrt((m * m).sum()), min=1e-300)
                j = torch.argmax(torch.diagonal(m)).reshape(1)                      # a column that is not ~ 0
                v = m.index_select(1, j)
                v = v / torch.sqrt((v * v).sum())
                G = v @ v.t()
                val = (G * L0).sum()
            else:
                b = L0 * (-self.t / float(2 ** self.k))
                e = one + b / 10.0
                for q in range(9, 0, -1):
                    e = one + (b @ e) / float(q)
                for _ in range(self.k):
                    e = e @ e
                val = torch.diagonal(e).sum()
                G = -self.t * e
        return val.to(L.dtype) + (G.to(L.dtype) * (L - L0.to(L.dtype))).sum()                             # value val, gradient G : dL / dx


class PIVBlock(torch.nn.Module):
    def __init__(self, a_local, b_local, r_on: float, r_off: float, power: int, rank: int, pbc: bool):
        super().__init__()
        pairs = sorted({(min(i, j), max(i, j)) for i in a_local for j in b_local if i != j})
        self.register_buffer("i", torch.tensor([p[0] for p in pairs], dtype=torch.int64))
        self.register_buffer("j", torch.tensor([p[1] for p in pairs], dtype=torch.int64))
        self.on2, self.inv = float(r_on) ** 2, 1.0 / (float(r_off) ** 2 - float(r_on) ** 2)
        self.power, self.rank, self.pbc = int(power), int(rank), pbc

    def forward(self, x: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        d = x.index_select(0, self.j) - x.index_select(0, self.i)
        d = mic(d, box) if self.pbc else d
        t = torch.clamp(((d * d).sum(-1) - self.on2) * self.inv, 0.0, 1.0)
        s = 1.0 - t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
        if self.rank > 0:
            return torch.topk(s, self.rank)[0][self.rank - 1]
        out = s
        for _ in range(self.power - 1):
            out = out * s
        return out.sum()
