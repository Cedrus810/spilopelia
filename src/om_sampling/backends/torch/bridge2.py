"""Two-water bridge in TorchScript (spec/cv.py bridge2; 2026-12-22, plan 12-16 ticket T142).

N = sum_{k != l in K} u_k W(r_kl) v_l,  u_k = sum_{a in A} S(r_ak),  v_l = sum_{b in B} S(r_lb): chains A - k - l - B over two
different bridging atoms. S and W are the pair-CV quintic smoothstep in r^2 (1 up to r_on, 0 from r_off; contract §1.1),
so only atoms within r_off of A (of B) contribute. The K x (A + B) distances are computed for all of K; the K x K part
only for the max_waters atoms with the largest u and the largest v (torch.topk, fixed shapes, no host sync). That is
exact as long as at most max_waters atoms have u > 0 and at most max_waters have v > 0; if not, the value and its
gradient are NaN, never a truncated sum.
"""
import numpy as np
import torch

from .geometry import mic


class Bridge2Block(torch.nn.Module):
    """One bridge2 CV over local atom indices into CVSet's gathered atoms."""

    def __init__(self, a_local, b_local, k_local, r_on: float, r_off: float, rw_on: float, rw_off: float, max_waters: int,
                 pbc: bool):
        super().__init__()
        a, b, k = (np.asarray(v, dtype=np.int64) for v in (a_local, b_local, k_local))
        self.register_buffer("a", torch.tensor(a))
        self.register_buffer("b", torch.tensor(b))
        self.register_buffer("k", torch.tensor(k))
        self.register_buffer("use_a", torch.tensor(k[:, None] != a[None, :]))      # an atom of K that is also in A / B
        self.register_buffer("use_b", torch.tensor(k[:, None] != b[None, :]))
        self.on2, self.inv = float(r_on) ** 2, 1.0 / (float(r_off) ** 2 - float(r_on) ** 2)
        self.won2, self.winv = float(rw_on) ** 2, 1.0 / (float(rw_off) ** 2 - float(rw_on) ** 2)
        self.m = min(int(max_waters), len(k))
        self.pbc = pbc

    def switch(self, p: torch.Tensor, q: torch.Tensor, on2: float, inv: float, box: torch.Tensor) -> torch.Tensor:
        d = q.unsqueeze(0) - p.unsqueeze(1)                               # (P, Q, 3)
        if self.pbc:
            d = mic(d.reshape(-1, 3), box).reshape(p.shape[0], q.shape[0], 3)
        t = torch.clamp(((d * d).sum(-1) - on2) * inv, 0.0, 1.0)
        return 1.0 - t * t * t * (10.0 + t * (-15.0 + 6.0 * t))

    def forward(self, x: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        w = x.index_select(0, self.k)
        sa = self.switch(w, x.index_select(0, self.a), self.on2, self.inv, box)
        sb = self.switch(w, x.index_select(0, self.b), self.on2, self.inv, box)
        u = torch.where(self.use_a, sa, torch.zeros_like(sa)).sum(1)
        v = torch.where(self.use_b, sb, torch.zeros_like(sb)).sum(1)
        with torch.no_grad():
            iu = torch.topk(u, self.m)[1]
            iv = torch.topk(v, self.m)[1]
            full = ((u > 0).sum() > self.m) | ((v > 0).sum() > self.m)
            bad = torch.where(full, torch.full_like(u[0], float("nan")), torch.zeros_like(u[0]))
        ww = self.switch(w.index_select(0, iu), w.index_select(0, iv), self.won2, self.winv, box)
        ww = torch.where(iu.unsqueeze(1) != iv.unsqueeze(0), ww, torch.zeros_like(ww))
        n = (u.index_select(0, iu).unsqueeze(1) * ww * v.index_select(0, iv).unsqueeze(0)).sum()
        # bad is 0 or NaN; on the coordinates, because clamp and where turn a NaN gradient into 0 on their flat parts and
        # the MD would go on without the bias
        return n + bad * w.sum()
