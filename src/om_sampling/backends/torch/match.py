"""site_match and sprint in TorchScript (spec/cv.py; 2026-12-23). No torch.linalg.eigh / solve (they sync the host and break
CUDA-graph capture): matrix products only. Both solve their inner problem without gradient and then take ONE differentiable
Newton / perturbation step from the solution. At the solution that step changes nothing, and its derivative is the implicit one,
so the force needs no pass back through the iterations.
TorchScript merges equal subexpressions across the edge of a no_grad block: what was computed inside (without gradient) is then
used outside too and that part of the force is silently lost (seen here on p.unsqueeze(1); eager mode is right). So whatever a
no_grad block shares with the code after it goes in as a copy.

site_match: sites i = 1..M, movable atoms j, K_ij = strength S(r_ij). The entropic matching in which a site and an atom each
take at most one partner has the weights p_ij = a_i K_ij b_j with a_i (1 + sum_j K_ij b_j) = 1 and b_j (1 + sum_i a_i K_ij) = 1,
a_i = the empty part of site i, b_j = the free part of atom j. With u = log a this is the minimum of the strictly convex
sum_i (e^u_i - u_i) + sum_j log(1 + sum_i e^u_i K_ij); its Hessian is diagonally dominant. Value: M - sum_i a_i.
sprint: v = the leading eigenvector (all components >= 0) of the contact matrix A, lambda its eigenvalue, s_i = sqrt(N) lambda v_i.
"""
from typing import List

import torch

from .geometry import mic
from .graph import GraphBlock

SWEEPS, NEWTON, FIRST, AGAIN = 10, 7, 22, 6       # tests/torch_backend/test_match.py::test_solver_converges; every step costs launches


def schulz(h: torch.Tensor, x: torch.Tensor, steps: int) -> torch.Tensor:
    """inverse of the symmetric positive definite h by Newton-Schulz, X <- X (2 - h X), from x (converges if |1 - h x| < 1)"""
    for _ in range(steps):
        x = 2.0 * x - x @ (h @ x)
    return x


def spd_inverse(h: torch.Tensor, steps: int) -> torch.Tensor:
    """inverse of h, scaled to unit diagonal first; relative accuracy 1e-16 once 2^steps > 40 condition numbers of that"""
    c = 1.0 / torch.sqrt(torch.diagonal(h))
    c = c.unsqueeze(1) * c.unsqueeze(0)
    b = h * c
    return c * schulz(b, torch.diag_embed(torch.ones_like(b[0])) / torch.abs(b).sum(1).max(), steps)


class SiteMatchBlock(torch.nn.Module):
    def __init__(self, sites: List[List[int]], movable: List[int], r_on: float, r_off: float, strength: float, max_atoms: int, pbc: bool):
        super().__init__()
        i64 = lambda v: torch.tensor(v, dtype=torch.int64)                                    # noqa: E731
        self.register_buffer("first", i64([g[0] for g in sites]))
        self.register_buffer("e_atom", i64([a for g in sites for a in g]))
        self.register_buffer("e_first", i64([g[0] for g in sites for _ in g]))
        self.register_buffer("e_site", i64([i for i, g in enumerate(sites) for _ in g]))
        self.register_buffer("e_w", torch.tensor([1.0 / len(g) for g in sites for _ in g], dtype=torch.float64))
        self.register_buffer("movable", i64(movable))
        self.n = len(sites)
        self.m = min(int(max_atoms), len(movable))
        self.on2, self.off2 = float(r_on) ** 2, float(r_off) ** 2
        self.strength, self.pbc = float(strength), pbc
        self.sweeps, self.newton, self.steps, self.again = SWEEPS, NEWTON, FIRST, AGAIN

    def r2(self, p: torch.Tensor, w: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        d = (w.unsqueeze(0) - p.unsqueeze(1)).reshape(-1, 3)
        d = mic(d, box) if self.pbc else d
        return (d * d).sum(-1).reshape(p.shape[0], w.shape[0])

    def residual(self, a: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        return a - 1.0 + a * (k @ (1.0 / (1.0 + a @ k)))

    def forward(self, x: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        d = x.index_select(0, self.e_atom) - x.index_select(0, self.e_first)
        d = (mic(d, box) if self.pbc else d) * self.e_w.to(x.dtype).unsqueeze(1)
        p = x.index_select(0, self.first)
        p = p + torch.zeros_like(p).index_add(0, self.e_site, d)
        w = x.index_select(0, self.movable)
        with torch.no_grad():
            near2 = self.r2(p.clone(), w.clone(), box).min(0)[0]                                 # copies: see the module docstring
            near = torch.topk(near2, self.m, largest=False)[1]
            bad = torch.where((near2 < self.off2).sum() > self.m, torch.full_like(near2[0], float("nan")), torch.zeros_like(near2[0]))
        w = w.index_select(0, near)
        t = torch.clamp((self.r2(p, w, box) - self.on2) / (self.off2 - self.on2), 0.0, 1.0)
        o = 1.0 - t                                                                            # S = o^3 (1 + 3 t + 6 t^2): no cancellation at r_off
        k = (self.strength * (o * o * o * (1.0 + t * (3.0 + 6.0 * t)))).to(torch.float64)
        with torch.no_grad():
            k0 = k.clone()
            a = 1.0 / (1.0 + k0.sum(1))
            for _ in range(self.sweeps):
                a = 1.0 / (1.0 + k0 @ (1.0 / (1.0 + a @ k0)))
            u = torch.log(a)
            inv = k0
            for i in range(self.newton):
                q = a.unsqueeze(1) * k0 / (1.0 + a @ k0)                                       # p_ij
                t1 = q.sum(1)
                h = torch.diag_embed(a + t1) - q @ q.t()
                inv = spd_inverse(h, self.steps) if i < 2 else schulz(h, inv, self.again)      # from the third on the last one is close
                u = u - torch.clamp(inv @ (a - 1.0 + t1), -2.0, 2.0)
                a = torch.exp(u)
        u1 = u - inv @ self.residual(a, k)
        return (float(self.n) - torch.exp(u1).sum()).to(x.dtype) + bad * x.sum()


class SprintBlock(GraphBlock):
    def __init__(self, nodes: List[List[int]], r_on: float, r_off: float, component: str, index: int, pbc: bool):
        super().__init__(nodes, r_on, r_off, 0.0, True, pbc)
        self.mode = ("lambda", "total", "node", "rank").index(component)
        self.index = int(index) - 1
        self.steps = 36

    def forward(self, x: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        lap = self.laplacian(x, box)
        a = (torch.diag_embed(torch.diagonal(lap)) - lap).to(torch.float64)
        n = float(self.n)
        with torch.no_grad():
            one = self.eye
            a0 = a.clone()
            m = a0 + n * one                                                                   # shift: -lambda of a bipartite graph loses
            for _ in range(self.k // 3):                                                       # |m| = 1: the 8th power is >= n^-4
                m = m / torch.sqrt((m * m).sum())
                m = m @ m
                m = m @ m
                m = m @ m
            j = torch.argmax(torch.diagonal(m)).reshape(1)
            v = torch.abs(m.index_select(1, j))[:, 0]
            v = v / torch.sqrt((v * v).sum())
            vv = v.unsqueeze(1) * v.unsqueeze(0)
            lam0 = (vv * a0).sum()
        lam = lam0 + (vv * (a - a0)).sum()
        out = lam
        if self.mode > 0:                                                                      # one exit: TorchScript fails on returns around `with`
            with torch.no_grad():
                pinv = spd_inverse(lam0 * one - a0 + vv, self.steps) - vv                     # (lambda - A)^+ off v
            s = n ** 0.5 * lam * (v + pinv @ ((a - a0) @ v))
            if self.mode == 3:
                s = torch.sort(s)[0]
            out = s.sum() if self.mode == 1 else s[self.index]
        return out.to(x.dtype)
