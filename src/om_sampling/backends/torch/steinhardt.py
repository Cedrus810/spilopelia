"""Steinhardt q4 / q6 in TorchScript (contract §1.5, docs/design_steinhardt.md).

Per pair (centre i, neighbour j != i) r = x_j - x_i (minimum image with pbc), sigma = the pair-CV switch with its
required cutoff taper (contract §1.1), Y_lm = N_lm P_l^(m)(z / r) ((x + i y) / r)^m for m = 0..l (PLUMED
SphericalHarmonic.cpp: the m-th derivative of the Legendre polynomial, N_lm = (-1)^m sqrt((2l+1)(l-m)! / (4 pi
(l+m)!)); this is the orthonormal Y_lm with the Condon-Shortley phase). Negative m are not computed: |q~_{l,-m}| =
|q~_lm| because sigma is real, so |q~|^2 = |q~_0|^2 + 2 sum_{m>0} |q~_m|^2. Value: sum_i |q~(i)| / sum_i n_i (user
decision S1 = (b)), 0 if every centre is isolated. Every centre x neighbour pair is evaluated (fixed shapes,
O(N_A N_B)); float64. Gradient stops are not needed; the only singular points (|q~| = 0, n = 0, coincident atoms) are
guarded with torch.where on safe inputs so autograd never forms 0 * inf.

local_q4 / local_q6 (docs/design_steinhardt.md §6, user decision S2 = (c)): with the LOCAL switch s' on every centre
pair (unordered, a < b: the value is a ratio of two symmetric sums, so ordered pairs give the same number),
Q_loc = sum s'_ab Re<q~(a), q~(b)> / sum s'_ab |q~(a)| |q~(b)|, Re<x, y> = Re x_0 y_0 + 2 sum_{m>0} (Re x_m Re y_m +
Im x_m Im y_m) (q~_{-m} = (-1)^m conj q~_m); 0 if every weight is 0. O(N_A^2) LOCAL pairs.

Value-only readout (contract §5.5 call mode (b), docs/design_readout.md O1, user RO1-RO3 2026-11-22): under
torch.no_grad() a block with more than FILTER_MIN pairs first selects, centre chunk by centre chunk, the pairs whose
taper argument t = clamp((r^2 - start^2) / (end^2 - start^2), 0, 1) is below 1 (the same expression as the evaluation),
and evaluates only those; every dropped pair has t = 1 exactly, i.e. sigma = 0 exactly (LOCAL pairs likewise with the
LOCAL switch). Same per-pair numbers, other summation order: the value equals the dense one to float64 rounding. With
gradients enabled (TorchForce forces, the string metric) the dense path runs as before.
"""
import math
from typing import List, Tuple

import numpy as np
import torch

from .geometry import mic


def ylm_tables(l: int):
    """(D, N): D[m] = power-basis coefficients (ascending, padded to l + 1) of d^m P_l / du^m, N[m] = N_lm."""
    from numpy.polynomial import legendre, polynomial
    c = legendre.leg2poly([0.0] * l + [1.0])
    D = np.zeros((l + 1, l + 1))
    N = np.zeros(l + 1)
    for m in range(l + 1):
        dm = polynomial.polyder(c, m) if m > 0 else c
        D[m, :len(dm)] = dm
        N[m] = (-1) ** m * math.sqrt((2 * l + 1) * math.factorial(l - m) / (4 * math.pi * math.factorial(l + m)))
    return D, N


FILTER_MIN = 1 << 16      # pairs; smaller blocks keep the dense readout (the filter only saves time on large ones)
FILTER_CHUNK = 1 << 22    # centre x neighbour distances per filter chunk (float64: 4M x 3 x 8 B = 96 MB)


class SteinhardtBlock(torch.nn.Module):
    """One q4 / q6 / local_q4 / local_q6 CV over local atom indices into CVSet's gathered atoms. local: None or
    (local_r0, local_nn, local_cutoff_start, local_cutoff)."""

    def __init__(self, centres_local, neighbours_local, centres_sys, neighbours_sys, l: int, r0: float, nn: int,
                 cutoff_start: float, cutoff: float, pbc: bool, local: tuple | None = None):
        super().__init__()
        pi, pj, pc = [], [], []
        for c, (a, a_sys) in enumerate(zip(centres_local, centres_sys)):
            for b, b_sys in zip(neighbours_local, neighbours_sys):
                if b_sys != a_sys:                       # self pairs never count (system indices)
                    pi.append(a)
                    pj.append(b)
                    pc.append(c)
        self.register_buffer("pi", torch.tensor(np.asarray(pi, dtype=np.int64)))
        self.register_buffer("pj", torch.tensor(np.asarray(pj, dtype=np.int64)))
        self.register_buffer("pc", torch.tensor(np.asarray(pc, dtype=np.int64)))
        # value-only filter (module docstring): the centre / neighbour local indices; self pairs = equal local index
        # (one local index per system atom in CVSet)
        self.register_buffer("c_loc", torch.tensor(np.asarray(centres_local, dtype=np.int64)))
        self.register_buffer("n_loc", torch.tensor(np.asarray(neighbours_local, dtype=np.int64)))
        self.filter = len(pi) > FILTER_MIN
        self.chunk = max(1, FILTER_CHUNK // max(1, len(neighbours_local)))
        D, N = ylm_tables(l)
        self.register_buffer("D", torch.tensor(D * N[:, None], dtype=torch.float64))   # N_m folded in
        w = np.full(l + 1, 2.0)
        w[0] = 1.0
        self.register_buffer("mw", torch.tensor(w, dtype=torch.float64))
        self.l = l
        self.n_c = len(centres_local)
        self.r02 = float(r0) ** 2
        self.half = int(nn) // 2
        self.start2 = float(cutoff_start) ** 2
        self.inv_w2 = 1.0 / (float(cutoff) ** 2 - float(cutoff_start) ** 2)
        self.pbc = pbc
        self.local = local is not None
        nc = len(centres_local)
        la = [a for a in range(nc) for b in range(a + 1, nc)] if self.local else []
        lb = [b for a in range(nc) for b in range(a + 1, nc)] if self.local else []
        self.register_buffer("la", torch.tensor(np.asarray(la, dtype=np.int64)))      # centre indices
        self.register_buffer("lb", torch.tensor(np.asarray(lb, dtype=np.int64)))
        self.register_buffer("lxa", torch.tensor(np.asarray([centres_local[a] for a in la], dtype=np.int64)))
        self.register_buffer("lxb", torch.tensor(np.asarray([centres_local[b] for b in lb], dtype=np.int64)))
        self.lfilter = len(la) > FILTER_MIN
        self.lchunk = max(1, FILTER_CHUNK // max(1, nc))
        lr0, lnn, lstart, lend = local if self.local else (1.0, 2, 0.0, 1.0)
        self.lr02 = float(lr0) ** 2
        self.lhalf = int(lnn) // 2
        self.lstart2 = float(lstart) ** 2
        self.linv_w2 = 1.0 / (float(lend) ** 2 - float(lstart) ** 2)

    def _near(self, x: torch.Tensor, box: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(pi, pj, pc) of the centre x neighbour pairs with taper t < 1 (value-only readout), centre chunk by chunk."""
        xn = x.index_select(0, self.n_loc)
        nb = xn.shape[0]
        pis: List[torch.Tensor] = []
        pjs: List[torch.Tensor] = []
        pcs: List[torch.Tensor] = []
        for c0 in range(0, self.n_c, self.chunk):
            c1 = min(c0 + self.chunk, self.n_c)
            ci = self.c_loc[c0:c1]
            d = xn.unsqueeze(0) - x.index_select(0, ci).unsqueeze(1)          # (C, Nb, 3): x_j - x_i as the dense path
            if self.pbc:
                d = mic(d.reshape(-1, 3), box).reshape(c1 - c0, nb, 3)
            r2 = (d * d).sum(-1)
            t = torch.clamp((r2 - self.start2) * self.inv_w2, 0.0, 1.0)
            keep = (t < 1.0) & (self.n_loc.unsqueeze(0) != ci.unsqueeze(1))
            idx = keep.nonzero()
            pis.append(ci.index_select(0, idx[:, 0]))
            pjs.append(self.n_loc.index_select(0, idx[:, 1]))
            pcs.append(idx[:, 0] + c0)
        return torch.cat(pis), torch.cat(pjs), torch.cat(pcs)

    def _near_local(self, x: torch.Tensor, box: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(la, lb) centre pairs a < b with LOCAL taper t < 1 (value-only readout)."""
        xc = x.index_select(0, self.c_loc)
        nc = xc.shape[0]
        las: List[torch.Tensor] = []
        lbs: List[torch.Tensor] = []
        ar = torch.arange(nc, device=x.device)
        for a0 in range(0, nc, self.lchunk):
            a1 = min(a0 + self.lchunk, nc)
            d = xc.unsqueeze(0) - xc[a0:a1].unsqueeze(1)                     # (A, Nc, 3): x_b - x_a as the dense path
            if self.pbc:
                d = mic(d.reshape(-1, 3), box).reshape(a1 - a0, nc, 3)
            r2 = (d * d).sum(-1)
            t = torch.clamp((r2 - self.lstart2) * self.linv_w2, 0.0, 1.0)
            keep = (t < 1.0) & (ar.unsqueeze(0) > ar[a0:a1].unsqueeze(1))
            idx = keep.nonzero()
            las.append(idx[:, 0] + a0)
            lbs.append(idx[:, 1])
        return torch.cat(las), torch.cat(lbs)

    def forward(self, x: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        x = x.to(torch.float64)
        pi, pj, pc = self.pi, self.pj, self.pc
        if self.filter and not torch.is_grad_enabled():
            pi, pj, pc = self._near(x, box.to(torch.float64))
        d = x.index_select(0, pj) - x.index_select(0, pi)
        if self.pbc:
            d = mic(d, box.to(torch.float64))
        r2 = (d * d).sum(-1)
        sw = 1.0 / (1.0 + torch.pow(r2 / self.r02, self.half))
        t = torch.clamp((r2 - self.start2) * self.inv_w2, 0.0, 1.0)
        sig = sw * (1.0 - t) ** 3 * (1.0 + 3.0 * t + 6.0 * t * t)
        pos = r2 > 0.0
        r = torch.sqrt(torch.where(pos, r2, torch.ones_like(r2)))
        u = torch.where(pos, d[:, 2] / r, torch.zeros_like(r))
        wr = torch.where(pos, d[:, 0] / r, torch.zeros_like(r))
        wi = torch.where(pos, d[:, 1] / r, torch.zeros_like(r))
        # powers of u and of w = (x + iy) / r as (P, l + 1) tables; the polynomial values come from one matmul with the
        # N-scaled coefficient table. The matmul also splits TorchScript's elementwise fusion: one fused kernel for the
        # whole Horner / complex-power chain was too large to launch on CUDA with pbc (2026-11-13, 2080 Ti:
        # "too many resources requested for launch").
        up = [torch.ones_like(r)]
        wr_p = [torch.ones_like(r)]
        wi_p = [torch.zeros_like(r)]
        for k in range(self.l):
            up.append(up[k] * u)
            wr_p.append(wr_p[k] * wr - wi_p[k] * wi)
            wi_p.append(wr_p[k] * wi + wi_p[k] * wr)
        poly = torch.matmul(torch.stack(up, 1), self.D.t())          # (P, l + 1): N_m d^m P_l / du^m at u
        sy = sig.unsqueeze(1) * poly
        qr = torch.zeros((self.n_c, self.l + 1), dtype=torch.float64, device=x.device).index_add(
            0, pc, sy * torch.stack(wr_p, 1))
        qi = torch.zeros((self.n_c, self.l + 1), dtype=torch.float64, device=x.device).index_add(
            0, pc, sy * torch.stack(wi_p, 1))
        norm2 = ((qr * qr + qi * qi) * self.mw).sum(1)
        n = torch.zeros((self.n_c,), dtype=torch.float64, device=x.device).index_add(0, pc, sig)
        nz = norm2 > 0.0
        norm = torch.where(nz, torch.sqrt(torch.where(nz, norm2, torch.ones_like(norm2))), torch.zeros_like(norm2))
        if self.local:
            la, lb, lxa, lxb = self.la, self.lb, self.lxa, self.lxb
            if self.lfilter and not torch.is_grad_enabled():
                la, lb = self._near_local(x, box.to(torch.float64))
                lxa, lxb = self.c_loc.index_select(0, la), self.c_loc.index_select(0, lb)
            dl = x.index_select(0, lxb) - x.index_select(0, lxa)
            if self.pbc:
                dl = mic(dl, box.to(torch.float64))
            r2l = (dl * dl).sum(-1)
            swl = 1.0 / (1.0 + torch.pow(r2l / self.lr02, self.lhalf))
            tl = torch.clamp((r2l - self.lstart2) * self.linv_w2, 0.0, 1.0)
            sigl = swl * (1.0 - tl) ** 3 * (1.0 + 3.0 * tl + 6.0 * tl * tl)
            dot = ((qr.index_select(0, la) * qr.index_select(0, lb)
                    + qi.index_select(0, la) * qi.index_select(0, lb)) * self.mw).sum(1)
            num = (sigl * dot).sum()
            den = (sigl * norm.index_select(0, la) * norm.index_select(0, lb)).sum()
            return torch.where(den > 0.0, num / torch.where(den > 0.0, den, torch.ones_like(den)), torch.zeros_like(den))
        sq, sn = norm.sum(), n.sum()
        return torch.where(sn > 0.0, sq / torch.where(sn > 0.0, sn, torch.ones_like(sn)), torch.zeros_like(sn))
