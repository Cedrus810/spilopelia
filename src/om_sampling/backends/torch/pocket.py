"""Pocket volume and pocket water in TorchScript (spec/cv.py cavity_volume / pocket_water; 2026-12-22, plan 12-16 T143).

A box of voxels rides on a local frame of three anchor points (Gram-Schmidt; no eigen-decomposition). With
Lambda_m = alpha sum_i S(|r_i - g_m|) over the pocket atoms, V = dV sum_m exp(-Lambda_m); with the same sum Lambda^w over
water atoms, W = dV sum_m exp(-Lambda_m) (1 - exp(-Lambda^w_m)). S = quintic smoothstep in r^2, 1 up to radius - smooth, 0
from radius + smooth (contract §1.1). The voxels follow the anchors, so autograd puts the reaction forces on them.
Water: only the max_waters atoms nearest to the box centre are used (torch.topk); exact while no more than that many can
reach a voxel, NaN otherwise (value and forces), as bridge2.
"""
from typing import List

import numpy as np
import torch

from .geometry import mic


def voxel_grid(lo, hi, spacing: float):
    """(voxel centres (M, 3) in the local frame, voxel volume): round((hi - lo) / spacing) cells per axis, midpoints."""
    lo, hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    n = np.maximum(1, np.rint((hi - lo) / spacing).astype(int))
    ax = [lo[k] + (np.arange(n[k]) + 0.5) * (hi[k] - lo[k]) / n[k] for k in range(3)]
    g = np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1).reshape(-1, 3)
    return g, float(np.prod((hi - lo) / n))


class PocketBlock(torch.nn.Module):
    def __init__(self, anchors: List[List[int]], pocket: List[int], water: List[int], p, pbc: bool):
        super().__init__()
        idx = lambda v: torch.tensor(np.asarray(v, dtype=np.int64))                       # noqa: E731
        self.register_buffer("a0", idx(anchors[0]))
        self.register_buffer("a1", idx(anchors[1]))
        self.register_buffer("a2", idx(anchors[2]))
        self.register_buffer("pocket", idx(pocket))
        self.register_buffer("water", idx(water))
        g, dv = voxel_grid(p["box_min"], p["box_max"], p["spacing"])
        self.register_buffer("grid", torch.tensor(g))
        mid = 0.5 * (np.asarray(p["box_min"]) + np.asarray(p["box_max"]))
        self.register_buffer("mid", torch.tensor(mid.reshape(1, 3)))
        self.dv, self.alpha, self.pbc = dv, float(p["alpha"]), pbc
        r = np.broadcast_to(np.asarray(p["radius"], dtype=np.float64), (len(pocket),))
        s = float(p["smooth"])
        self.register_buffer("lo2", torch.tensor((r - s) ** 2))
        self.register_buffer("inv", torch.tensor(1.0 / ((r + s) ** 2 - (r - s) ** 2)))
        self.has_water = len(water) > 0
        rw = float(p.get("water_radius", 0.14))
        self.register_buffer("wlo2", torch.tensor([(rw - s) ** 2], dtype=torch.float64))
        self.register_buffer("winv", torch.tensor([1.0 / ((rw + s) ** 2 - (rw - s) ** 2)], dtype=torch.float64))
        self.m = min(int(p.get("max_waters", 64)), max(1, len(water)))
        self.reach2 = float((np.linalg.norm(g - mid, axis=1).max() + rw + s) ** 2)

    def rows(self, d: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        return mic(d, box) if self.pbc else d

    def centre(self, x: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        """geometric centre of a group, made whole around its first atom"""
        return x[0] + self.rows(x - x[0:1], box).mean(0)

    def load(self, vox: torch.Tensor, x: torch.Tensor, lo2: torch.Tensor, inv: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        """Lambda per voxel"""
        d = self.rows((x.unsqueeze(0) - vox.unsqueeze(1)).reshape(-1, 3), box)
        r2 = (d * d).sum(-1).reshape(vox.shape[0], x.shape[0])
        t = torch.clamp((r2 - lo2.to(x.dtype)) * inv.to(x.dtype), 0.0, 1.0)
        return self.alpha * (1.0 - t * t * t * (10.0 + t * (-15.0 + 6.0 * t))).sum(1)

    def forward(self, x: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        o = self.centre(x.index_select(0, self.a0), box)
        v1 = self.rows((self.centre(x.index_select(0, self.a1), box) - o).unsqueeze(0), box)[0]
        v2 = self.rows((self.centre(x.index_select(0, self.a2), box) - o).unsqueeze(0), box)[0]
        e1 = v1 / torch.sqrt((v1 * v1).sum())
        w = v2 - (v2 * e1).sum() * e1
        e2 = w / torch.sqrt((w * w).sum())
        frame = torch.stack([e1, e2, torch.linalg.cross(e1, e2, dim=-1)])
        vox = o + self.grid.to(x.dtype) @ frame
        free = torch.exp(-self.load(vox, x.index_select(0, self.pocket), self.lo2, self.inv, box))
        out = self.dv * free.sum()
        if self.has_water:
            out = self.wet(x.index_select(0, self.water), vox, o + (self.mid.to(x.dtype) @ frame)[0], free, box)
        return out

    def wet(self, xw: torch.Tensor, vox: torch.Tensor, c: torch.Tensor, free: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            d = self.rows(xw - c, box)
            r2 = (d * d).sum(-1)
            near = torch.topk(r2, self.m, largest=False)[1]
            bad = torch.where((r2 < self.reach2).sum() > self.m, torch.full_like(r2[0], float("nan")), torch.zeros_like(r2[0]))
        w = 1.0 - torch.exp(-self.load(vox, xw.index_select(0, near), self.wlo2, self.winv, box))
        return self.dv * (free * w).sum() + bad * xw.sum()
