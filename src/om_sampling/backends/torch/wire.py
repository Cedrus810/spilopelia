"""water_wire and ligand_pose in TorchScript (spec/cv.py; 2026-12-23). Matrix products only, no host sync. What a no_grad block shares
with the code after it goes in as a copy (see backends/torch/match.py: TorchScript would silently drop that part of the force)."""
from typing import List

import torch

from .geometry import mic


class WaterWireBlock(torch.nn.Module):
    """-(1/beta) ln of the sum over all chains A -> waters -> B of at most `links` links, each chain with the weight prod S(water) *
    prod exp(-beta c(link)), c(d) = hop + smooth softplus((d - r0) / smooth). v_k(j) = ln of the sum over chains A -> j of at most k links."""

    def __init__(self, a: List[int], b: List[int], waters: List[int], r_on: float, r_off: float, r0: float, smooth: float, beta: float, hop: float,
                 links: int, max_atoms: int, pbc: bool):
        super().__init__()
        i64 = lambda v: torch.tensor(v, dtype=torch.int64)                                    # noqa: E731
        self.register_buffer("a", i64(a))
        self.register_buffer("b", i64(b))
        self.register_buffer("waters", i64(waters))
        self.m = min(int(max_atoms), len(waters))
        self.register_buffer("eye", torch.eye(self.m, dtype=torch.float64))
        self.on2, self.off2 = float(r_on) ** 2, float(r_off) ** 2
        self.r0, self.smooth, self.beta, self.hop, self.links, self.pbc = float(r0), float(smooth), float(beta), float(hop), int(links), pbc

    def image(self, d: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        return mic(d, box) if self.pbc else d

    def centre(self, x: torch.Tensor, g: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        y = x.index_select(0, g)
        return y[0] + self.image(y - y[0:1], box).mean(0)

    def off_axis2(self, w: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
        """squared distance of w (relative to the middle) from the segment"""
        t = torch.clamp((w * ab).sum(1) / (ab * ab).sum(), -0.5, 0.5)
        d = w - t.unsqueeze(1) * ab.unsqueeze(0)
        return (d * d).sum(1)

    def cost(self, d: torch.Tensor) -> torch.Tensor:
        return -self.beta * (self.hop + self.smooth * torch.nn.functional.softplus((d - self.r0) / self.smooth, 1.0, 40.0))

    def forward(self, x: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        pa = self.centre(x, self.a, box)
        ab = self.image((self.centre(x, self.b, box) - pa).unsqueeze(0), box)[0]
        w = self.image(x.index_select(0, self.waters) - (pa + 0.5 * ab).unsqueeze(0), box)
        with torch.no_grad():
            near2 = self.off_axis2(w.clone(), ab.clone())
            near = torch.topk(near2, self.m, largest=False)[1]
            bad = torch.where((near2 < self.off2).sum() > self.m, torch.full_like(near2[0], float("nan")), torch.zeros_like(near2[0]))
        w = w.index_select(0, near).to(torch.float64)
        h = 0.5 * ab.to(torch.float64)
        t = torch.clamp((self.off_axis2(w, 2.0 * h) - self.on2) / (self.off2 - self.on2), 0.0, 1.0)
        o = 1.0 - t
        s = (o * o * o * (1.0 + t * (3.0 + 6.0 * t))).unsqueeze(1)
        d = w.unsqueeze(0) - w.unsqueeze(1)
        c = self.cost(torch.sqrt((d * d).sum(-1) + self.eye))
        s2 = s * (1.0 - self.eye)                                                              # a water is no neighbour of itself
        first = self.cost(torch.sqrt(((w + h) * (w + h)).sum(1))).unsqueeze(0)
        last = self.cost(torch.sqrt(((w - h) * (w - h)).sum(1))).unsqueeze(1)
        v = first
        for _ in range(self.links - 2):
            e = v.t() + c
            m = torch.maximum(torch.amax(e, 0, True), first)
            v = m + torch.log(torch.exp(first - m) + (s2 * torch.exp(e - m)).sum(0, keepdim=True))
        e = v.t() + last
        direct = self.cost(2.0 * torch.sqrt((h * h).sum()))
        m0 = torch.maximum(torch.amax(e), direct)
        z = m0 + torch.log(torch.exp(direct - m0) + (s * torch.exp(e - m0)).sum())
        return (-z / self.beta).to(x.dtype) + bad * x.sum()


class LigandPoseBlock(torch.nn.Module):
    """components of the ligand's pose in the frame of three receptor points"""

    def __init__(self, points: List[List[int]], ligand: List[int], component: str, i: int, j: int, reference: List[List[float]],
                 permutations: List[List[int]], sharpness: float, pbc: bool):
        super().__init__()
        i64 = lambda v: torch.tensor(v, dtype=torch.int64)                                    # noqa: E731
        self.register_buffer("p0", i64(points[0]))
        self.register_buffer("p1", i64(points[1]))
        self.register_buffer("p2", i64(points[2]))
        self.register_buffer("ligand", i64(ligand))
        self.mode = ("axial", "radial", "cosine", "cosine2", "rmsd", "msd").index(component)
        self.i, self.j, self.sharp, self.pbc = int(i), int(j), float(sharpness), pbc
        ref = torch.tensor(reference, dtype=torch.float64).reshape(-1, 3)
        # x[k] is compared with the reference of atom perm[k]: (n_perm, n, 3)
        self.register_buffer("ref", ref[i64(permutations)] if len(ref) else torch.zeros((1, len(ligand), 3), dtype=torch.float64))

    def image(self, d: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        return mic(d, box) if self.pbc else d

    def centre(self, x: torch.Tensor, g: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        y = x.index_select(0, g)
        return y[0] + self.image(y - y[0:1], box).mean(0)

    def forward(self, x: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        o = self.centre(x, self.p0, box)
        a = self.image((self.centre(x, self.p1, box) - o).unsqueeze(0), box)[0]
        b = self.image((self.centre(x, self.p2, box) - o).unsqueeze(0), box)[0]
        e1 = a / torch.sqrt((a * a).sum())
        n = torch.linalg.cross(e1, b, dim=-1)
        e3 = n / torch.sqrt((n * n).sum())
        e2 = torch.linalg.cross(e3, e1, dim=-1)
        y = x.index_select(0, self.ligand)
        y = torch.cat([torch.zeros_like(y[0:1]), torch.cumsum(self.image(y[1:] - y[:-1], box), 0)])     # whole, chained
        c = self.image((x.index_select(0, self.ligand[0:1]) + y.mean(0) - o), box)[0]
        if self.mode == 0:
            return (c * e1).sum()
        if self.mode == 1:
            u, v = (c * e2).sum(), (c * e3).sum()
            return torch.sqrt(u * u + v * v)
        if self.mode < 4:
            d = y[self.j] - y[self.i]
            q = (d * e1).sum() / torch.sqrt((d * d).sum())
            return q if self.mode == 2 else q * q
        z = (y - y.mean(0) + c) @ torch.stack([e1, e2, e3], 1)
        diff = z.unsqueeze(0) - self.ref.to(x.dtype)
        msd = (diff * diff).sum(-1).mean(-1)
        m = (torch.softmax(-self.sharp * msd, 0) * msd).sum()
        if self.mode == 5:
            return m
        some = m > 0                                                                           # gradient 0 exactly at the reference, as rmsd
        return torch.where(some, torch.sqrt(torch.where(some, m, torch.ones_like(m))), torch.zeros_like(m))
