"""All CVs of a configuration in one TorchScript module (v0.3 §4.3 rules 1-5).

forward(positions (N, 3), box (3, 3)) -> s (n_cv,) in declaration order.
One index_select of the atoms the CVs use, one index_add for all point centers, batched distance/angle/torsion,
then the linear combinations. No .item(), no host sync, shapes fixed at construction (CUDA-Graph friendly).
"""
from typing import List

import numpy as np
import torch

from ...cv.pairs import pair_indices
from .geometry import angle, mic, norm, periodic_wrap, torsion
from .rmsd import MSDBlock


def _long(x) -> torch.Tensor:
    return torch.tensor(np.asarray(x, dtype=np.int64).reshape(-1), dtype=torch.long)


def _f64(x) -> torch.Tensor:
    return torch.tensor(np.asarray(x, dtype=np.float64).reshape(-1), dtype=torch.float64)


class CVSet(torch.nn.Module):
    # class-level types: TorchScript cannot infer the element type of an empty list (configs without path CVs)
    path_off: List[int]
    path_n: List[int]
    path_out: List[int]
    path_lam: List[float]
    path_z: List[bool]

    def __init__(self, cvs: list, masses, use_pbc: bool):
        """cvs: resolved CVSpecs (om_sampling.cv.resolve); masses: per-atom masses (dalton) of the System;
        use_pbc: the System is periodic and box vectors are passed (otherwise every pbc flag is ignored)."""
        super().__init__()
        self.names: List[str] = [c.name for c in cvs]
        self.n_cv = len(cvs)
        slot = {c.name: i for i, c in enumerate(cvs)}
        # ---- points (deduplicated) and their atom entries
        points, entries = {}, []  # key -> point id; entries (point, atom, ref atom, weight, unwrap)

        def point_id(entry, center, pbc):
            group = entry if isinstance(entry, tuple) else (entry,)
            key = (group, center if len(group) > 1 else "atom", bool(pbc and len(group) > 1))
            if key not in points:
                p = points[key] = len(points)
                if center == "geometric" or len(group) == 1:
                    w = np.ones(len(group))
                else:
                    w = np.array([float(masses[a]) for a in group])
                    if w.sum() <= 0:
                        raise ValueError(f"group {group}: total mass is zero")
                w = w / w.sum()
                for a, wa in zip(group, w):
                    entries.append((p, a, group[0], wa, key[2]))
            return points[key]

        kinds = {"distance": [], "angle": [], "torsion": []}
        pairs, terms = {}, []
        msd_defs, rmsd_rows, path_rows = {}, [], []  # rmsd / pathmsd (docs/rmsd_path.md)
        for c in cvs:
            if c.kind == "combine":
                continue
            if c.kind in ("rmsd", "pathmsd"):
                p = c.parameters
                frames = (p["reference"],) if c.kind == "rmsd" else p["frames"]
                al = (p["align"],) if c.kind == "rmsd" else p["align"]
                di = (p["displace"],) if c.kind == "rmsd" else p["displace"]
                optimal = c.kind == "pathmsd" or p["type"] == "optimal"
                key = (tuple(c.atoms), bool(use_pbc and c.pbc), optimal, frames, al, di)
                if key not in msd_defs:
                    msd_defs[key] = len(msd_defs)
                if c.kind == "rmsd":
                    rmsd_rows.append((msd_defs[key], slot[c.name], p["squared"]))
                else:
                    path_rows.append((msd_defs[key], slot[c.name], p["lambda"], 0 if p["component"] == "s" else 1))
                continue
            pbc = use_pbc and c.pbc
            if c.kind in ("coordination", "contacts"):
                for j, (a, b) in enumerate(pair_indices(c)):
                    pts = tuple(sorted((point_id(a, "mass", False), point_id(b, "mass", False))))
                    key = (*pts, pbc)
                    if key not in pairs:
                        pairs[key] = len(pairs)
                    p = c.parameters
                    terms.append((pairs[key], slot[c.name], p["r0"] ** 2, p["nn"] // 2,
                                  p.get("cutoff_start", 0.0) ** 2, p.get("cutoff", 1.0) ** 2,
                                  "cutoff" in p, p["weights"][j] if c.kind == "contacts" else 1.0))
                continue
            pts = [point_id(e, c.parameters.get("center", "mass"), pbc) for e in c.atoms]
            kinds[c.kind].append((pts, pbc, slot[c.name]))
        atoms = sorted({e[1] for e in entries} | {e[2] for e in entries} | {a for k in msd_defs for a in k[0]})
        local = {a: i for i, a in enumerate(atoms)}
        blocks, offsets, off = [], [], 0
        for key in msd_defs:  # insertion order = block id
            at, whole, optimal, frames, al, di = key
            blocks.append(MSDBlock([local[a] for a in at], frames, al, di, optimal, whole and len(at) > 1))
            offsets.append(off)
            off += len(frames)
        self.msd_blocks = torch.nn.ModuleList(blocks)
        self.n_msd = off
        self.n_rmsd = len(rmsd_rows)
        self.register_buffer("rmsd_msd", _long([offsets[r[0]] for r in rmsd_rows]))
        self.register_buffer("rmsd_out", _long([r[1] for r in rmsd_rows]))
        self.register_buffer("rmsd_sq", torch.tensor([r[2] for r in rmsd_rows], dtype=torch.bool))
        self.path_off = [offsets[r[0]] for r in path_rows]
        self.path_n = [len(blocks[r[0]].ref) for r in path_rows]
        self.path_out = [r[1] for r in path_rows]
        self.register_buffer("path_out_t", _long([r[1] for r in path_rows]))   # device copy (no H2D in forward)
        self.path_lam = [float(r[2]) for r in path_rows]
        self.path_z = [r[3] == 1 for r in path_rows]
        self.n_points = len(points)
        self.use_pbc = use_pbc
        self.register_buffer("atoms", _long(atoms))
        self.register_buffer("e_point", _long([e[0] for e in entries]))
        self.register_buffer("e_atom", _long([local[e[1]] for e in entries]))
        self.register_buffer("e_ref", _long([local[e[2]] for e in entries]))
        self.register_buffer("e_w", _f64([e[3] for e in entries]))
        self.register_buffer("e_unwrap", torch.tensor([e[4] for e in entries], dtype=torch.bool))
        self.unwrap = bool(use_pbc and any(e[4] for e in entries))
        for k, rows in kinds.items():
            n = {"distance": 2, "angle": 3, "torsion": 4}[k]
            self.register_buffer(f"{k}_pts", _long([r[0] for r in rows]).reshape(-1, n))
            self.register_buffer(f"{k}_pbc", torch.tensor([r[1] for r in rows], dtype=torch.bool).reshape(-1, 1))
            self.register_buffer(f"{k}_out", _long([r[2] for r in rows]))
        self.n_distance, self.n_angle, self.n_torsion = (len(kinds[k]) for k in ("distance", "angle", "torsion"))
        self.n_pairs = len(pairs)
        self.register_buffer("pair_pts", _long([k[:2] for k in pairs]).reshape(-1, 2))
        self.register_buffer("pair_pbc", torch.tensor([k[2] for k in pairs], dtype=torch.bool).reshape(-1, 1))
        self.register_buffer("t_pair", _long([t[0] for t in terms]))
        self.register_buffer("t_out", _long([t[1] for t in terms]))
        for name, col in (("t_r02", 2), ("t_power", 3), ("t_start2", 4), ("t_end2", 5), ("t_weight", 7)):
            self.register_buffer(name, _f64([t[col] for t in terms]))
        self.register_buffer("t_cut", torch.tensor([t[6] for t in terms], dtype=torch.bool))
        # ---- combinations (args are geometric CVs)
        period = {c.name: c.period for c in cvs}
        comb = [c for c in cvs if c.kind == "combine"]
        rows = [(j, slot[a], co, of, pw, period[a]) for j, c in enumerate(comb)
                for a, co, of, pw in zip(*(c.parameters[k] for k in ("args", "coefficients", "offsets", "powers")))]
        self.n_combine = len(comb)
        self.register_buffer("c_id", _long([r[0] for r in rows]))
        self.register_buffer("c_arg", _long([r[1] for r in rows]))
        self.register_buffer("c_coef", _f64([r[2] for r in rows]))
        self.register_buffer("c_off", _f64([r[3] for r in rows]))
        self.register_buffer("c_pow", _f64([r[4] for r in rows]))
        self.register_buffer("c_period", _f64([r[5] for r in rows]))
        self.register_buffer("c_out", _long([slot[c.name] for c in comb]))

    def _vec(self, P: torch.Tensor, i: torch.Tensor, j: torch.Tensor, pbc: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        v = P.index_select(0, j) - P.index_select(0, i)
        if self.use_pbc:
            v = torch.where(pbc, mic(v, box), v)
        return v

    def forward(self, positions: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        x = positions.index_select(0, self.atoms)
        xe = x.index_select(0, self.e_atom)
        if self.unwrap:
            xr = x.index_select(0, self.e_ref)
            xe = torch.where(self.e_unwrap.unsqueeze(1), xr + mic(xe - xr, box), xe)
        w = self.e_w.to(x.dtype).unsqueeze(1)
        P = torch.zeros((self.n_points, 3), dtype=x.dtype, device=x.device).index_add(0, self.e_point, xe * w)
        s = torch.zeros((self.n_cv,), dtype=x.dtype, device=x.device)
        if self.n_distance > 0:
            p = self.distance_pts
            s = s.index_copy(0, self.distance_out, norm(self._vec(P, p[:, 0], p[:, 1], self.distance_pbc, box)))
        if self.n_angle > 0:
            p = self.angle_pts
            r1 = self._vec(P, p[:, 1], p[:, 0], self.angle_pbc, box)
            r2 = self._vec(P, p[:, 1], p[:, 2], self.angle_pbc, box)
            s = s.index_copy(0, self.angle_out, angle(r1, r2))
        if self.n_torsion > 0:
            p = self.torsion_pts
            b0 = self._vec(P, p[:, 0], p[:, 1], self.torsion_pbc, box)
            b1 = self._vec(P, p[:, 1], p[:, 2], self.torsion_pbc, box)
            b2 = self._vec(P, p[:, 2], p[:, 3], self.torsion_pbc, box)
            s = s.index_copy(0, self.torsion_out, torsion(b0, b1, b2))
        if self.n_pairs > 0:
            p = self.pair_pts
            v = self._vec(P, p[:, 0], p[:, 1], self.pair_pbc, box)
            r2 = (v * v).sum(-1).index_select(0, self.t_pair)
            start2, end2 = self.t_start2.to(x.dtype), self.t_end2.to(x.dtype)
            # Clip before powers: pairs beyond the cutoff cannot create inf * 0 in the backward pass.
            r2 = torch.where(self.t_cut, torch.minimum(r2, end2), r2)
            switch = 1.0 / (1.0 + torch.pow(r2 / self.t_r02.to(x.dtype), self.t_power.to(x.dtype)))
            width = torch.where(self.t_cut, end2 - start2, torch.ones_like(end2))
            t = torch.clamp((r2 - start2) / width, 0.0, 1.0)
            # Factored quintic is exactly zero at t=1, with zero first/second derivatives.
            taper = (1.0 - t).pow(3) * (1.0 + 3.0 * t + 6.0 * t * t)
            switch = switch * torch.where(self.t_cut, taper, torch.ones_like(taper))
            s = s.index_add(0, self.t_out, switch * self.t_weight.to(x.dtype))
        if self.n_msd > 0:
            parts: List[torch.Tensor] = []
            for blk in self.msd_blocks:
                parts.append(blk(x, box))
            msd = torch.cat(parts)                                   # float64
            if self.n_rmsd > 0:
                v = msd.index_select(0, self.rmsd_msd)
                v = torch.where(self.rmsd_sq, v, torch.sqrt(v))
                s = s.index_copy(0, self.rmsd_out, v.to(s.dtype))
            for i in range(len(self.path_out)):
                d = msd[self.path_off[i]:self.path_off[i] + self.path_n[i]]
                lam = self.path_lam[i]
                if self.path_z[i]:
                    val = -torch.logsumexp(-lam * d, 0) / lam            # = -(1/lam) ln sum e^{-lam (d - dmin)} + dmin
                else:
                    k = torch.arange(1, self.path_n[i] + 1, dtype=d.dtype, device=d.device)
                    val = (torch.softmax(-lam * d, 0) * k).sum()
                s = s.index_copy(0, self.path_out_t[i:i + 1], val.to(s.dtype).reshape(1))
        if self.n_combine > 0:
            d = periodic_wrap(s.index_select(0, self.c_arg) - self.c_off.to(s.dtype), self.c_period.to(s.dtype))
            term = self.c_coef.to(s.dtype) * torch.pow(d, self.c_pow.to(s.dtype))
            comb = torch.zeros((self.n_combine,), dtype=s.dtype, device=s.device).index_add(0, self.c_id, term)
            s = s.index_copy(0, self.c_out, comb)
        return s
