"""All CVs of a configuration in one TorchScript module (v0.3 §4.3 rules 1-5).

forward(positions (N, 3), box (3, 3)) -> s (n_cv,) in declaration order.
One index_select of the atoms the CVs use, one index_add for all point centers, batched distance/angle/torsion,
then the linear combinations. No .item(), no host sync, shapes fixed at construction (CUDA-Graph friendly).
"""
from typing import List

import numpy as np
import torch

from .geometry import angle, mic, norm, periodic_wrap, torsion


def _long(x) -> torch.Tensor:
    return torch.tensor(np.asarray(x, dtype=np.int64).reshape(-1), dtype=torch.long)


def _f64(x) -> torch.Tensor:
    return torch.tensor(np.asarray(x, dtype=np.float64).reshape(-1), dtype=torch.float64)


class CVSet(torch.nn.Module):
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
        for c in cvs:
            if c.kind == "combine":
                continue
            pbc = use_pbc and c.pbc
            pts = [point_id(e, c.parameters.get("center", "mass"), pbc) for e in c.atoms]
            kinds[c.kind].append((pts, pbc, slot[c.name]))
        atoms = sorted({e[1] for e in entries} | {e[2] for e in entries})
        local = {a: i for i, a in enumerate(atoms)}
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
        if self.n_combine > 0:
            d = periodic_wrap(s.index_select(0, self.c_arg) - self.c_off.to(s.dtype), self.c_period.to(s.dtype))
            term = self.c_coef.to(s.dtype) * torch.pow(d, self.c_pow.to(s.dtype))
            comb = torch.zeros((self.n_combine,), dtype=s.dtype, device=s.device).index_add(0, self.c_id, term)
            s = s.index_copy(0, self.c_out, comb)
        return s
