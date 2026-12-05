"""All CVs of a configuration in one TorchScript module (v0.3 §4.3 rules 1-5).

forward(positions (N, 3), box (3, 3)) -> s (n_cv,) in declaration order.
One index_select of the atoms the CVs use, one index_add for all point centers, batched distance/angle/torsion,
then the linear combinations. No .item(), no host sync, shapes fixed at construction (CUDA-Graph friendly).
Kernel count per step matters (each TorchForce call is a forward + autograd backward; RTX 5090 ledger,
experiments/2026-10-28_perf_ledger): when every point is a single atom the points are one direct gather of positions,
each distance / angle / torsion batch is one gather, and a configuration of one geometric kind in declaration order
returns its values without assembling s. These shortcuts give the same values as the general path.
"""
from typing import List

import numpy as np
import torch

from ...cv.pairs import pair_indices
from ...cv.selection import combine_depth, combine_order, derived_rows
from ...spec.cv import DERIVED_KINDS, POSITION_COMPONENTS, SS_KINDS
from .geometry import angle, mic, norm, periodic_wrap, torsion
from .hydration import HydrationBlock
from .steinhardt import SteinhardtBlock
from .rmsd import MSDBlock
from .cvpath import CVPathBlock
from .secondary import SecondaryBlock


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
    pos_comp: List[int]
    pos_pbc: List[bool]
    ss_out: List[int]
    hyd_out: List[int]
    st_out: List[int]
    comb_r0: List[int]       # combine layers (nested combine, docs/design_cvgraph.md S6): row / combine slices
    comb_r1: List[int]
    comb_k0: List[int]
    comb_k1: List[int]
    any_trig: bool           # some derived row is a trig row (cos / sin); False keeps the combine-only expression

    def __init__(self, cvs: list, masses, use_pbc: bool):
        """cvs: resolved CVSpecs (om_sampling.cv.resolve); masses: per-atom masses (dalton) of the System;
        use_pbc: the System is periodic and box vectors are passed (otherwise every pbc flag is ignored)."""
        super().__init__()
        self.names: List[str] = [c.name for c in cvs]
        self.n_cv = len(cvs)
        slot = {c.name: i for i, c in enumerate(cvs)}
        # ---- points (deduplicated) and their atom entries
        points, entries = {}, []  # key -> point id; entries (point, atom, previous atom, weight, unwrap)
        spans = {}                # point id -> (first entry index, number of entries)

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
                spans[p] = (len(entries), len(group))
                for i, (a, wa) in enumerate(zip(group, w)):   # ref = the previous atom (chaining, contract §1)
                    entries.append((p, a, group[max(i - 1, 0)], wa, key[2]))
            return points[key]

        kinds = {"distance": [], "angle": [], "torsion": []}
        pairs, terms = {}, []
        msd_defs, rmsd_rows, path_rows = {}, [], []  # rmsd / pathmsd (docs/rmsd_path.md)
        gyr_rows, pos_rows, ss_rows = [], [], []     # gyrate / position / secondary structure
        hyd_rows = []                                # hydration (docs/cv_hydration.md)
        st_rows = []                                 # q4 / q6 / local_q* (contract §1.5, design_steinhardt §6)
        dr_pairs, dr_rows = [], []                   # drmsd (docs/design_drmsd.md): pair terms, CVs
        for c in cvs:
            if c.kind in DERIVED_KINDS:
                continue
            if c.kind == "hydration":
                hyd_rows.append(c)
                continue
            if c.kind in ("q4", "q6", "local_q4", "local_q6"):
                st_rows.append(c)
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
            if c.kind in SS_KINDS:
                ss_rows.append(c)
                continue
            if c.kind == "drmsd":
                pbc = use_pbc and c.pbc
                for (a, b), d0 in zip(pair_indices(c), c.parameters["reference"]):
                    dr_pairs.append((point_id(a, "mass", False), point_id(b, "mass", False), pbc, d0, len(dr_rows)))
                dr_rows.append((slot[c.name], 1.0 / len(c.atoms), c.parameters["squared"]))
                continue
            pbc = use_pbc and c.pbc
            if c.kind == "gyrate":
                pid = point_id(tuple(c.atoms), c.parameters.get("center", "geometric"), pbc)
                e0, en = spans[pid]
                gyr_rows.append((pid, e0, en, slot[c.name]))
                continue
            if c.kind == "position":
                pid = point_id(c.atoms[0], c.parameters.get("center", "mass"), pbc)
                pos_rows.append((pid, POSITION_COMPONENTS.index(c.parameters["component"]), pbc, slot[c.name]))
                continue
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
        atoms = sorted({e[1] for e in entries} | {e[2] for e in entries} | {a for k in msd_defs for a in k[0]}
                       | {a for c in ss_rows for seg in c.parameters["segments"] for a in seg}
                       | {a for c in hyd_rows for group in c.atoms for a in group}
                       | {a for c in st_rows for group in c.atoms for a in group})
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
        # 2026-11-15 (user "A"): groups are made whole by PLUMED's chaining, X_i = X_0 + sum_{j<=i} mic(x_j - x_{j-1});
        # e_first = the entry index of the point's first atom, for the segmented prefix sum
        self.register_buffer("e_first", _long([spans[e[0]][0] for e in entries]))
        self.unwrap = bool(use_pbc and any(e[4] for e in entries))
        # atom-only fast path: every point is one atom (weight 1, no unwrap) -> P is one gather of positions, no
        # x / xe / index_add chain (fewer kernels per step; values identical: x * 1.0 and 0 + x are exact).
        # Entries are created one per point in point order, so then xe == P.
        self.direct = all(spans[pt][1] == 1 for pt in spans) and not self.unwrap
        self.register_buffer("p_atom", _long([entries[spans[pt][0]][1] for pt in range(len(points))]))
        self.need_x = bool(blocks) or bool(ss_rows) or bool(hyd_rows) or bool(st_rows) or not self.direct   # blocks index x (local)
        for k, rows in kinds.items():
            n = {"distance": 2, "angle": 3, "torsion": 4}[k]
            self.register_buffer(f"{k}_pts", _long([r[0] for r in rows]).reshape(-1, n))
            self.register_buffer(f"{k}_pbc", torch.tensor([r[1] for r in rows], dtype=torch.bool).reshape(-1, 1))
            self.register_buffer(f"{k}_out", _long([r[2] for r in rows]))
        self.n_distance, self.n_angle, self.n_torsion = (len(kinds[k]) for k in ("distance", "angle", "torsion"))
        # one geometric kind only, outputs in declaration order: s is that kind's values (no zeros + index_copy)
        geo = [k for k in ("distance", "angle", "torsion") if kinds[k]]
        only_geo = (len(geo) == 1 and not pairs and not msd_defs and not gyr_rows and not pos_rows and not ss_rows
                    and not hyd_rows and not st_rows and not dr_rows and not any(c.kind in DERIVED_KINDS for c in cvs))
        self.sole = geo[0] if only_geo and [r[2] for r in kinds[geo[0]]] == list(range(len(cvs))) else ""
        self.n_pairs = len(pairs)
        self.register_buffer("pair_pts", _long([k[:2] for k in pairs]).reshape(-1, 2))
        self.register_buffer("pair_pbc", torch.tensor([k[2] for k in pairs], dtype=torch.bool).reshape(-1, 1))
        self.register_buffer("t_pair", _long([t[0] for t in terms]))
        self.register_buffer("t_out", _long([t[1] for t in terms]))
        for name, col in (("t_r02", 2), ("t_power", 3), ("t_start2", 4), ("t_end2", 5), ("t_weight", 7)):
            self.register_buffer(name, _f64([t[col] for t in terms]))
            self.register_buffer(name + "_f32", _f64([t[col] for t in terms]).float())  # mixed precision: no cast per step
        self.register_buffer("t_cut", torch.tensor([t[6] for t in terms], dtype=torch.bool))
        self.any_cutoff = any(t[6] for t in terms)
        self.pair_identity = [t[0] for t in terms] == list(range(len(pairs)))
        self.n_drmsd = len(dr_rows)
        self.register_buffer("dr_pts", _long([d[:2] for d in dr_pairs]).reshape(-1, 2))
        self.register_buffer("dr_pbc", torch.tensor([d[2] for d in dr_pairs], dtype=torch.bool).reshape(-1, 1))
        self.register_buffer("dr_d0", _f64([d[3] for d in dr_pairs]))
        self.register_buffer("dr_cv", _long([d[4] for d in dr_pairs]))
        self.register_buffer("dr_scale", _f64([r[1] for r in dr_rows]))
        self.register_buffer("dr_sq", torch.tensor([r[2] for r in dr_rows], dtype=torch.bool))
        self.register_buffer("dr_out", _long([r[0] for r in dr_rows]))
        # ---- gyrate / position / secondary structure (docs/cv_gyrate_position_secondary.md)
        self.n_gyrate = len(gyr_rows)
        self.register_buffer("g_entry", _long([e for (_, e0, en, _) in gyr_rows for e in range(e0, e0 + en)]))
        self.register_buffer("g_cv", _long([j for j, (_, e0, en, _) in enumerate(gyr_rows) for _ in range(e0, e0 + en)]))
        self.register_buffer("g_pt", _long([r[0] for r in gyr_rows]))
        self.register_buffer("g_out", _long([r[3] for r in gyr_rows]))
        self.n_position = len(pos_rows)
        self.register_buffer("pos_pt", _long([r[0] for r in pos_rows]))
        self.pos_comp = [r[1] for r in pos_rows]       # python ints/bools: no host sync in forward
        self.pos_pbc = [r[2] for r in pos_rows]
        self.register_buffer("pos_comp_t", _long(self.pos_comp))
        self.register_buffer("pos_pbc_t", torch.tensor(self.pos_pbc, dtype=torch.bool).reshape(-1, 1))
        self.pos_any_pbc = any(self.pos_pbc)
        self.pos_all_pbc = bool(pos_rows) and all(self.pos_pbc)
        self.register_buffer("pos_out", _long([r[3] for r in pos_rows]))
        self.ss_blocks = torch.nn.ModuleList([
            SecondaryBlock([local[a] for seg in c.parameters["segments"] for a in seg],
                           c.kind, bool(use_pbc and c.pbc), c.parameters["type"], c.parameters["r_0"],
                           c.parameters["d_0"], c.parameters["nn"], c.parameters["mm"],
                           c.parameters["bondlength"], c.parameters.get("strands_cutoff", 0.0))
            for c in ss_rows])
        self.ss_out = [slot[c.name] for c in ss_rows]
        self.register_buffer("ss_out_t", _long(self.ss_out))            # device copy (no H2D in forward)
        self.hyd_blocks = torch.nn.ModuleList([
            HydrationBlock([local[a] for a in c.atoms[0]], [local[a] for a in c.atoms[1]], c.parameters["r_on"],
                           c.parameters["r_off"], bool(use_pbc and c.pbc))
            for c in hyd_rows])
        self.hyd_out = [slot[c.name] for c in hyd_rows]
        self.register_buffer("hyd_out_t", _long(self.hyd_out))
        self.st_blocks = torch.nn.ModuleList([
            SteinhardtBlock([local[a] for a in c.atoms[0]], [local[a] for a in c.atoms[-1]], c.atoms[0], c.atoms[-1],
                            int(c.kind[-1]), c.parameters["r0"], c.parameters["nn"], c.parameters["cutoff_start"],
                            c.parameters["cutoff"], bool(use_pbc and c.pbc),
                            tuple(c.parameters["local_" + k] for k in ("r0", "nn", "cutoff_start", "cutoff"))
                            if c.kind.startswith("local_") else None)
            for c in st_rows])
        self.st_out = [slot[c.name] for c in st_rows]
        self.register_buffer("st_out_t", _long(self.st_out))
        # ---- combinations. Since 2026-11-20 an argument may be a combine (docs/design_cvgraph.md S6): combines are
        # evaluated layer by layer (depth 0 = only non-combine arguments); a non-nested configuration is one layer,
        # in declaration order, i.e. exactly the former single pass.
        period = {c.name: c.period for c in cvs}
        comb = combine_order(cvs)
        depth = combine_depth(cvs)
        rows, c_layer, paths = [], [], []
        self.comb_r0, self.comb_r1, self.comb_k0, self.comb_k1 = [], [], [], []
        for L, d in enumerate(sorted({depth[c.name] for c in comb})):
            layer = [c for c in comb if depth[c.name] == d and c.kind != "cvpath"]
            self.comb_r0.append(len(rows))
            self.comb_k0.append(len(c_layer))
            for j, c in enumerate(layer):          # j: index within the layer
                rows += [(j, slot[a], co, of, pw, period[a], fn) for a, co, of, pw, fn in derived_rows(c)]
                c_layer.append(c)
            self.comb_r1.append(len(rows))
            self.comb_k1.append(len(c_layer))
            for c in comb:                         # cvpath CVs of this depth (B2): after the layer's rows
                if depth[c.name] == d and c.kind == "cvpath":
                    p = c.parameters
                    paths.append(CVPathBlock([slot[a] for a in p["args"]], p["frames"], p["coefficients"],
                                             [period[a] for a in p["args"]], p["lambda"], p["component"], L,
                                             slot[c.name]))
        self.cp_blocks = torch.nn.ModuleList(paths)
        comb = c_layer
        self.n_combine = len(comb)
        self.register_buffer("c_id", _long([r[0] for r in rows]))
        self.register_buffer("c_arg", _long([r[1] for r in rows]))
        self.register_buffer("c_coef", _f64([r[2] for r in rows]))
        self.register_buffer("c_off", _f64([r[3] for r in rows]))
        self.register_buffer("c_pow", _f64([r[4] for r in rows]))
        self.register_buffer("c_period", _f64([r[5] for r in rows]))
        # trig rows (kind trig, docs/design_ptp1b_base.md §1): c * cos / sin(n * d); masks as float64 so the
        # combine rows keep their exact value (term = combine term * 1 + 0)
        self.any_trig = any(r[6] != 0 for r in rows)
        self.register_buffer("c_is_pow", _f64([1.0 if r[6] == 0 else 0.0 for r in rows]))
        self.register_buffer("c_is_cos", _f64([1.0 if r[6] == 1 else 0.0 for r in rows]))
        self.register_buffer("c_is_sin", _f64([1.0 if r[6] == 2 else 0.0 for r in rows]))
        self.register_buffer("c_out", _long([slot[c.name] for c in comb]))

    def _vec(self, P: torch.Tensor, i: torch.Tensor, j: torch.Tensor, pbc: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        v = P.index_select(0, j) - P.index_select(0, i)
        if self.use_pbc:
            v = torch.where(pbc, mic(v, box), v)
        return v

    def _bonds(self, P: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
        """All points of a batch of distance / angle / torsion in one gather -> (n, k, 3)."""
        k = pts.shape[1]
        return P.index_select(0, pts.reshape(-1)).reshape(-1, k, 3)

    def _mic_rows(self, v: torch.Tensor, pbc: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        """v (n, m, 3): minimum image of every vector where the CV's pbc flag (n, 1) is set."""
        if not self.use_pbc:
            return v
        m = v.shape[1]
        return torch.where(pbc.unsqueeze(2), mic(v.reshape(-1, 3), box).reshape(-1, m, 3), v)

    def forward(self, positions: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        if self.need_x:
            x = positions.index_select(0, self.atoms)
        else:
            x = positions
        if self.direct:
            P = positions.index_select(0, self.p_atom)
            xe = P
        else:
            xe = x.index_select(0, self.e_atom)
            if self.unwrap:             # chaining (contract §1): segmented prefix sum of the minimum-imaged steps,
                xr = x.index_select(0, self.e_ref)          # in float64 (the cumsum runs over all groups' entries)
                step = torch.where(self.e_unwrap.unsqueeze(1), mic(xe - xr, box), torch.zeros_like(xe)).to(torch.float64)
                cs = torch.cumsum(step, 0)
                x0 = xe.index_select(0, self.e_first).to(torch.float64)
                xc = x0 + cs - cs.index_select(0, self.e_first)       # the first entry's step is mic(0) = 0
                xe = torch.where(self.e_unwrap.unsqueeze(1), xc.to(xe.dtype), xe)
            w = self.e_w.to(x.dtype).unsqueeze(1)
            P = torch.zeros((self.n_points, 3), dtype=x.dtype, device=x.device).index_add(0, self.e_point, xe * w)
        s = torch.zeros((0,), dtype=positions.dtype, device=positions.device)
        if self.sole == "":
            s = torch.zeros((self.n_cv,), dtype=positions.dtype, device=positions.device)
        if self.n_distance > 0:
            Q = self._bonds(P, self.distance_pts)
            v = self._mic_rows(Q[:, 1:2] - Q[:, 0:1], self.distance_pbc, box)
            val = norm(v.squeeze(1))
            if self.sole == "distance":
                return val
            s = s.index_copy(0, self.distance_out, val)
        if self.n_angle > 0:
            Q = self._bonds(P, self.angle_pts)
            r = self._mic_rows(Q[:, 0::2] - Q[:, 1:2], self.angle_pbc, box)    # r1 = p0 - p1, r2 = p2 - p1
            r12 = r.unbind(1)
            val = angle(r12[0], r12[1])
            if self.sole == "angle":
                return val
            s = s.index_copy(0, self.angle_out, val)
        if self.n_torsion > 0:
            Q = self._bonds(P, self.torsion_pts)
            b = self._mic_rows(Q[:, 1:] - Q[:, :-1], self.torsion_pbc, box).unbind(1)    # b0, b1, b2
            val = torsion(b[0], b[1], b[2])
            if self.sole == "torsion":
                return val
            s = s.index_copy(0, self.torsion_out, val)
        if self.n_pairs > 0:
            p = self.pair_pts
            v = self._vec(P, p[:, 0], p[:, 1], self.pair_pbc, box)
            r2 = (v * v).sum(-1)
            if not self.pair_identity:
                r2 = r2.index_select(0, self.t_pair)
            f32 = P.dtype == torch.float32
            r02 = self.t_r02_f32 if f32 else self.t_r02.to(P.dtype)
            power = self.t_power_f32 if f32 else self.t_power.to(P.dtype)
            weight = self.t_weight_f32 if f32 else self.t_weight.to(P.dtype)
            # Clip before powers: pairs beyond the cutoff cannot create inf * 0 in the backward pass.
            if self.any_cutoff:
                start2 = self.t_start2_f32 if f32 else self.t_start2.to(P.dtype)
                end2 = self.t_end2_f32 if f32 else self.t_end2.to(P.dtype)
                r2 = torch.where(self.t_cut, torch.minimum(r2, end2), r2)
                switch = 1.0 / (1.0 + torch.pow(r2 / r02, power))
                width = torch.where(self.t_cut, end2 - start2, torch.ones_like(end2))
                t = torch.clamp((r2 - start2) / width, 0.0, 1.0)
                # Factored quintic is exactly zero at t=1, with zero first/second derivatives.
                taper = (1.0 - t).pow(3) * (1.0 + 3.0 * t + 6.0 * t * t)
                switch = switch * torch.where(self.t_cut, taper, torch.ones_like(taper))
            else:
                switch = 1.0 / (1.0 + torch.pow(r2 / r02, power))
            s = s.index_add(0, self.t_out, switch * weight)
        if self.n_drmsd > 0:                # docs/design_drmsd.md: sqrt(mean (r - d0)^2), float64 sums
            p = self.dr_pts
            r = norm(self._vec(P, p[:, 0], p[:, 1], self.dr_pbc, box)).to(torch.float64)
            dd = r - self.dr_d0
            msd = torch.zeros((self.n_drmsd,), dtype=torch.float64, device=r.device).index_add(0, self.dr_cv, dd * dd)
            msd = msd * self.dr_scale
            pos = msd > 0.0
            # sqrt of 1 where msd == 0: no inf * 0 in the backward pass; value and gradient 0 there (contract)
            root = torch.sqrt(torch.where(pos, msd, torch.ones_like(msd)))
            val = torch.where(self.dr_sq, msd, torch.where(pos, root, torch.zeros_like(msd)))
            s = s.index_copy(0, self.dr_out, val.to(s.dtype))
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
        if self.n_gyrate > 0:
            # Rg^2 = sum_i w_i |x_i - c|^2 with the point's normalised weights (docs/cv_gyrate_position_secondary.md)
            d = xe.index_select(0, self.g_entry) - P.index_select(0, self.g_pt).index_select(0, self.g_cv)
            w = self.e_w.index_select(0, self.g_entry).to(x.dtype).unsqueeze(1)
            r2 = (w * d * d).sum(-1)
            val = torch.zeros((self.n_gyrate,), dtype=x.dtype, device=x.device).index_add(0, self.g_cv, r2).sqrt()
            s = s.index_copy(0, self.g_out, val)
        if self.n_position > 0:
            # Keep indices as device tensors: P[pos_pt[j]] converts a CUDA scalar index to a host integer,
            # synchronizing every component and invalidating CUDA Graph capture. One batched gather also avoids
            # rebuilding s (and its backward buffers) for each component.
            p = P.index_select(0, self.pos_pt)
            if self.pos_any_pbc:                         # PLUMED POSITION: minimum image against the origin
                imaged = mic(p, box)
                p = imaged if self.pos_all_pbc else torch.where(self.pos_pbc_t, imaged, p)
            val = p.gather(1, self.pos_comp_t.unsqueeze(1)).squeeze(1)
            s = s.index_copy(0, self.pos_out, val)
        if len(self.ss_blocks) > 0:
            vals: List[torch.Tensor] = []
            for blk in self.ss_blocks:
                vals.append(blk(x, box).reshape(1))
            s = s.index_copy(0, self.ss_out_t, torch.cat(vals).to(s.dtype))
        if len(self.hyd_blocks) > 0:
            hyd: List[torch.Tensor] = []
            for blk in self.hyd_blocks:
                hyd.append(blk(x, box).reshape(1))
            s = s.index_copy(0, self.hyd_out_t, torch.cat(hyd).to(s.dtype))
        if len(self.st_blocks) > 0:
            stv: List[torch.Tensor] = []
            for blk in self.st_blocks:
                stv.append(blk(x, box).reshape(1))
            s = s.index_copy(0, self.st_out_t, torch.cat(stv).to(s.dtype))
        if len(self.comb_r0) > 0:
            for L in range(len(self.comb_r0)):      # layers in depth order (one layer unless combines are nested)
                r0, nr = self.comb_r0[L], self.comb_r1[L] - self.comb_r0[L]
                k0, nk = self.comb_k0[L], self.comb_k1[L] - self.comb_k0[L]
                if nk == 0:                         # a layer of cvpath CVs only
                    s = self._cvpaths(s, L)
                    continue
                d = periodic_wrap(s.index_select(0, self.c_arg.narrow(0, r0, nr)) - self.c_off.narrow(0, r0, nr).to(s.dtype),
                                  self.c_period.narrow(0, r0, nr).to(s.dtype))
                pw = self.c_pow.narrow(0, r0, nr).to(s.dtype)
                if self.any_trig:
                    ip = self.c_is_pow.narrow(0, r0, nr).to(s.dtype)
                    # pow on 1 for trig rows: no NaN / inf (a non-integer multiplier of a negative d) whose zero
                    # gradient would still poison the backward pass
                    f = (torch.pow(d * ip + (1.0 - ip), pw) * ip
                         + torch.cos(pw * d) * self.c_is_cos.narrow(0, r0, nr).to(s.dtype)
                         + torch.sin(pw * d) * self.c_is_sin.narrow(0, r0, nr).to(s.dtype))
                    term = self.c_coef.narrow(0, r0, nr).to(s.dtype) * f
                else:
                    term = self.c_coef.narrow(0, r0, nr).to(s.dtype) * torch.pow(d, pw)
                comb = torch.zeros((nk,), dtype=s.dtype, device=s.device).index_add(0, self.c_id.narrow(0, r0, nr), term)
                s = s.index_copy(0, self.c_out.narrow(0, k0, nk), comb)
                s = self._cvpaths(s, L)
        return s

    def _cvpaths(self, s: torch.Tensor, L: int) -> torch.Tensor:
        """The cvpath CVs of derived layer L (B2); s unchanged when there are none."""
        for blk in self.cp_blocks:              # output slots are buffers: no host -> device copy (CUDA Graphs)
            if blk.layer == L:
                s = s.index_copy(0, blk.out_t, blk(s).reshape(1).to(s.dtype))
        return s
