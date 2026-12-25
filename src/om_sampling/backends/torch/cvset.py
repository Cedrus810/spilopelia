"""All CVs of a configuration in one TorchScript module (v0.3 §4.3 rules 1-5).

forward(positions (N, 3), box (3, 3)) -> s (n_cv,) in declaration order.
One index_select of the atoms the CVs use, one index_add for all point centers, batched distance/angle/torsion,
then the linear combinations. No .item(), no host sync, shapes fixed at construction (CUDA-Graph friendly).
Kernel count per step matters (each TorchForce call is a forward + autograd backward; RTX 5090 ledger,
experiments/2026-10-28_perf_ledger): when every point is a single atom the points are one direct gather of positions,
each distance / angle / torsion batch is one gather, and a configuration of one geometric kind in declaration order
returns its values without assembling s. These shortcuts give the same values as the general path.
"""
import math
from typing import List

import numpy as np
import torch

from ...cv.pairs import pair_indices
from ...cv.selection import combine_depth, combine_order, derived_rows, dh_constants, dh_pairs
from ...spec.cv import (CELL_COMPONENTS, MIN_DISTANCE_TYPES, DERIVED_KINDS, GYRATION_TYPES, MODEL_KINDS, TERMINAL_KINDS, POSITION_COMPONENTS, PUCKER_COMPONENTS, SS_KINDS,
                        VEC_COMPONENTS, VEC_KINDS)
from .geometry import angle, mic, norm, periodic_wrap, torsion
from .bridge2 import Bridge2Block
from .graph import GraphBlock, PIVBlock
from .match import SiteMatchBlock, SprintBlock
from .wire import LigandPoseBlock, WaterWireBlock
from .hydration import HydrationBlock
from .pocket import PocketBlock
from .steinhardt import SteinhardtBlock
from .rmsd import MSDBlock
from .cvpath import CVPathBlock
from .secondary import SecondaryBlock
from .pca import PCABlock
from .custom_cv import CustomBlock
from .model_cv import ModelBlock, load_model


def _long(x) -> torch.Tensor:
    return torch.tensor(np.asarray(x, dtype=np.int64).reshape(-1), dtype=torch.long)


def _f64(x) -> torch.Tensor:
    return torch.tensor(np.asarray(x, dtype=np.float64).reshape(-1), dtype=torch.float64)


BLOCK_KINDS = ("bridge2", "cavity_volume", "pocket_water", "graph_heat_trace", "graph_fiedler", "piv", "site_match", "sprint", "water_wire", "ligand_pose")


def _block(c, g, pbc: bool):
    """the module of a BLOCK_KINDS CV; g = its atom groups as local indices"""
    p = c.parameters
    if c.kind == "bridge2":
        return Bridge2Block(g[0], g[1], g[2], p["r_on"], p["r_off"], p["rw_on"], p["rw_off"], p["max_waters"], pbc)
    if c.kind in ("cavity_volume", "pocket_water"):
        return PocketBlock(g[:3], g[3], g[4] if c.kind == "pocket_water" else [], p, pbc)
    if c.kind == "piv":
        return PIVBlock(g[0], g[1], p["r_on"], p["r_off"], p.get("power", 0), p.get("rank", 0), pbc)
    if c.kind == "site_match":
        return SiteMatchBlock(g[:-1], g[-1], p["r_on"], p["r_off"], p["strength"], p["max_atoms"], pbc)
    if c.kind == "water_wire":
        return WaterWireBlock(g[0], g[1], g[2], p["r_on"], p["r_off"], p["r0"], p["smooth"], p["beta"], p["hop"], p["max_links"], p["max_atoms"], pbc)
    if c.kind == "ligand_pose":
        i, j = p.get("vector", (0, 0))
        return LigandPoseBlock(g[:3], g[3], p["component"], i, j, p.get("reference", ()), p.get("permutations", (tuple(range(len(g[3]))),)),
                               p.get("sharpness", 0.0), pbc)
    if c.kind == "sprint":
        return SprintBlock(g, p["r_on"], p["r_off"], p["component"], p.get("index", 1), pbc)
    return GraphBlock(g, p["r_on"], p["r_off"], p.get("t", 0.0), c.kind == "graph_fiedler", pbc)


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
    pca_out: List[int]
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
        pca_rows = []                                # pca_projection (TODOLIST 1215 H101)
        br2_rows = []                                # BLOCK_KINDS (T142-T144): one module per CV on the gathered atoms
        hyd_rows = []                                # hydration (docs/cv_hydration.md)
        st_rows = []                                 # q4 / q6 / local_q* (contract §1.5, design_steinhardt §6)
        dr_pairs, dr_rows = [], []                   # drmsd (docs/design_drmsd.md): pair terms, CVs
        vec_rows = {"displacement": [], "axis_projection": [], "vector_angle": [], "plane_distance": [],
                    "plane_angle": []}   # TODOLIST 1215 H3 (spec/cv.py)
        dip_rows = []                                # dipole (TODOLIST 1215 H14): entries of a whole-made group
        pd_rows = []                                 # point_distance (H56): (pid, point, component, pbc, slot)
        br_pairs, br_g = [], []                      # bridge (H51): pairs (pid x, pid k, pbc, r0^2, nn/2, side, g)
        cy_rows = []                                 # cylinder_count (H50): (pid a, pid b, pid s, pbc, R, w, slot)
        hb_rows = []                                 # hbond_count (H89): (pid D, pid H, pid A, pbc, r0^2, nn/2, th0, w, slot)
        cm_rows = []                                 # contactmap_dist (H71): (pid a, pid b, pbc, r0^2, nn/2, ref, w, slot)
        mnd_rows = []                                # min_distance (H102): (pid a, pid b, pbc, slot)
        mnd_cv = {}                                  # min_distance: slot -> (type index, beta)
        nq_rows = []                                 # native_q (TODOLIST 1215 H43): (pid a, pid b, pbc, r0, beta, lam, 1/N, slot)
        cell_rows = []                               # cell (TODOLIST 1215 H37): (component index, slot)
        dh_rows = []                                 # dhenergy (TODOLIST 1215 H31): (pid a, pid b, pbc, C q q, k, slot)
        ab_rows = []                                 # alphabeta (H112): (4 point ids, pbc, ref, coefficient, slot)
        dc_rows = []                                 # dihcor (TODOLIST 1215 H14): (8 point ids, pbc, CV slot)
        gs_rows = []                                 # gyration_shape (TODOLIST 1215 H20): (pid, e0, en, type, W, slot)
        pk_rows = {5: [], 6: []}                     # puckering (TODOLIST 1215 H14): (entry ids, component, slot)
        for c in cvs:
            if c.kind in DERIVED_KINDS or c.kind in TERMINAL_KINDS:
                continue
            if c.kind in BLOCK_KINDS:
                br2_rows.append(c)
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
            if c.kind == "pca_projection":
                if len(c.atoms) != len(c.parameters["reference"]):
                    raise ValueError(f"CV {c.name}: {len(c.atoms)} atoms, reference has {len(c.parameters['reference'])}")
                pca_rows.append(c)
                continue
            if c.kind == "drmsd":
                pbc = use_pbc and c.pbc
                for (a, b), d0 in zip(pair_indices(c), c.parameters["reference"]):
                    dr_pairs.append((point_id(a, "mass", False), point_id(b, "mass", False), pbc, d0, len(dr_rows)))
                dr_rows.append((slot[c.name], 1.0 / len(c.atoms), c.parameters["squared"]))
                continue
            pbc = use_pbc and c.pbc
            if c.kind == "gyration_shape":
                cen = c.parameters.get("center", "geometric")
                pid = point_id(tuple(c.atoms), cen, pbc)
                e0, en = spans[pid]
                W = float(en) if cen == "geometric" else float(sum(masses[a] for a in c.atoms))
                gs_rows.append((pid, e0, en, GYRATION_TYPES.index(c.parameters["type"]), W, slot[c.name]))
                continue
            if c.kind == "puckering":
                pid = point_id(tuple(c.atoms), "geometric", pbc)
                e0, en = spans[pid]
                pk_rows[en].append((list(range(e0, e0 + en)), PUCKER_COMPONENTS[en].index(c.parameters["component"]),
                                    slot[c.name]))
                continue
            if c.kind == "point_distance":
                p = c.parameters
                pd_rows.append((point_id(c.atoms[0], p.get("center", "mass"), pbc), p["point"],
                                ("norm", "x", "y", "z").index(p["component"]), pbc, slot[c.name]))
                continue
            if c.kind == "bridge":
                p = c.parameters
                A, B, K = c.atoms
                for k in K:
                    g = len(br_g)
                    br_g.append(slot[c.name])
                    for side, grp, r0 in ((0, A, p["r0_a"]), (1, B, p["r0_b"])):
                        for a in grp:
                            if a != k:
                                br_pairs.append((point_id(a, "mass", False), point_id(k, "mass", False), pbc,
                                                 r0 * r0, p["nn"] // 2, side, g))
                continue
            if c.kind == "cylinder_count":
                p = c.parameters
                cen = p.get("center", "mass")
                pa_, pb_ = point_id(c.atoms[0], cen, pbc), point_id(c.atoms[1], cen, pbc)
                for a in c.atoms[2]:
                    cy_rows.append((pa_, pb_, point_id(a, "mass", False), pbc, p["radius"], p["width"], slot[c.name]))
                continue
            if c.kind == "hbond_count":
                p = c.parameters
                for d_, h_ in c.atoms[0]:
                    for a_ in c.atoms[1]:
                        if a_ != d_ and a_ != h_:
                            hb_rows.append((point_id(d_, "mass", False), point_id(h_, "mass", False),
                                            point_id(a_, "mass", False), pbc, p["r0"] ** 2, float(p["nn"] // 2),
                                            p["theta0"], p["width"], slot[c.name]))
                continue
            if c.kind == "contactmap_dist":
                p = c.parameters
                for (a, b), ref, w in zip(c.atoms, p["reference"], p["weights"]):
                    cm_rows.append((point_id(a, "mass", False), point_id(b, "mass", False), pbc, p["r0"] ** 2,
                                    float(p["nn"] // 2), ref, w, slot[c.name]))
                continue
            if c.kind == "min_distance":
                for a in c.atoms[0]:
                    for b in c.atoms[1]:
                        mnd_rows.append((point_id(a, "mass", False), point_id(b, "mass", False), pbc, slot[c.name]))
                mnd_cv[slot[c.name]] = (MIN_DISTANCE_TYPES.index(c.parameters["type"]), c.parameters["beta"])
                continue
            if c.kind == "native_q":
                p = c.parameters
                for (a, b), r0 in zip(c.atoms, p["reference"]):
                    nq_rows.append((point_id(a, "mass", False), point_id(b, "mass", False), pbc, r0, p["beta"],
                                    p["lambda"], 1.0 / len(c.atoms), slot[c.name]))
                continue
            if c.kind == "cell":
                cell_rows.append((CELL_COMPONENTS.index(c.parameters["component"]), slot[c.name]))
                continue
            if c.kind == "dhenergy":
                if c.parameters.get("charges") is None:
                    raise ValueError(f"CV {c.name}: dhenergy charges missing (PathABias fills them from the System)")
                C, kk = dh_constants(c)
                q = c.parameters["charges"]
                for a, b, i, j in dh_pairs(c):
                    dh_rows.append((point_id(a, "mass", False), point_id(b, "mass", False), pbc, C * q[i] * q[j], kk,
                                    slot[c.name]))
                continue
            if c.kind == "alphabeta":
                for t, ref, cf in zip(c.atoms, c.parameters["reference"], c.parameters["coefficient"]):
                    ab_rows.append(([point_id(a, "mass", pbc) for a in t], pbc, ref, cf, slot[c.name]))
                continue
            if c.kind == "dihcor":
                for t in c.atoms:
                    dc_rows.append(([point_id(a, "mass", pbc) for a in t], pbc, slot[c.name]))
                continue
            if c.kind == "dipole":
                if c.parameters.get("charges") is None:
                    raise ValueError(f"CV {c.name}: dipole charges missing (PathABias fills them from the System)")
                pid = point_id(tuple(c.atoms), "geometric", pbc)
                e0, en = spans[pid]
                q = np.asarray(c.parameters["charges"], dtype=np.float64)
                dip_rows.append((e0, en, q - q.mean(), ("norm", "x", "y", "z").index(c.parameters["component"]),
                                 slot[c.name]))
                continue
            if c.kind == "gyrate":
                pid = point_id(tuple(c.atoms), c.parameters.get("center", "geometric"), pbc)
                e0, en = spans[pid]
                gyr_rows.append((pid, e0, en, slot[c.name]))
                continue
            if c.kind in VEC_KINDS:
                pids = [point_id(e, c.parameters.get("center", "mass"), pbc) for e in c.atoms]
                vec_rows[c.kind].append((pids, VEC_COMPONENTS[c.kind].index(c.parameters["component"]), pbc,
                                         slot[c.name]))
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
                       | {a for c in pca_rows for a in c.atoms}
                       | {a for c in hyd_rows for group in c.atoms for a in group}
                       | {a for c in br2_rows for g in c.atoms for a in ((g,) if isinstance(g, int) else g)}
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
        self.need_x = bool(blocks) or bool(ss_rows) or bool(hyd_rows) or bool(br2_rows) or bool(st_rows) or not self.direct   # blocks index x (local)
        for k, rows in kinds.items():
            n = {"distance": 2, "angle": 3, "torsion": 4}[k]
            self.register_buffer(f"{k}_pts", _long([r[0] for r in rows]).reshape(-1, n))
            self.register_buffer(f"{k}_pbc", torch.tensor([r[1] for r in rows], dtype=torch.bool).reshape(-1, 1))
            self.register_buffer(f"{k}_out", _long([r[2] for r in rows]))
        self.n_distance, self.n_angle, self.n_torsion = (len(kinds[k]) for k in ("distance", "angle", "torsion"))
        # one geometric kind only, outputs in declaration order: s is that kind's values (no zeros + index_copy)
        geo = [k for k in ("distance", "angle", "torsion") if kinds[k]]
        only_geo = (len(geo) == 1 and not pairs and not msd_defs and not gyr_rows and not pos_rows and not ss_rows and not pca_rows
                    and not hyd_rows and not br2_rows and not st_rows and not dr_rows and not any(c.kind in DERIVED_KINDS or c.kind in TERMINAL_KINDS or c.kind in VEC_KINDS
                                        or c.kind in ("dipole", "dihcor", "puckering", "gyration_shape", "dhenergy", "cell", "native_q", "cylinder_count", "bridge", "point_distance", "contactmap_dist", "hbond_count", "min_distance", "alphabeta")
                                        for c in cvs))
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
        self.n_gs = len(gs_rows)
        self.register_buffer("gs_entry", _long([e for (_, e0, en, _, _, _) in gs_rows for e in range(e0, e0 + en)]))
        self.register_buffer("gs_cv", _long([j for j, (_, e0, en, _, _, _) in enumerate(gs_rows) for _ in range(en)]))
        self.register_buffer("gs_pt", _long([r[0] for r in gs_rows]))
        self.register_buffer("gs_type", _long([r[3] for r in gs_rows]))
        self.register_buffer("gs_W", _f64([r[4] for r in gs_rows]))
        self.register_buffer("gs_out", _long([r[5] for r in gs_rows]))
        self.n_pk5, self.n_pk6 = len(pk_rows[5]), len(pk_rows[6])
        for k in (5, 6):
            self.register_buffer(f"pk{k}_entry", _long([r[0] for r in pk_rows[k]]).reshape(-1, k))
            self.register_buffer(f"pk{k}_comp", _long([r[1] for r in pk_rows[k]]))
            self.register_buffer(f"pk{k}_out", _long([r[2] for r in pk_rows[k]]))
        j6 = np.arange(6)
        self.register_buffer("pk_s2", _f64(np.sin(2 * np.pi * j6 / 6)))
        self.register_buffer("pk_c2", _f64(np.cos(2 * np.pi * j6 / 6)))
        self.register_buffer("pk_s4", _f64(np.sin(4 * np.pi * j6 / 6)))
        self.register_buffer("pk_c4", _f64(np.cos(4 * np.pi * j6 / 6)))
        self.register_buffer("pk_alt", _f64((-1.0) ** j6))
        self.n_ab = len(ab_rows)
        self.register_buffer("ab_pts", _long([r[0] for r in ab_rows]).reshape(-1, 4))
        self.register_buffer("ab_pbc", torch.tensor([r[1] for r in ab_rows], dtype=torch.bool).reshape(-1, 1))
        self.register_buffer("ab_ref", _f64([r[2] for r in ab_rows]))
        self.register_buffer("ab_cf", _f64([r[3] for r in ab_rows]))
        ab_slots = sorted({r[4] for r in ab_rows})
        self.register_buffer("ab_slots", _long(ab_slots))
        self.register_buffer("ab_seg", _long([ab_slots.index(r[4]) for r in ab_rows]))
        self.n_dc = len(dc_rows)
        self.register_buffer("dc_pts", _long([r[0] for r in dc_rows]).reshape(-1, 8))
        self.register_buffer("dc_pbc", torch.tensor([r[1] for r in dc_rows], dtype=torch.bool).reshape(-1, 1))
        dc_slots = sorted({r[2] for r in dc_rows})                 # output slots, fixed at construction (no unique()
        self.register_buffer("dc_slots", _long(dc_slots))          # in forward: CUDA Graph friendly)
        self.register_buffer("dc_seg", _long([dc_slots.index(r[2]) for r in dc_rows]))
        self.n_pd = len(pd_rows)
        self.register_buffer("pd_pt", _long([r[0] for r in pd_rows]))
        self.register_buffer("pd_xyz", _f64([r[1] for r in pd_rows]).reshape(-1, 3))
        self.register_buffer("pd_comp", _long([r[2] for r in pd_rows]))
        self.register_buffer("pd_pbc", torch.tensor([r[3] for r in pd_rows], dtype=torch.bool).reshape(-1, 1))
        self.register_buffer("pd_out", _long([r[4] for r in pd_rows]))
        self.n_br = len(br_g)
        self.register_buffer("br_pts", _long([r[:2] for r in br_pairs]).reshape(-1, 2))
        self.register_buffer("br_pbc", torch.tensor([r[2] for r in br_pairs], dtype=torch.bool).reshape(-1, 1))
        self.register_buffer("br_r02", _f64([r[3] for r in br_pairs]))
        self.register_buffer("br_pow", _f64([float(r[4]) for r in br_pairs]))
        self.register_buffer("br_a", torch.tensor([r[5] == 0 for r in br_pairs], dtype=torch.bool))
        self.register_buffer("br_pg", _long([r[6] for r in br_pairs]))
        br_slots = sorted(set(br_g))
        self.register_buffer("br_slots", _long(br_slots))
        self.register_buffer("br_seg", _long([br_slots.index(v) for v in br_g]))
        self.n_cy = len(cy_rows)
        self.register_buffer("cy_pts", _long([r[:3] for r in cy_rows]).reshape(-1, 3))
        self.register_buffer("cy_pbc", torch.tensor([r[3] for r in cy_rows], dtype=torch.bool).reshape(-1, 1))
        self.register_buffer("cy_R", _f64([r[4] for r in cy_rows]))
        self.register_buffer("cy_w", _f64([r[5] for r in cy_rows]))
        cy_slots = sorted({r[6] for r in cy_rows})
        self.register_buffer("cy_slots", _long(cy_slots))
        self.register_buffer("cy_seg", _long([cy_slots.index(r[6]) for r in cy_rows]))
        self.n_hb = len(hb_rows)
        self.register_buffer("hb_pts", _long([r[:3] for r in hb_rows]).reshape(-1, 3))
        self.register_buffer("hb_pbc", torch.tensor([r[3] for r in hb_rows], dtype=torch.bool).reshape(-1, 1))
        for k, col in (("hb_r02", 4), ("hb_pow", 5), ("hb_th0", 6), ("hb_w", 7)):
            self.register_buffer(k, _f64([r[col] for r in hb_rows]))
        hb_slots = sorted({r[8] for r in hb_rows})
        self.register_buffer("hb_slots", _long(hb_slots))
        self.register_buffer("hb_seg", _long([hb_slots.index(r[8]) for r in hb_rows]))
        self.n_cm = len(cm_rows)
        self.register_buffer("cm_pts", _long([r[:2] for r in cm_rows]).reshape(-1, 2))
        self.register_buffer("cm_pbc", torch.tensor([r[2] for r in cm_rows], dtype=torch.bool).reshape(-1, 1))
        for k, col in (("cm_r02", 3), ("cm_pow", 4), ("cm_ref", 5), ("cm_w", 6)):
            self.register_buffer(k, _f64([r[col] for r in cm_rows]))
        cm_slots = sorted({r[7] for r in cm_rows})
        self.register_buffer("cm_slots", _long(cm_slots))
        self.register_buffer("cm_seg", _long([cm_slots.index(r[7]) for r in cm_rows]))
        self.n_mnd = len(mnd_rows)
        self.register_buffer("mnd_pts", _long([r[:2] for r in mnd_rows]).reshape(-1, 2))
        self.register_buffer("mnd_pbc", torch.tensor([r[2] for r in mnd_rows], dtype=torch.bool).reshape(-1, 1))
        mnd_slots = sorted(mnd_cv)
        self.register_buffer("mnd_slots", _long(mnd_slots))
        self.register_buffer("mnd_seg", _long([mnd_slots.index(r[3]) for r in mnd_rows]))
        self.register_buffer("mnd_type", _long([mnd_cv[k][0] for k in mnd_slots]))
        self.register_buffer("mnd_beta", _f64([mnd_cv[k][1] for k in mnd_slots]))
        self.n_nq = len(nq_rows)
        self.register_buffer("nq_pts", _long([r[:2] for r in nq_rows]).reshape(-1, 2))
        self.register_buffer("nq_pbc", torch.tensor([r[2] for r in nq_rows], dtype=torch.bool).reshape(-1, 1))
        for k, col in (("nq_r0", 3), ("nq_beta", 4), ("nq_lam", 5), ("nq_w", 6)):
            self.register_buffer(k, _f64([r[col] for r in nq_rows]))
        nq_slots = sorted({r[7] for r in nq_rows})
        self.register_buffer("nq_slots", _long(nq_slots))
        self.register_buffer("nq_seg", _long([nq_slots.index(r[7]) for r in nq_rows]))
        self.n_cell = len(cell_rows)
        self.register_buffer("cell_comp", _long([r[0] for r in cell_rows]))
        self.register_buffer("cell_out", _long([r[1] for r in cell_rows]))
        self.n_dh = len(dh_rows)
        self.register_buffer("dh_pts", _long([r[:2] for r in dh_rows]).reshape(-1, 2))
        self.register_buffer("dh_pbc", torch.tensor([r[2] for r in dh_rows], dtype=torch.bool).reshape(-1, 1))
        self.register_buffer("dh_cq", _f64([r[3] for r in dh_rows]))
        self.register_buffer("dh_k", _f64([r[4] for r in dh_rows]))
        dh_slots = sorted({r[5] for r in dh_rows})
        self.register_buffer("dh_slots", _long(dh_slots))
        self.register_buffer("dh_seg", _long([dh_slots.index(r[5]) for r in dh_rows]))
        self.n_dip = len(dip_rows)
        self.register_buffer("d_entry", _long([e for (e0, en, _, _, _) in dip_rows for e in range(e0, e0 + en)]))
        self.register_buffer("d_cv", _long([j for j, (e0, en, _, _, _) in enumerate(dip_rows) for _ in range(en)]))
        self.register_buffer("d_q", _f64([v for r in dip_rows for v in r[2]]))
        self.register_buffer("d_comp", _long([r[3] for r in dip_rows]))
        self.register_buffer("d_out", _long([r[4] for r in dip_rows]))
        self.n_gyrate = len(gyr_rows)
        self.register_buffer("g_entry", _long([e for (_, e0, en, _) in gyr_rows for e in range(e0, e0 + en)]))
        self.register_buffer("g_cv", _long([j for j, (_, e0, en, _) in enumerate(gyr_rows) for _ in range(e0, e0 + en)]))
        self.register_buffer("g_pt", _long([r[0] for r in gyr_rows]))
        self.register_buffer("g_out", _long([r[3] for r in gyr_rows]))
        # displacement / axis_projection (TODOLIST 1215 H3): point batches as distance / angle
        self.n_disp, self.n_axp = len(vec_rows["displacement"]), len(vec_rows["axis_projection"])
        self.n_vang = len(vec_rows["vector_angle"])
        self.n_pld = len(vec_rows["plane_distance"])
        self.n_pla = len(vec_rows["plane_angle"])
        for k, n, rows in (("disp", 2, vec_rows["displacement"]), ("axp", 3, vec_rows["axis_projection"]),
                           ("vang", 4, vec_rows["vector_angle"]), ("pld", 4, vec_rows["plane_distance"]),
                           ("pla", 6, vec_rows["plane_angle"])):
            self.register_buffer(f"{k}_pts", _long([r[0] for r in rows]).reshape(-1, n))
            self.register_buffer(f"{k}_comp", _long([r[1] for r in rows]))
            self.register_buffer(f"{k}_pbc", torch.tensor([r[2] for r in rows], dtype=torch.bool).reshape(-1, 1))
            self.register_buffer(f"{k}_out", _long([r[3] for r in rows]))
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
        self.pca_blocks = torch.nn.ModuleList([
            PCABlock([local[a] for a in c.atoms], c.parameters["reference"], c.parameters["vector"],
                     bool(use_pbc and c.pbc) and len(c.atoms) > 1) for c in pca_rows])
        self.pca_out = [slot[c.name] for c in pca_rows]
        self.register_buffer("pca_out_t", _long(self.pca_out))
        self.br2_blocks = torch.nn.ModuleList([
            _block(c, [[local[a] for a in ((g,) if isinstance(g, int) else g)] for g in c.atoms], bool(use_pbc and c.pbc))
            for c in br2_rows])
        self.register_buffer("br2_out_t", _long([slot[c.name] for c in br2_rows]))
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
        # model CVs (TODOLIST 1215 H2): terminal, after every derived layer
        self.model_blocks = torch.nn.ModuleList(
            [ModelBlock(load_model(c.parameters["file"]), [slot[a] for a in c.parameters["args"]], slot[c.name],
                        c.parameters["output"], c.parameters["dtype"]) for c in cvs if c.kind in MODEL_KINDS])
        # custom CVs (TODOLIST 1215 H132): terminal like models, after them
        self.custom_blocks = torch.nn.ModuleList(
            [CustomBlock(c.parameters["func"], c.parameters["var"], [slot[a] for a in c.parameters["args"]],
                         slot[c.name]) for c in cvs if c.kind == "custom"])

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
        if self.n_gs > 0:                            # gyration_shape: T = sum w d d^T (normalized w), closed-form eig
            d = xe.index_select(0, self.gs_entry) - P.index_select(0, self.gs_pt).index_select(0, self.gs_cv)
            w = self.e_w.index_select(0, self.gs_entry).to(x.dtype)
            comps = torch.stack([d[:, 0] * d[:, 0], d[:, 1] * d[:, 1], d[:, 2] * d[:, 2],
                                 d[:, 0] * d[:, 1], d[:, 0] * d[:, 2], d[:, 1] * d[:, 2]], dim=1) * w.unsqueeze(1)
            T6 = torch.zeros((self.n_gs, 6), dtype=x.dtype, device=x.device).index_add(0, self.gs_cv, comps)
            a00, a11, a22, a01, a02, a12 = T6.unbind(1)
            q = (a00 + a11 + a22) / 3.0
            p1 = a01 * a01 + a02 * a02 + a12 * a12
            p2 = (a00 - q) ** 2 + (a11 - q) ** 2 + (a22 - q) ** 2 + 2.0 * p1
            pp = torch.sqrt(torch.clamp(p2 / 6.0, min=1e-300))
            b00, b11, b22 = (a00 - q) / pp, (a11 - q) / pp, (a22 - q) / pp
            b01, b02, b12 = a01 / pp, a02 / pp, a12 / pp
            det = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02)
            phi = torch.acos(torch.clamp(0.5 * det, -1.0, 1.0)) / 3.0
            l0 = q + 2.0 * pp * torch.cos(phi)
            l2 = q + 2.0 * pp * torch.cos(phi + 2.0 * math.pi / 3.0)
            l1 = 3.0 * q - l0 - l2
            tr = 3.0 * q
            allc = torch.stack([2.0 * self.gs_W.to(x.dtype) * tr, 1.0 - 3.0 * (l0 * l1 + l1 * l2 + l0 * l2) / (tr * tr),
                                torch.sqrt(torch.clamp(l0 - 0.5 * (l1 + l2), min=0.0)),
                                torch.sqrt(torch.clamp(l1 - l2, min=0.0)), torch.sqrt(l0),
                                torch.sqrt(torch.clamp(l1, min=0.0)), torch.sqrt(torch.clamp(l2, min=0.0)),
                                torch.sqrt(l1 + l2), torch.sqrt(l0 + l2), torch.sqrt(l0 + l1)], dim=1)
            s = s.index_copy(0, self.gs_out, allc.gather(1, self.gs_type.unsqueeze(1)).squeeze(1).to(s.dtype))
        if self.n_pk5 > 0:                           # puckering, 5-ring (PLUMED PUCKERING calculate5m)
            r = xe.index_select(0, self.pk5_entry.reshape(-1)).reshape(-1, 5, 3)
            v1 = torsion(r[:, 2] - r[:, 1], r[:, 3] - r[:, 2], r[:, 4] - r[:, 3])
            v3 = torsion(r[:, 4] - r[:, 3], r[:, 0] - r[:, 4], r[:, 1] - r[:, 0])
            zx = (v1 + v3) / (2.0 * math.cos(4.0 * math.pi / 5.0))
            zy = (v1 - v3) / (2.0 * math.sin(4.0 * math.pi / 5.0))
            allc = torch.stack([torch.atan2(zy, zx), torch.sqrt(zx * zx + zy * zy), zx, zy], dim=1)
            s = s.index_copy(0, self.pk5_out, allc.gather(1, self.pk5_comp.unsqueeze(1)).squeeze(1).to(s.dtype))
        if self.n_pk6 > 0:                           # puckering, 6-ring (Cremer-Pople, PLUMED calculate6m)
            r = xe.index_select(0, self.pk6_entry.reshape(-1)).reshape(-1, 6, 3)
            R = r - r.mean(1, keepdim=True)
            Rp = (R * self.pk_s2.to(R.dtype).reshape(1, 6, 1)).sum(1)
            Rpp = (R * self.pk_c2.to(R.dtype).reshape(1, 6, 1)).sum(1)
            nv = torch.linalg.cross(Rp, Rpp, dim=-1)
            z = (R * (nv / norm(nv).unsqueeze(1)).unsqueeze(1)).sum(-1)              # (n, 6)
            A = (z * self.pk_s4.to(z.dtype)).sum(1)
            B = (z * self.pk_c4.to(z.dtype)).sum(1)
            C = (z * self.pk_alt.to(z.dtype)).sum(1)
            ab = 2.0 * (A * A + B * B)
            allc = torch.stack([-A / math.sqrt(3.0), B / math.sqrt(3.0), C / math.sqrt(6.0), torch.atan2(-A, B),
                                torch.atan2(torch.sqrt(ab), C), torch.sqrt((ab + C * C) / 6.0)], dim=1)
            s = s.index_copy(0, self.pk6_out, allc.gather(1, self.pk6_comp.unsqueeze(1)).squeeze(1).to(s.dtype))
        if self.n_ab > 0:                            # alphabeta: sum c (0.5 + 0.5 cos(phi - ref)) per CV
            Q = self._bonds(P, self.ab_pts)
            b = self._mic_rows(Q[:, 1:4] - Q[:, 0:3], self.ab_pbc, box)
            phi = torsion(b[:, 0], b[:, 1], b[:, 2])
            term = self.ab_cf.to(phi.dtype) * (0.5 + 0.5 * torch.cos(phi - self.ab_ref.to(phi.dtype)))
            val = torch.zeros((self.ab_slots.shape[0],), dtype=s.dtype, device=s.device).index_add(
                0, self.ab_seg, term.to(s.dtype))
            s = s.index_copy(0, self.ab_slots, val)
        if self.n_dc > 0:                            # dihcor: 0.5 (1 + cos(phi - psi)) summed per CV
            Q = self._bonds(P, self.dc_pts)
            b = self._mic_rows(torch.cat([Q[:, 1:4] - Q[:, 0:3], Q[:, 5:8] - Q[:, 4:7]], dim=1), self.dc_pbc, box)
            phi = torsion(b[:, 0], b[:, 1], b[:, 2])
            psi = torsion(b[:, 3], b[:, 4], b[:, 5])
            term = 0.5 * (1.0 + torch.cos(phi - psi))
            val = torch.zeros((self.dc_slots.shape[0],), dtype=s.dtype, device=s.device).index_add(
                0, self.dc_seg, term.to(s.dtype))
            s = s.index_copy(0, self.dc_slots, val)
        if self.n_pd > 0:                            # point_distance: |mic(P - point)| or one component
            v = P.index_select(0, self.pd_pt) - self.pd_xyz.to(P.dtype)
            v = self._mic_rows(v.unsqueeze(1), self.pd_pbc, box).squeeze(1)
            full = torch.cat([norm(v).unsqueeze(1), v], dim=1)
            s = s.index_copy(0, self.pd_out, full.gather(1, self.pd_comp.unsqueeze(1)).squeeze(1).to(s.dtype))
        if self.n_br > 0:                            # bridge: sum_k (sum_a s_A(r_ak)) (sum_b s_B(r_kb))
            Q = self._bonds(P, self.br_pts)
            v = self._mic_rows((Q[:, 1] - Q[:, 0]).unsqueeze(1), self.br_pbc, box).squeeze(1)
            r2 = (v * v).sum(-1)
            sw = 1.0 / (1.0 + torch.pow(r2 / self.br_r02.to(r2.dtype), self.br_pow.to(r2.dtype)))
            zero = torch.zeros_like(sw)
            sa = torch.zeros((self.n_br,), dtype=sw.dtype, device=sw.device).index_add(
                0, self.br_pg, torch.where(self.br_a, sw, zero))
            sb = torch.zeros((self.n_br,), dtype=sw.dtype, device=sw.device).index_add(
                0, self.br_pg, torch.where(self.br_a, zero, sw))
            val = torch.zeros((self.br_slots.shape[0],), dtype=s.dtype, device=s.device).index_add(
                0, self.br_seg, (sa * sb).to(s.dtype))
            s = s.index_copy(0, self.br_slots, val)
        if self.n_cy > 0:                            # cylinder_count: sig((R - rho)/w) sig(z/w) sig((L - z)/w)
            Q = self._bonds(P, self.cy_pts)
            r = self._mic_rows(Q[:, 1:3] - Q[:, 0:1], self.cy_pbc, box)        # axis b - a, d = s - a
            ax, d = r[:, 0], r[:, 1]
            L = norm(ax)
            u = ax / L.unsqueeze(1)
            z = (d * u).sum(-1)
            rho = norm(d - z.unsqueeze(1) * u)
            w = self.cy_w.to(z.dtype)
            term = torch.sigmoid((self.cy_R.to(z.dtype) - rho) / w) * torch.sigmoid(z / w) * torch.sigmoid((L - z) / w)
            val = torch.zeros((self.cy_slots.shape[0],), dtype=s.dtype, device=s.device).index_add(
                0, self.cy_seg, term.to(s.dtype))
            s = s.index_copy(0, self.cy_slots, val)
        if self.n_hb > 0:                            # hbond_count: s(r_HA) * logistic((theta_DHA - theta0) / w)
            Q = self._bonds(P, self.hb_pts)
            r = self._mic_rows(torch.stack([Q[:, 2] - Q[:, 1], Q[:, 0] - Q[:, 1]], dim=1), self.hb_pbc, box)
            r_ha, r_hd = r[:, 0], r[:, 1]
            r2 = (r_ha * r_ha).sum(-1)
            sw = 1.0 / (1.0 + torch.pow(r2 / self.hb_r02.to(r2.dtype), self.hb_pow.to(r2.dtype)))
            th = angle(r_hd, r_ha)
            term = sw * torch.sigmoid((th - self.hb_th0.to(th.dtype)) / self.hb_w.to(th.dtype))
            val = torch.zeros((self.hb_slots.shape[0],), dtype=s.dtype, device=s.device).index_add(
                0, self.hb_seg, term.to(s.dtype))
            s = s.index_copy(0, self.hb_slots, val)
        if self.n_cm > 0:                            # contactmap_dist: sum w (s(r) - ref)^2
            Q = self._bonds(P, self.cm_pts)
            v = self._mic_rows((Q[:, 1] - Q[:, 0]).unsqueeze(1), self.cm_pbc, box).squeeze(1)
            r2 = (v * v).sum(-1)
            sw = 1.0 / (1.0 + torch.pow(r2 / self.cm_r02.to(r2.dtype), self.cm_pow.to(r2.dtype)))
            dd = sw - self.cm_ref.to(r2.dtype)
            term = self.cm_w.to(r2.dtype) * dd * dd
            val = torch.zeros((self.cm_slots.shape[0],), dtype=s.dtype, device=s.device).index_add(
                0, self.cm_seg, term.to(s.dtype))
            s = s.index_copy(0, self.cm_slots, val)
        if self.n_mnd > 0:                           # min_distance: PLUMED MIN / ALT_MIN / MAX by shifted log-sum-exp
            Q = self._bonds(P, self.mnd_pts)
            r = norm(self._mic_rows((Q[:, 1] - Q[:, 0]).unsqueeze(1), self.mnd_pbc, box).squeeze(1)).to(torch.float64)
            ty, be = self.mnd_type.index_select(0, self.mnd_seg), self.mnd_beta.index_select(0, self.mnd_seg)
            z = torch.where(ty == 0, be / r, torch.where(ty == 1, -be * r, r / be))
            n_m = self.mnd_slots.shape[0]
            m = torch.full((n_m,), -1e300, dtype=z.dtype, device=z.device).scatter_reduce(
                0, self.mnd_seg, z, reduce="amax", include_self=True)
            e = torch.exp(z - m.index_select(0, self.mnd_seg))
            lse = m + torch.log(torch.zeros((n_m,), dtype=z.dtype, device=z.device).index_add(0, self.mnd_seg, e))
            val = torch.where(self.mnd_type == 0, self.mnd_beta / lse,
                              torch.where(self.mnd_type == 1, -lse / self.mnd_beta, self.mnd_beta * lse))
            s = s.index_copy(0, self.mnd_slots, val.to(s.dtype))
        if self.n_nq > 0:                            # native_q: mean of 1 / (1 + exp(beta (r - lambda r0)))
            Q = self._bonds(P, self.nq_pts)
            r = norm(self._mic_rows((Q[:, 1] - Q[:, 0]).unsqueeze(1), self.nq_pbc, box).squeeze(1))
            arg = self.nq_beta.to(r.dtype) * (r - self.nq_lam.to(r.dtype) * self.nq_r0.to(r.dtype))
            term = self.nq_w.to(r.dtype) * torch.sigmoid(-arg)
            val = torch.zeros((self.nq_slots.shape[0],), dtype=s.dtype, device=s.device).index_add(
                0, self.nq_seg, term.to(s.dtype))
            s = s.index_copy(0, self.nq_slots, val)
        if self.n_cell > 0:                          # cell: volume, ax, by, cz, bx, cx, cy of the reduced box
            b = box.to(s.dtype)
            allc = torch.stack([b[0, 0] * b[1, 1] * b[2, 2], b[0, 0], b[1, 1], b[2, 2], b[1, 0], b[2, 0], b[2, 1]])
            allc = allc + 0.0 * positions[0, 0].to(s.dtype)   # a (zero) path to the positions: openmm-torch backprops
                                                               # the energy to them and needs one
            s = s.index_copy(0, self.cell_out, allc.index_select(0, self.cell_comp))
        if self.n_dh > 0:                            # dhenergy: C q q exp(-k r) / r summed per CV
            Q = self._bonds(P, self.dh_pts)
            v = self._mic_rows((Q[:, 1] - Q[:, 0]).unsqueeze(1), self.dh_pbc, box).squeeze(1)
            r = norm(v)
            term = self.dh_cq.to(r.dtype) * torch.exp(-self.dh_k.to(r.dtype) * r) / r
            val = torch.zeros((self.dh_slots.shape[0],), dtype=s.dtype, device=s.device).index_add(
                0, self.dh_seg, term.to(s.dtype))
            s = s.index_copy(0, self.dh_slots, val)
        if self.n_dip > 0:                           # dipole: mu = sum q' x over the whole-made entries
            mu = torch.zeros((self.n_dip, 3), dtype=x.dtype, device=x.device).index_add(
                0, self.d_cv, xe.index_select(0, self.d_entry) * self.d_q.to(x.dtype).unsqueeze(1))
            full = torch.cat([norm(mu).unsqueeze(1), mu], dim=1)            # columns: norm, x, y, z
            s = s.index_copy(0, self.d_out, full.gather(1, self.d_comp.unsqueeze(1)).squeeze(1))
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
        if self.n_disp > 0:                              # displacement: one component of p1 - p0
            Q = self._bonds(P, self.disp_pts)
            v = self._mic_rows(Q[:, 1:2] - Q[:, 0:1], self.disp_pbc, box).squeeze(1)
            s = s.index_copy(0, self.disp_out, v.gather(1, self.disp_comp.unsqueeze(1)).squeeze(1))
        if self.n_vang > 0:                              # vector_angle: angle(b - a, d - c)
            Q = self._bonds(P, self.vang_pts)
            r = self._mic_rows(torch.cat([Q[:, 1:2] - Q[:, 0:1], Q[:, 3:4] - Q[:, 2:3]], dim=1), self.vang_pbc, box)
            s = s.index_copy(0, self.vang_out, angle(r[:, 0], r[:, 1]))
        if self.n_pla > 0:                               # plane_angle: angle between the two plane normals
            Q = self._bonds(P, self.pla_pts)
            r = self._mic_rows(torch.cat([Q[:, 1:3] - Q[:, 0:1], Q[:, 4:6] - Q[:, 3:4]], dim=1), self.pla_pbc, box)
            n1 = torch.linalg.cross(r[:, 0], r[:, 1], dim=-1)
            n2 = torch.linalg.cross(r[:, 2], r[:, 3], dim=-1)
            ang = angle(n1, n2)
            s = s.index_copy(0, self.pla_out, torch.where(self.pla_comp == 0, ang, torch.minimum(ang, math.pi - ang)))
        if self.n_pld > 0:                               # plane_distance: (d - a) . unit((b - a) x (c - a))
            Q = self._bonds(P, self.pld_pts)
            r = self._mic_rows(Q[:, 1:4] - Q[:, 0:1], self.pld_pbc, box)
            nv = torch.linalg.cross(r[:, 0], r[:, 1], dim=-1)
            val = (r[:, 2] * nv).sum(-1) / norm(nv)
            s = s.index_copy(0, self.pld_out, torch.where(self.pld_comp == 0, val, torch.abs(val)))
        if self.n_axp > 0:                               # axis_projection: u = b - a, w = c - a
            Q = self._bonds(P, self.axp_pts)
            r = self._mic_rows(Q[:, 1:3] - Q[:, 0:1], self.axp_pbc, box)
            u, w = r[:, 0], r[:, 1]
            un = u / norm(u).unsqueeze(1)
            proj = (w * un).sum(-1)
            ext = norm(w - proj.unsqueeze(1) * un)
            s = s.index_copy(0, self.axp_out, torch.where(self.axp_comp == 0, proj, ext))
        if len(self.ss_blocks) > 0:
            vals: List[torch.Tensor] = []
            for blk in self.ss_blocks:
                vals.append(blk(x, box).reshape(1))
            s = s.index_copy(0, self.ss_out_t, torch.cat(vals).to(s.dtype))
        if len(self.pca_blocks) > 0:
            pcv: List[torch.Tensor] = []
            for blk in self.pca_blocks:
                pcv.append(blk(x, box).reshape(1))
            s = s.index_copy(0, self.pca_out_t, torch.cat(pcv).to(s.dtype))
        if len(self.br2_blocks) > 0:
            br2: List[torch.Tensor] = []
            for bb in self.br2_blocks:
                br2.append(bb(x, box).reshape(1))
            s = s.index_copy(0, self.br2_out_t, torch.cat(br2).to(s.dtype))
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
        for blk in self.model_blocks:               # model CVs: terminal (spec/cv.py), after every derived layer
            s = s.index_copy(0, blk.out_t, blk(s))
        for cblk in self.custom_blocks:             # custom CVs (H132): terminal
            s = s.index_copy(0, cblk.out_t, cblk(s))
        return s

    def _cvpaths(self, s: torch.Tensor, L: int) -> torch.Tensor:
        """The cvpath CVs of derived layer L (B2); s unchanged when there are none."""
        for blk in self.cp_blocks:              # output slots are buffers: no host -> device copy (CUDA Graphs)
            if blk.layer == L:
                s = s.index_copy(0, blk.out_t, blk(s).reshape(1).to(s.dtype))
        return s
