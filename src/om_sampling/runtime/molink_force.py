"""MOLINK leg (docs/design_molink_leg.md; user 2026-11-05 "明确 MOLINK 做起来 多个方法 都做起来"): the force of path A
computed by an openmm-ES C ABI module run by molink's MOLINKForce("abi.module") inside OpenMM's CUDA context, instead
of a TorchForce.

PathAMolink is a PathABias whose force is a MOLINKForce. Everything else is the PathABias it inherits: the resolved CVs,
the static biases, the global parameter names and order ("<bias>_<kappa|at>_<cv>", so umbrella windows, schedules and
string centres drive it unchanged through Context.setParameter), and the float64 §5.5 CV readout (colvar, Sidecar
samples, string metric are the same as on the TorchForce leg). Runners need no change.

PathBEABFMolink (M2b) is eABF (1 or 2 CVs) on the same module: PathBEABF's system edits, its CustomCVForce swapped for
a MOLINKForce (springs + lambda table + lambda walls).

PathBMolink (M2, decision K2 (a), user 2026-11-05 "走 a") is the path B single-table bias (metad / opes_metad; since
2026-11-18 also opes_explore / ves / opes_expanded, whose MD side is the same table; pbmetad has no MOLINK combiner) on
the same module: the CVs and one 1-3D table whose spline coefficients are computed on the host by OpenMM's own SplineFitter
(backends/molink/ost_spline_host.cpp), so the bias equals PathBMetaD's CustomCVForce table to rounding
(experiments/2026-11-05_molink_m2_spline/RESULTS.md). Commits go through MOLINKForce.setTableValues +
updateParametersInContext at segment boundaries, exactly where PathBMetaD commits (lag 1 unchanged).

M1 module (src/om_sampling/backends/molink/ost_geom_bias.cu, built by build.sh into <project>/build/molink/):
CVs distance / angle / torsion / position whose points are single atoms; biases harmonic / upper_wall / lower_wall.
M3 (module 0.3.0, 2026-11-07): coordination / contacts (pair sums, contract §1.1) on a fixed pair list, evaluated by
deterministic multi-thread kernels (no atomics); alpharmsd / antibetarmsd with type drmsd (contract §1.3).
M3 R1 (module 0.4.0, 2026-11-08): rmsd (PLUMED RMSD, optimal / simple, contract §1.2; Jacobi in the module, §3.1 of
docs/design_molink_leg.md).
M3+ (module 0.4.1, 2026-11-08): gyrate (PLUMED GYRATION RADIUS, contract §1.3) as a kind-9 MSD entry with reference 0.
A1 (module 0.5.0, 2026-11-10; docs/design_molink_leg.md §3.2): hydration (contract §1.4) as cv_kind 10, every solvent x
solute pair, exact product (warp prefix / suffix products), at most 256 solute atoms per CV.
A2 (module 0.6.0, 2026-11-10; = M1b): points of distance / angle / torsion / position may be atom groups (COM by default,
center: geometric = CENTER; made whole when the CV uses PBC - since module 0.8.6 / 2026-11-15 by PLUMED's chaining; contract §1); combine (cv_kind 11)
over any non-combine CV of the module (its arguments are added to the module if no bias uses them directly).
Neighbor lists (module 0.7.0, 2026-11-11; molink/docs/NEIGHBOR_LIST_DESIGN.md step 4): with hydration_neighbor_list=True
every hydration CV takes its pairs from molink's neighbor list "hyd<CV index>" (MOLINKForce.addNeighborList: solvent,
solute, d_max = r_off; needs a NonbondedForce with a cutoff >= r_off and molink's np- build); same numbers as all pairs.
A6 (module 0.8.2, 2026-11-13; docs/design_steinhardt.md): q4 / q6 (contract §1.5) as cv_kind 13, every centre x
neighbour pair (pairs beyond the cutoff skipped), coordination-weighted mean (user decision S1 = (b)); module 0.8.3:
steinhardt_neighbor_list=True takes the pairs from molink's list "st<CV index>" (same numbers as all pairs); module
0.8.4: local_q4 / local_q6 (docs/design_steinhardt.md §6, user decision S2 = (c)) as cv_kind 13 with st_local = 1 and
the LOCAL switch; LOCAL pairs (centre pairs) always all pairs. The st_local* keys are sent only if some CV is LOCAL.
Module 0.8.5: forces pair by pair in fixed point; with steinhardt_neighbor_list=True a LOCAL CV also declares the list
"stl<CV index>" (its centres, d_max = local_cutoff) for its LOCAL pairs.
A4 (module 0.8.1, 2026-11-13): alpharmsd / antibetarmsd with type optimal / simple (ss_type; separate segment kernel).
A3 (module 0.8.0, 2026-11-11; docs/design_molink_leg.md §3.2): pathmsd s / z (PLUMED PATHMSD, contract §1.2) as cv_kind
12; the frames of a path are OPTIMAL squared MSD entries of the module, shared by the s and z CVs of the same path.
Only the CVs used by a static bias go into the module; any other kind there is refused (no silent fallback to
TorchForce). Coordinates reach the module as float32 (MOLINK ABI), also on a double-precision Context.

Environment: OM_ES_MOLINK_BUILD = molink's CUDA build directory (holding python/ with molinkforce and plugins/ with
libOpenMMMOLINKCuda.so), e.g. /path/to/molink/projects/openmm-kokkos/build/<build>/cuda;
OM_ES_MOLINK_MODULES = directory of the module .so files (default <project>/build/molink).
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import sys

import numpy as np
import openmm as mm

from .openmm_torchforce import PathABias, PathBEABF, PathBMetaD, PathBPBMetaD
from ..cv.selection import combine_closure, combine_depth, derived_rows
from ..spec.cv import DERIVED_KINDS, MIN_DISTANCE_TYPES

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
CV_KINDS = {"distance": 0, "angle": 1, "torsion": 2}
POSITION = {"x": 3, "y": 4, "z": 5}
VEC_KINDS = {("displacement", "x"): 14, ("displacement", "y"): 15, ("displacement", "z"): 16,   # module 0.8.29
             ("axis_projection", "proj"): 17, ("axis_projection", "ext"): 18, ("vector_angle", "angle"): 19,
             ("plane_distance", "signed"): 20, ("plane_distance", "abs"): 21}
# module 0.8.32: {component: cv_kind}; plane_angle and puckering take a second row (_mate_rows) for their points 3-5
SPLIT_KINDS = {("plane_angle", "angle"): 30, ("plane_angle", "acute"): 31, ("puckering", "phs"): 34, ("puckering", "amp"): 35,
               ("puckering", "Zx"): 36, ("puckering", "Zy"): 37, ("puckering", "qx"): 38, ("puckering", "qy"): 39,
               ("puckering", "qz"): 40, ("puckering", "phi"): 41, ("puckering", "theta"): 42, ("puckering", "amplitude"): 43}
NORM_XYZ = ("norm", "x", "y", "z")           # dipole cv_kind 22-25, point_distance 26-29 (module 0.8.32)
NEED = {"distance": 2, "angle": 3, "torsion": 4, "position": 1, "displacement": 2, "axis_projection": 3, "vector_angle": 4,
        "plane_distance": 4}
TERM_KINDS = {"harmonic": 0, "upper_wall": 1, "lower_wall": 2, "linear": 3}   # linear: module 0.8.23 (spec kind since 2026-12-22)
PAIR_KINDS = ("coordination", "contacts")   # cv_kind 7 (module 0.3.0, M3)
DRMSD_KINDS = ("drmsd",)                     # cv_kind 7 with pcv_fn 1 / pcv_sqrt (module 0.8.20, docs/design_drmsd.md)
PAIR_FN = {"drmsd": 1, "native_q": 2, "dhenergy": 3, "min_distance": 4, "site_match": 7}   # pcv_fn; 2, 3: module 0.8.29; min_distance 4 min, 5 alt_min, 6 max: 0.8.32; 7: 0.8.33
SS_KINDS = ("alpharmsd", "antibetarmsd")    # cv_kind 8: drmsd (module 0.3.0, M3), optimal / simple (0.8.1, A4)
SS_TYPES = {"drmsd": 0, "optimal": 1, "simple": 2}
MSD_KINDS = ("rmsd",)                        # cv_kind 9 (module 0.4.0, M3 R1)
PATH_KINDS = ("pathmsd",)                    # cv_kind 12 (module 0.8.0, A3 = R2)
GYRATE_KINDS = ("gyrate",)                   # cv_kind 9 with reference 0 and msd_whole 2 (module 0.4.1, M3+)
HYD_KINDS = ("hydration",)                   # cv_kind 10 (module 0.5.0, A1)
ST_KINDS = ("q4", "q6", "local_q4", "local_q6")   # cv_kind 13 (module 0.8.2, A6; local_q*: st_local, 0.8.4)
ST_LOCAL_KEYS = ("st_local", "st_lr0", "st_lnn", "st_lstart", "st_lend")
_LOADED = {}


def molinkforce():
    """molink's SWIG module, with its CUDA plugin loaded into OpenMM (once per process)."""
    if "mod" in _LOADED:
        return _LOADED["mod"]
    build = os.environ.get("OM_ES_MOLINK_BUILD")
    if not build:
        raise RuntimeError("force_backend molink: set OM_ES_MOLINK_BUILD to molink's CUDA build directory "
                           "(with python/molinkforce.py and plugins/libOpenMMMOLINKCuda.so)")
    py, plugins = os.path.join(build, "python"), os.path.join(build, "plugins")
    if not os.path.isfile(os.path.join(py, "molinkforce.py")) or not os.path.isdir(plugins):
        raise RuntimeError(f"OM_ES_MOLINK_BUILD={build}: no python/molinkforce.py or plugins/ there")
    mm.Platform.loadPluginsFromDirectory(plugins)   # once per process (cached below)
    if py not in sys.path:
        sys.path.insert(0, py)
    import molinkforce as mod
    _LOADED["mod"] = mod
    return mod


def module_library(name: str) -> str:
    d = os.environ.get("OM_ES_MOLINK_MODULES", os.path.join(ROOT, "build", "molink"))
    path = os.path.join(d, f"lib{name}.so")
    if not os.path.isfile(path):
        raise RuntimeError(f"MOLINK module {path} not found: run src/om_sampling/backends/molink/build.sh")
    return path


def module_version(path: str | None = None) -> tuple:
    """(major, minor, patch) of an ost_geom_bias library, read from the version string its description carries; nothing
    is loaded, so it works without a GPU. path: default the library this process would use (module_library)."""
    import re
    with open(path or module_library("ost_geom_bias"), "rb") as fh:
        m = re.search(rb'"version":"(\d+)\.(\d+)\.(\d+)"', fh.read())
    if m is None:
        raise RuntimeError(f"{path or module_library('ost_geom_bias')}: no version string")
    return tuple(int(x) for x in m.groups())


def kernel_module_version(d: int, periodic: bool = False) -> tuple:
    """the first module version whose ok_* evaluates d kernel dimensions (with angles: ok_per)."""
    return (0, 8, 27) if periodic else (0, 8, 25) if d <= 4 else (0, 8, 26)


def _need_module(c, version: tuple) -> None:
    """refuse CV c by name if this process's ost_geom_bias is older than `version`"""
    if module_version() < version:
        raise RuntimeError(f"force_backend molink: CV {c.name} of kind {c.kind} needs ost_geom_bias >= {'.'.join(map(str, version))} "
                           f"(this one is {'.'.join(map(str, module_version()))}); use force_backend torch")


def _pair_entries(cfg: dict, c, use_pbc: bool) -> None:
    """Append a pair-sum CV (cv_kind 7, module 0.3.0): coordination / contacts, contract §1.1. The pair list is
    cv.pairs.pair_indices (the TorchForce leg's: unique unordered non-self pairs), weights 1 or the contacts weights."""
    from ..cv.pairs import pair_indices
    ci = len(cfg["cv_kind"])
    cfg["cv_kind"].append(7)
    cfg["cv_atoms"] += [-1, -1, -1, -1]
    cfg["cv_pbc"].append(1 if (use_pbc and c.pbc) else 0)
    for k in ("pair_i", "pair_j", "pair_cv", "pair_w", "pcv_cv", "pcv_r0", "pcv_nn", "pcv_cut_start", "pcv_cut_end"):
        cfg.setdefault(k, [])
    p = c.parameters
    drmsd, fn = c.kind == "drmsd", PAIR_FN.get(c.kind, 0)
    par, nn = (1.0, 2) if fn else (float(p["r0"]), int(p["nn"]))   # drmsd: not used by the module (pcv_fn 1)
    if fn == 2:                                          # d0 = lambda r0 per pair, beta in pcv_r0
        pairs, w, par = list(c.atoms), [p["lambda"] * v for v in p["reference"]], p["beta"]
    elif fn == 3:                                        # C q_i q_j per pair (a pair met twice, A and B overlapping: summed), kappa
        from ..cv.selection import dh_constants, dh_pairs
        if p.get("charges") is None:
            raise ValueError(f"CV {c.name}: dhenergy charges missing (PathABias fills them from the System)")
        C, par = dh_constants(c)
        q, sums = p["charges"], {}
        for a, b, i, j in dh_pairs(c):
            sums[min(a, b), max(a, b)] = sums.get((min(a, b), max(a, b)), 0.0) + C * q[i] * q[j]
        pairs, w = list(sums), list(sums.values())
    elif fn == 4:                                        # every A x B pair, b = beta in pcv_r0
        fn, par = 4 + MIN_DISTANCE_TYPES.index(p["type"]), p["beta"]
        pairs = [(a, b) for a in c.atoms[0] for b in c.atoms[1]]
        w = [1.0] * len(pairs)
    elif fn == 7:                                        # site 1 x every movable atom, site 2 x ..., in this order (matchKernel)
        sites, movable = c.atoms[:-1], c.atoms[-1]
        if any(not isinstance(g, int) and len(g) > 1 for g in sites) or len(sites) > 32 or p["max_atoms"] > 128:
            raise ValueError(f"CV {c.name}: force_backend molink takes site_match with single atoms as sites, at most 32 sites and "
                             "max_atoms <= 128; use force_backend torch")
        nn, par = len(sites), p["max_atoms"]
        pairs = [(g if isinstance(g, int) else g[0], w) for g in sites for w in movable]
        w = [p["strength"]] * len(pairs)
    else:
        pairs = pair_indices(c)
        w = list(p["reference"]) if drmsd else list(p["weights"]) if c.kind == "contacts" else [1.0] * len(pairs)
    if fn >= 2:
        _need_module(c, (0, 8, 33) if fn == 7 else (0, 8, 32) if fn >= 4 else (0, 8, 29))
    cfg["pair_i"] += [int(i) for i, _ in pairs]
    cfg["pair_j"] += [int(j) for _, j in pairs]
    cfg["pair_cv"] += [ci] * len(pairs)
    cfg["pair_w"] += [float(x) for x in w]
    cfg["pcv_cv"].append(ci)
    cfg["pcv_r0"].append(float(par))
    cfg["pcv_nn"].append(nn)
    cfg["pcv_cut_start"].append(p["r_on"] if fn == 7 else float(p["cutoff_start"]) if "cutoff" in p else 0.0)
    cfg["pcv_cut_end"].append(p["r_off"] if fn == 7 else float(p["cutoff"]) if "cutoff" in p else 0.0)
    # module 0.8.20: pcv_fn / pcv_sqrt only once a CV with fn > 0 exists (other configs stay byte-for-byte the same)
    if fn and "pcv_fn" not in cfg:
        n_before = len(cfg["pcv_cv"]) - 1
        cfg["pcv_fn"], cfg["pcv_sqrt"] = [0] * n_before, [0] * n_before
    if "pcv_fn" in cfg:
        cfg["pcv_fn"].append(fn)
        cfg["pcv_sqrt"].append(1 if drmsd and not p["squared"] else 0)


def _ss_entries(cfg: dict, c, use_pbc: bool) -> None:
    """Append an ALPHARMSD / ANTIBETARMSD CV (cv_kind 8; contract §1.3): the resolved 30-atom segments, PLUMED's ideal
    reference (cv.protein), the RATIONAL switch and bond length of the TorchForce leg; type drmsd (module 0.3.0) or
    optimal / simple (ss_type 1 / 2, module 0.8.1, A4: RMSD to the reference with uniform weights, as segment_msd)."""
    from ..cv.protein import ALPHA_REFERENCE_NM, ANTIBETA_REFERENCE_NM
    p = c.parameters
    ci = len(cfg["cv_kind"])
    cfg["cv_kind"].append(8)
    cfg["cv_atoms"] += [-1, -1, -1, -1]
    cfg["cv_pbc"].append(1 if (use_pbc and c.pbc) else 0)
    for k in ("ss_cv", "ss_alpha", "ss_r0", "ss_d0", "ss_nn", "ss_mm", "ss_bond", "ss_cut", "ss_ref", "ss_seg_cv",
              "ss_seg_atoms", "ss_type"):
        cfg.setdefault(k, [])
    cfg["ss_type"].append(SS_TYPES[p["type"]])
    alpha = c.kind == "alpharmsd"
    ref = ALPHA_REFERENCE_NM if alpha else ANTIBETA_REFERENCE_NM
    cfg["ss_cv"].append(ci)
    cfg["ss_alpha"].append(1 if alpha else 0)
    cfg["ss_r0"].append(float(p["r_0"]))
    cfg["ss_d0"].append(float(p["d_0"]))
    cfg["ss_nn"].append(int(p["nn"]))
    cfg["ss_mm"].append(int(p["mm"]))
    cfg["ss_bond"].append(float(p["bondlength"]))
    cfg["ss_cut"].append(float(p.get("strands_cutoff", 0.0)))
    cfg["ss_ref"] += [float(v) for v in np.asarray(ref, dtype=np.float64).reshape(-1)]
    for seg in p["segments"]:
        cfg["ss_seg_cv"].append(ci)
        cfg["ss_seg_atoms"] += [int(a) for a in seg]


def _msd_entries(cfg: dict, c, use_pbc: bool) -> None:
    """Append a PLUMED RMSD CV (cv_kind 9, module 0.4.0, M3 R1; contract §1.2, docs/design_molink_leg.md §3.1): the
    atoms in chaining order, the raw reference and weights (the module normalises the weights and centres the reference
    with the align weights, as MSDBlock), type, squared; chaining iff the CV uses PBC and has > 1 atom (as CVSet)."""
    p = c.parameters
    ci = len(cfg["cv_kind"])
    pbc = 1 if (use_pbc and c.pbc) else 0
    cfg["cv_kind"].append(9)
    cfg["cv_atoms"] += [-1, -1, -1, -1]
    cfg["cv_pbc"].append(pbc)
    for k in ("msd_cv", "msd_optimal", "msd_squared", "msd_whole", "msd_n", "msd_atoms", "msd_ref", "msd_align",
              "msd_displace"):
        cfg.setdefault(k, [])
    atoms = [int(a) for a in c.atoms]
    cfg["msd_cv"].append(ci)
    cfg["msd_optimal"].append(1 if p["type"] == "optimal" else 0)
    cfg["msd_squared"].append(1 if p["squared"] else 0)
    cfg["msd_whole"].append(1 if (pbc and len(atoms) > 1) else 0)
    cfg["msd_n"].append(len(atoms))
    cfg["msd_atoms"] += atoms
    cfg["msd_ref"] += [float(v) for v in np.asarray(p["reference"], dtype=np.float64).reshape(-1)]
    cfg["msd_align"] += [float(v) for v in p["align"]]
    cfg["msd_displace"] += [float(v) for v in p["displace"]]


def _path_entries(cfg: dict, c, use_pbc: bool) -> None:
    """Append a PLUMED PATHMSD component (cv_kind 12, module 0.8.0, A3; contract §1.2): the CV row (block, lambda,
    component) and, if no earlier path CV has the same block (atoms, chaining, frames, weights - CVSet's MSDBlock key),
    the block: its atoms, raw frames and weights (the module normalises the weights and centres each frame with its
    align weights, as MSDBlock); chaining iff the CV uses PBC and has > 1 atom (as CVSet)."""
    p = c.parameters
    ci = len(cfg["cv_kind"])
    pbc = 1 if (use_pbc and c.pbc) else 0
    atoms = [int(a) for a in c.atoms]
    whole = 1 if (pbc and len(atoms) > 1) else 0
    cfg["cv_kind"].append(12)
    cfg["cv_atoms"] += [-1, -1, -1, -1]
    cfg["cv_pbc"].append(pbc)
    for k in ("path_cv", "path_blk", "path_lambda", "path_z", "pblk_n", "pblk_nf", "pblk_whole", "pblk_atoms",
              "pblk_ref", "pblk_align", "pblk_displace"):
        cfg.setdefault(k, [])
    key = (tuple(atoms), whole, p["frames"], p["align"], p["displace"])
    keys = cfg.setdefault("_path_keys", [])
    if key not in keys:
        keys.append(key)
        cfg["pblk_n"].append(len(atoms))
        cfg["pblk_nf"].append(len(p["frames"]))
        cfg["pblk_whole"].append(whole)
        cfg["pblk_atoms"] += atoms
        cfg["pblk_ref"] += [float(v) for v in np.asarray(p["frames"], dtype=np.float64).reshape(-1)]
        cfg["pblk_align"] += [float(v) for v in np.asarray(p["align"], dtype=np.float64).reshape(-1)]
        cfg["pblk_displace"] += [float(v) for v in np.asarray(p["displace"], dtype=np.float64).reshape(-1)]
    cfg["path_cv"].append(ci)
    cfg["path_blk"].append(keys.index(key))
    cfg["path_lambda"].append(float(p["lambda"]))
    cfg["path_z"].append(1 if p["component"] == "z" else 0)


def _gyrate_entries(cfg: dict, c, use_pbc: bool, masses) -> None:
    """Append a PLUMED GYRATION TYPE=RADIUS CV (contract §1.3) as a kind-9 MSD entry (module 0.4.1): reference 0, SIMPLE,
    not squared, align = displace = 1 (center geometric) or the atoms' masses (center mass), atoms made whole by
    PLUMED's chaining (msd_whole 1, the contract §1 group rule since 2026-11-15; module 0.4.1-0.8.5 runtimes sent 2 =
    against the first atom) iff the CV uses PBC and has > 1 atom.
    MSD = sum w~_i |x_i - c|^2 = Rg^2 and the value is its square root."""
    p = c.parameters
    atoms = [int(a) for a in c.atoms]
    if p.get("center", "geometric") == "geometric":
        w = [1.0] * len(atoms)
    else:
        if masses is None:
            raise ValueError(f"force_backend molink: gyrate {c.name} with center mass needs the System's masses")
        w = [float(masses[a]) for a in atoms]
    ci = len(cfg["cv_kind"])
    pbc = 1 if (use_pbc and c.pbc) else 0
    cfg["cv_kind"].append(9)
    cfg["cv_atoms"] += [-1, -1, -1, -1]
    cfg["cv_pbc"].append(pbc)
    for k in ("msd_cv", "msd_optimal", "msd_squared", "msd_whole", "msd_n", "msd_atoms", "msd_ref", "msd_align",
              "msd_displace"):
        cfg.setdefault(k, [])
    cfg["msd_cv"].append(ci)
    cfg["msd_optimal"].append(0)
    cfg["msd_squared"].append(0)
    cfg["msd_whole"].append(1 if (pbc and len(atoms) > 1) else 0)   # chaining (contract §1, 2026-11-15; was 2)
    cfg["msd_n"].append(len(atoms))
    cfg["msd_atoms"] += atoms
    cfg["msd_ref"] += [0.0] * (3 * len(atoms))
    cfg["msd_align"] += w
    cfg["msd_displace"] += w


def _hyd_entries(cfg: dict, c, use_pbc: bool, neighbor_list: bool = False) -> None:
    """Append a hydration CV (cv_kind 10, module 0.5.0, A1; contract §1.4): the resolved solvent and solute atoms (in
    the order given; the module checks they are disjoint), r_on / r_off; pair vectors minimum-imaged iff the CV uses PBC
    (as HydrationBlock)."""
    p = c.parameters
    solvent, solute = ([int(a) for a in g] for g in c.atoms)
    ci = len(cfg["cv_kind"])
    cfg["cv_kind"].append(10)
    cfg["cv_atoms"] += [-1, -1, -1, -1]
    cfg["cv_pbc"].append(1 if (use_pbc and c.pbc) else 0)
    for k in ("hyd_cv", "hyd_r_on", "hyd_r_off", "hyd_nw", "hyd_nl", "hyd_solvent", "hyd_solute"):
        cfg.setdefault(k, [])
    cfg["hyd_cv"].append(ci)
    cfg["hyd_r_on"].append(float(p["r_on"]))
    cfg["hyd_r_off"].append(float(p["r_off"]))
    cfg["hyd_nw"].append(len(solvent))
    cfg["hyd_nl"].append(len(solute))
    cfg["hyd_solvent"] += solvent
    cfg["hyd_solute"] += solute
    cfg.setdefault("hyd_list", []).append(1 if neighbor_list else 0)
    if neighbor_list:                                   # attached to the MOLINKForce by _attach_lists
        cfg.setdefault("_hyd_lists", []).append((f"hyd{ci}", solvent, solute, float(p["r_off"])))


def _st_entries(cfg: dict, c, use_pbc: bool, neighbor_list: bool = False) -> None:
    """Append a Steinhardt q4 / q6 / local_q* CV (cv_kind 13, module 0.8.2, A6; contract §1.5): centres and neighbours (one group:
    both the same), l, the §1.1 switch with its cutoff; pair vectors minimum-imaged iff the CV uses PBC. With
    neighbor_list (module 0.8.3) the CV's molink list "st<CV index>" is declared: groupA = centres, groupB = neighbours
    if the groups are disjoint, else groupA = their union (centres first) and groupB empty (pairs inside groupA)."""
    p = c.parameters
    centres, neigh = [int(a) for a in c.atoms[0]], [int(a) for a in c.atoms[-1]]
    ci = len(cfg["cv_kind"])
    cfg["cv_kind"].append(13)
    cfg["cv_atoms"] += [-1, -1, -1, -1]
    cfg["cv_pbc"].append(1 if (use_pbc and c.pbc) else 0)
    for k in ("st_cv", "st_l", "st_r0", "st_nn", "st_start", "st_end", "st_na", "st_nb", "st_centres", "st_neigh"):
        cfg.setdefault(k, [])
    cfg["st_cv"].append(ci)
    cfg["st_l"].append(int(c.kind[-1]))
    loc = c.kind.startswith("local_")                    # module 0.8.4 (finish_config drops these if none is LOCAL)
    for k, v in zip(ST_LOCAL_KEYS, (1 if loc else 0, p.get("local_r0", 0.0), p.get("local_nn", 0),
                                    p.get("local_cutoff_start", 0.0), p.get("local_cutoff", 0.0))):
        cfg.setdefault(k, []).append(float(v) if k != "st_local" and k != "st_lnn" else int(v))
    cfg["st_r0"].append(float(p["r0"]))
    cfg["st_nn"].append(int(p["nn"]))
    cfg["st_start"].append(float(p["cutoff_start"]))
    cfg["st_end"].append(float(p["cutoff"]))
    cfg["st_na"].append(len(centres))
    cfg["st_nb"].append(len(neigh))
    cfg["st_centres"] += centres
    cfg["st_neigh"] += neigh
    cfg.setdefault("st_list", []).append(1 if neighbor_list else 0)
    if neighbor_list:                                   # attached to the MOLINKForce by _attach_lists
        if set(centres).isdisjoint(neigh):
            a, b = centres, neigh
        else:
            a, b = centres + [j for j in neigh if j not in set(centres)], []
        cfg.setdefault("_hyd_lists", []).append((f"st{ci}", a, b, float(p["cutoff"])))
        if loc:                                         # module 0.8.5: LOCAL pairs from "stl<CV index>" (the centres)
            cfg["_hyd_lists"].append((f"stl{ci}", centres, [], float(p["local_cutoff"])))


def _pad_grp(cfg: dict, n_cv: int) -> None:
    """Keep cv_grp (4 per CV, -1 = atom; module 0.6.0), cv_par (3 per CV) and cv_mate (one per CV, -1 = none; both 0.8.32)
    aligned with the CVs, each only if some CV uses it."""
    for key, k, fill in (("cv_grp", 4, -1), ("cv_par", 3, 0.0), ("cv_mate", 1, -1)):
        if key in cfg:
            cfg[key] += [fill] * (k * n_cv - len(cfg[key]))


def _module_on(host, cfg: dict):
    """(MOLINKForce, trailing module argument): a new Force with ost_geom_bias as its only module, or one more module on `host`
    (molink M-B: one gather / scatter for all; every module numbers its own globals, tables and lists from 0). The argument is () for
    module 0, so calls look as before to molink builds without addModule."""
    lib = module_library("ost_geom_bias")
    if host is not None:
        return host, (host.addModule(lib, json.dumps(cfg)),)
    f = molinkforce().MOLINKForce("abi.module")
    f.setModuleLibrary(lib)
    f.setModuleConfig(json.dumps(cfg))
    return f, ()


def many_modules() -> bool:
    """does the molink build take several modules on one Force"""
    return hasattr(molinkforce().MOLINKForce, "addModule")


def _attach_lists(force, lists, module=()) -> None:
    """Declare the hydration neighbor lists (module 0.7.0) on the MOLINKForce, before any Context is created."""
    for name, a, b, dmax in lists:
        if not hasattr(force, "addNeighborList"):
            raise RuntimeError("hydration_ / steinhardt_neighbor_list need molink's neighbor-list build (MOLINKForce.addNeighborList; "
                               "OM_ES_MOLINK_BUILD = .../build/np-*/cuda)")
        force.addNeighborList(name, [int(i) for i in a], [int(j) for j in b], float(dmax), *module)


def finish_config(cfg: dict) -> dict:
    """Pad cv_grp to every CV of the finished configuration (CVs appended after the groups use atoms only) and drop
    the assembler's bookkeeping key."""
    _pad_grp(cfg, len(cfg["cv_kind"]))
    if not any(cfg.get("st_local", [])):                 # no LOCAL_Q CV: keep the config readable by modules < 0.8.4
        for k in ST_LOCAL_KEYS:
            cfg.pop(k, None)
    cfg.pop("_grp_keys", None)
    cfg.pop("_path_keys", None)
    return cfg


def _group_index(cfg: dict, group, center: str, whole: bool, masses, name: str) -> int:
    """Index of the group point (atoms, center, whole) in cfg's grp_* lists, added if new (module 0.6.0; as CVSet's
    point_id: COM with the System's masses, or the geometric centre; made whole by chaining if whole, module 0.8.6)."""
    for k in ("grp_n", "grp_whole", "grp_atoms", "grp_w"):
        cfg.setdefault(k, [])
    if center == "geometric":
        w = [1.0] * len(group)
    elif center == "weights":                            # masses = one weight per group atom (dipole)
        w = [float(v) for v in masses]
    else:
        if masses is None:
            raise ValueError(f"force_backend molink: CV {name}: a COM point needs the System's masses")
        w = [float(masses[a]) for a in group]
        if sum(w) <= 0:
            raise ValueError(f"group {group}: total mass is zero")
    key = (tuple(int(a) for a in group), tuple(w), int(whole))
    keys = cfg.setdefault("_grp_keys", [])
    if key in keys:
        return keys.index(key)
    keys.append(key)
    if "cv_grp" not in cfg:
        cfg["cv_grp"] = []
    cfg["grp_n"].append(len(group))
    cfg["grp_whole"].append(int(whole))
    cfg["grp_atoms"] += list(key[0])
    cfg["grp_w"] += w
    return len(keys) - 1


def _add_cv(cfg: dict, kind: int, atoms, groups, pbc: int, par=None) -> int:
    """Append a geometric CV row (atoms / groups: one per point, -1 where the other is used) and return its index."""
    ci = len(cfg["cv_kind"])
    cfg["cv_kind"].append(int(kind))
    cfg["cv_atoms"] += [int(a) for a in atoms] + [-1] * (4 - len(atoms))
    cfg["cv_pbc"].append(int(pbc))
    if any(g >= 0 for g in groups) or "cv_grp" in cfg:
        cfg.setdefault("cv_grp", [])
        _pad_grp(cfg, ci)
        cfg["cv_grp"] += [int(g) for g in groups] + [-1] * (4 - len(groups))
    if par is not None:
        cfg.setdefault("cv_par", [])
        _pad_grp(cfg, ci)
        cfg["cv_par"] += [float(v) for v in par] + [0.0] * (3 - len(par))
    return ci


def _points(cfg: dict, atoms, center: str, pbc: int, masses, name: str):
    """(atoms, groups) of a list of points, as cv_atoms / cv_grp take them"""
    a, g = [], []
    for e in atoms:
        group = e if isinstance(e, tuple) else (e,)
        one = len(group) == 1
        a.append(int(group[0]) if one else -1)
        g.append(-1 if one else _group_index(cfg, group, center, bool(pbc), masses, name))
    return a, g


def _dipole_entry(cfg: dict, c, pbc: int) -> None:
    """dipole (module 0.8.32): mu = sum q'_i x_i = Q (C+ - C-), q' = q - mean(q), Q = sum of the positive q' (= minus the
    sum of the negative ones), C+ / C- = the centres of all atoms (one chain, as CVSet) with weights max(q', 0) / max(-q', 0)."""
    if c.parameters.get("charges") is None:
        raise ValueError(f"CV {c.name}: dipole charges missing (PathABias fills them from the System)")
    q = np.asarray(c.parameters["charges"], dtype=np.float64)
    q = q - q.mean()
    pos, neg = np.maximum(q, 0.0), np.maximum(-q, 0.0)
    total = float(pos.sum())
    if not (total > 0 and neg.sum() > 0):                # equal charges: mu = 0
        pos = neg = np.ones(len(q))
        total = 0.0
    atoms = [int(a) for a in c.atoms]
    g = [_group_index(cfg, atoms, "weights", bool(pbc), w, c.name) for w in (neg, pos)]
    _add_cv(cfg, 22 + NORM_XYZ.index(c.parameters["component"]), [-1, -1], g, pbc, [total])


def _mate_rows(cfg: dict, split, use_pbc: bool, masses) -> None:
    """The second rows of plane_angle / puckering CVs (points 3-5), after every CV of the configuration; split: (index, CV)."""
    for ci, c in split:
        pbc = cfg["cv_pbc"][ci]
        a, g = _points(cfg, c.atoms[3:], c.parameters.get("center", "mass"), pbc, masses, c.name)
        m = _add_cv(cfg, 32 if len(a) == 3 else 33, a, g, pbc)
        cfg.setdefault("cv_mate", [])
        _pad_grp(cfg, m + 1)
        cfg["cv_mate"][ci], cfg["cv_mate"][m] = m, ci


def _torsion_sums(names, byname: dict) -> dict:
    """byname with every alphabeta / dihcor CV reachable from `names` written as a COMBINE of trigs of torsions (any module
    with comb_func, >= 0.8.14): alphabeta = sum c (1 + cos(phi - ref)) / 2, dihcor = sum (1 + cos(phi - psi)) / 2, where
    phi - psi is a combine of its own. Equal torsions of one CV are evaluated once. The added CVs live in this
    configuration only, under names the user's CVs do not have."""
    from ..spec.cv import CVSpec
    out = dict(byname)
    todo, seen = list(names), set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        c = out[name]
        if c.kind in DERIVED_KINDS:
            todo += list(c.parameters["args"])
        if c.kind not in ("alphabeta", "dihcor"):
            continue
        tors, trigs, half = {}, [], []

        def add(tag, *spec):
            new = name + tag
            while new in out:
                new += "x"
            out[new] = CVSpec(new, *spec)
            return new

        def torsion(atoms):
            key = tuple(int(a) for a in atoms)
            if key not in tors:
                tors[key] = add(f"t{len(tors)}", "torsion", key, c.pbc, {})
            return tors[key]

        for i, t in enumerate(c.atoms):
            if c.kind == "alphabeta":
                arg, ref, cf = torsion(t), float(c.parameters["reference"][i]), float(c.parameters["coefficient"][i])
            else:
                ref, cf = 0.0, 1.0
                arg = add(f"d{i}", "combine", (), True, {"args": [torsion(t[:4]), torsion(t[4:])], "coefficients": [1.0, -1.0],
                                                         "offsets": [0.0, 0.0], "powers": [1.0, 1.0]})
            trigs.append(add(f"c{i}", "trig", (), True, {"args": [arg], "function": "cos", "coefficient": 1.0,
                                                         "multiplier": 1.0, "offset": ref}))
            half.append(0.5 * cf)
        out[name] = CVSpec(name, "combine", (), True, {"args": trigs, "coefficients": half, "offsets": [-1.0] * len(trigs),
                                                       "powers": [1.0] * len(trigs)})
    return out


def _combine_cv(cfg: dict) -> int:
    """Append a COMBINE CV entry (cv_kind 11, module 0.6.0; contract §1) and return its module index; its rows are
    appended by _combine_rows once every CV has an index."""
    ci = len(cfg["cv_kind"])
    cfg["cv_kind"].append(11)
    cfg["cv_atoms"] += [-1, -1, -1, -1]
    cfg["cv_pbc"].append(0)
    return ci


def _combine_rows(cfg: dict, c, ci: int, index: dict, byname) -> None:
    """COMBINE rows of CV c (module index ci): one row per argument (module CV index, coefficient, offset, power, the
    argument's period for the wrap); a trig CV is one row with comb_pow = its multiplier and comb_func 1 (cos) / 2
    (sin) (module 0.8.14; comb_func is written only once some row needs it). Rows go in topological order (an inner combine's rows before any row that reads
    it; module 0.8.8 checks it and evaluates nested combines layer by layer, docs/design_cvgraph.md S6)."""
    for k in ("comb_cv", "comb_arg", "comb_coef", "comb_off", "comb_pow", "comb_period"):
        cfg.setdefault(k, [])
    if c.kind == "cvpath":                          # module 0.8.14: one CVPATH row (comb_func 3) + its path tables
        p = c.parameters
        if len(p["args"]) > 8 or len(p["frames"]) > 64:
            raise ValueError(f"force_backend molink: cvpath {c.name}: at most 8 arguments and 64 frames "
                             f"(got {len(p['args'])}, {len(p['frames'])})")
        for k in ("cp_lambda", "cp_comp", "cp_nargs", "cp_nframes", "cp_args", "cp_coef", "cp_period", "cp_frames"):
            cfg.setdefault(k, [])
        if "comb_func" not in cfg:
            cfg["comb_func"] = [0] * len(cfg["comb_cv"])
        q = len(cfg["cp_lambda"])
        cfg["comb_cv"].append(ci)
        cfg["comb_arg"].append(index[p["args"][0]])
        cfg["comb_coef"].append(1.0)
        cfg["comb_off"].append(0.0)
        cfg["comb_pow"].append(float(q))
        cfg["comb_period"].append(0.0)
        cfg["comb_func"].append(3)
        cfg["cp_lambda"].append(float(p["lambda"]))
        cfg["cp_comp"].append(0 if p["component"] == "s" else 1)
        cfg["cp_nargs"].append(len(p["args"]))
        cfg["cp_nframes"].append(len(p["frames"]))
        cfg["cp_args"] += [index[a] for a in p["args"]]
        cfg["cp_coef"] += [float(v) for v in p["coefficients"]]
        cfg["cp_period"] += [float(byname[a].period) for a in p["args"]]
        cfg["cp_frames"] += [float(v) for f in p["frames"] for v in f]
        return
    for a, co, of, pw, fn in derived_rows(c):
        if fn != 0 and "comb_func" not in cfg:      # module 0.8.14: trig rows; configs without one stay as before
            cfg["comb_func"] = [0] * len(cfg["comb_cv"])
        cfg["comb_cv"].append(ci)
        cfg["comb_arg"].append(index[a])
        cfg["comb_coef"].append(float(co))
        cfg["comb_off"].append(float(of))
        cfg["comb_pow"].append(float(pw))
        cfg["comb_period"].append(float(byname[a].period))
        if "comb_func" in cfg:
            cfg["comb_func"].append(int(fn))


def _cv_entries(cfg: dict, names, byname, use_pbc: bool, masses=None, hyd_list: bool = False,
                st_list: bool = False, share: bool = False) -> None:
    """Append the module's cv_* entries for the CVs `names` (in this order, so their module indices are
    len(cfg["cv_kind"]) + 0, 1, ... at the call), then the arguments of combine CVs that are not in `names`. Call
    finish_config before handing the configuration to the module.

    share (CVGraph S4-lite, docs/design_cvgraph.md): an rmsd CV identical to an earlier one of the module (atoms,
    reference, weights, type, squared, PBC) becomes a COMBINE with coefficient 1 on it, so the MSD is evaluated once;
    same value, forces equal up to float rounding (the two dE/ds are added before the one gradient)."""
    from ..spec.cv import CVSpec
    names = list(names)
    byname = _torsion_sums(names, byname)
    base = len(cfg["cv_kind"])
    extra = []
    for name in names:
        c = byname[name]
        if c.kind in DERIVED_KINDS:  # every CV it depends on, transitively (nested combine, design_cvgraph.md S6)
            extra += [a for a in combine_closure(name, byname) if a not in names and a not in extra]
    order = names + extra
    index = {n: base + i for i, n in enumerate(order)}
    combs, msd_seen, split = [], {}, []
    for name in order:
        c = byname[name]
        _pad_grp(cfg, len(cfg["cv_kind"]))
        if share and c.kind in MSD_KINDS:
            p = c.parameters
            key = (tuple(c.atoms), bool(use_pbc and c.pbc), p["type"], p["squared"], p["reference"], p["align"],
                   p["displace"])
            if key in msd_seen:
                c = byname[name] = CVSpec(name, "combine", (), True, {"args": [msd_seen[key]], "coefficients": [1.0],
                                                                     "offsets": [0.0], "powers": [1.0]})
            else:
                msd_seen[key] = name
        if c.kind in DERIVED_KINDS:  # combine / trig: a kind-11 CV whose rows follow (trig = one cos / sin row)
            combs.append(c)
            _combine_cv(cfg)
            continue
        if c.kind in PAIR_KINDS or c.kind in PAIR_FN:
            _pair_entries(cfg, c, use_pbc)
            continue
        if c.kind in SS_KINDS:
            _ss_entries(cfg, c, use_pbc)
            continue
        if c.kind in MSD_KINDS:
            _msd_entries(cfg, c, use_pbc)
            continue
        if c.kind in PATH_KINDS:
            _path_entries(cfg, c, use_pbc)
            continue
        if c.kind in GYRATE_KINDS:
            _gyrate_entries(cfg, c, use_pbc, masses)
            continue
        if c.kind in HYD_KINDS:
            _hyd_entries(cfg, c, use_pbc, hyd_list)
            continue
        if c.kind in ST_KINDS:
            _st_entries(cfg, c, use_pbc, st_list)
            continue
        if c.kind in ("dipole", "point_distance", "plane_angle", "puckering"):   # module 0.8.32
            _need_module(c, (0, 8, 32))
            pbc, p = 1 if (use_pbc and c.pbc) else 0, c.parameters
            if c.kind == "dipole":
                _dipole_entry(cfg, c, pbc)
            elif c.kind == "point_distance":
                _add_cv(cfg, 26 + NORM_XYZ.index(p["component"]), *_points(cfg, c.atoms, p.get("center", "mass"), pbc, masses, name), pbc, p["point"])
            else:
                split.append((_add_cv(cfg, SPLIT_KINDS[c.kind, p["component"]],
                                      *_points(cfg, c.atoms[:3], p.get("center", "mass"), pbc, masses, name), pbc), c))
            continue
        if c.kind not in NEED:
            raise ValueError(f"force_backend molink: CV {name} of kind {c.kind!r} has no MOLINK module yet "
                             f"(M1: {sorted(NEED)}; M3: {list(PAIR_KINDS) + list(PAIR_FN) + list(SS_KINDS) + list(MSD_KINDS) + list(GYRATE_KINDS)}; "
                             f"A1: {list(HYD_KINDS)}; A3: {list(PATH_KINDS)}; A6: {list(ST_KINDS)}; "
                             "docs/design_molink_leg.md)")
        if len(c.atoms) != NEED[c.kind]:
            raise ValueError(f"force_backend molink: CV {name} of kind {c.kind}: expected {NEED[c.kind]} points")
        if c.kind in CV_KINDS:
            kind = CV_KINDS[c.kind]
        elif c.kind == "position":
            kind = POSITION[c.parameters["component"]]
        else:
            kind = VEC_KINDS[c.kind, c.parameters.get("component", "angle")]
            _need_module(c, (0, 8, 29))
        pbc = 1 if (use_pbc and c.pbc) else 0
        center = c.parameters.get("center", "mass")
        cfg["cv_kind"].append(kind)
        slots_a, slots_g = [], []
        for e in c.atoms:
            group = e if isinstance(e, tuple) else (e,)
            if len(group) == 1:
                slots_a.append(int(group[0]))
                slots_g.append(-1)
            else:
                slots_a.append(-1)
                slots_g.append(_group_index(cfg, group, center, bool(pbc), masses, name))
        cfg["cv_atoms"] += slots_a + [-1] * (4 - len(slots_a))
        if "cv_grp" in cfg:                                       # some group exists (this CV's or an earlier one)
            _pad_grp(cfg, len(cfg["cv_kind"]) - 1)
            cfg["cv_grp"] += slots_g + [-1] * (4 - len(slots_g))
        cfg["cv_pbc"].append(pbc)
    _mate_rows(cfg, split, use_pbc, masses)
    # combine rows in topological order (stable: declaration order within a depth, so non-nested configurations get
    # the same rows in the same order as before 2026-11-20)
    depth = combine_depth([byname[n] for n in order])
    for c in sorted(combs, key=lambda c: depth[c.name]):
        _combine_rows(cfg, c, index[c.name], index, byname)


def geom_bias_config(cvs, biases, param_names, use_pbc: bool, masses=None, hyd_list: bool = False,
                     st_list: bool = False, share: bool = False) -> dict:
    """The setModuleConfig object of ost_geom_bias for the static biases (flat lists, see the .cu header)."""
    byname = {c.name: c for c in cvs}
    used = static_cvs(biases)
    cfg = {k: [] for k in ("cv_kind", "cv_atoms", "cv_pbc", "term_cv", "term_kind", "term_exp", "term_eps",
                           "term_offset", "term_period", "term_kappa", "term_at")}
    _cv_entries(cfg, used, byname, use_pbc, masses, hyd_list, st_list, share)
    finish_config(cfg)
    term_entries(cfg, biases, byname, {n: i for i, n in enumerate(used)}, param_names)
    return cfg


def static_cvs(biases) -> list:
    """The CVs the static biases use, first-use order."""
    used = []
    for b in biases:
        for cv in b.cvs:
            if cv not in used:
                used.append(cv)
    return used


def term_entries(cfg: dict, biases, byname, index: dict, param_names) -> None:
    """Append the term_* rows of the static biases: index = {CV name: module CV index}; kappa / at are indices into
    param_names (= the order of the MOLINKForce's addGlobalParameter calls)."""
    for k in ("term_cv", "term_kind", "term_exp", "term_eps", "term_offset", "term_period", "term_kappa", "term_at"):
        cfg.setdefault(k, [])
    for b in biases:
        if b.kind not in TERM_KINDS:
            raise ValueError(f"force_backend molink: bias {b.name} of kind {b.kind!r} is not a static bias")
        p = b.parameters
        for i, cv in enumerate(b.cvs):
            cfg["term_cv"].append(index[cv])
            cfg["term_kind"].append(TERM_KINDS[b.kind])
            wall = b.kind in ("upper_wall", "lower_wall")
            cfg["term_exp"].append(float(p["exp"][i]) if wall else 1.0 if b.kind == "linear" else 2.0)
            cfg["term_eps"].append(float(p["eps"][i]) if wall else 1.0)
            cfg["term_offset"].append(float(p["offset"][i]) if wall else 0.0)
            cfg["term_period"].append(float(byname[cv].period))
            cfg["term_kappa"].append(param_names.index(b.global_name("kappa", cv)))
            cfg["term_at"].append(param_names.index(b.global_name("at", cv)))


TERM_LINEAR = TERM_KINDS["linear"]   # module 0.8.23: E = kappa (s - at)


def cv_value_force(pa, byname: dict, cv: str, prefix: str):
    """A MOLINKForce whose energy is the value of CV `cv` (module >= 0.8.23: one linear term, kappa 1, at 0, period 0,
    so a torsion gives atan2's value): the MOLINK-leg counterpart of openmm_torchforce._cv_torchforce, as a
    CustomCVForce collective variable (lowrank_opes, docs/design_lowrank_opes.md). Combine CVs bring their closure
    (_cv_entries). Global parameters <prefix>one / <prefix>zero. Not periodic itself: the CustomCVForce must also hold
    a periodic collective variable (periodic_marker) so that its inner System is periodic and MOLINK passes the box."""
    cfg = {k: [] for k in ("cv_kind", "cv_atoms", "cv_pbc", "term_cv", "term_kind", "term_exp", "term_eps",
                           "term_offset", "term_period", "term_kappa", "term_at")}
    _cv_entries(cfg, [cv], byname, pa.use_pbc, pa.masses)
    finish_config(cfg)
    lists = cfg.pop("_hyd_lists", [])
    names = [prefix + "one", prefix + "zero"]
    for k, v in (("term_cv", 0), ("term_kind", TERM_LINEAR), ("term_exp", 1.0), ("term_eps", 1.0),
                 ("term_offset", 0.0), ("term_period", 0.0), ("term_kappa", 0), ("term_at", 1)):
        cfg[k].append(v)
    f = molinkforce().MOLINKForce("abi.module")
    f.setModuleLibrary(module_library("ost_geom_bias"))
    f.setModuleConfig(json.dumps(cfg))
    _attach_lists(f, lists)
    f.addGlobalParameter(names[0], 1.0)
    f.addGlobalParameter(names[1], 0.0)
    return f


def periodic_marker():
    """An empty periodic Force for a CustomCVForce that holds MOLINKForce collective variables: the inner System is
    then periodic, so MOLINK unwraps the coordinates and binds the box (AbiToolSCuda: unwrap = System PBC)."""
    m = mm.CustomBondForce("0")
    m.setUsesPeriodicBoundaryConditions(True)
    return m


class PathAMolink(PathABias):
    """PathABias with the static biases on a MOLINKForce (module ost_geom_bias). Attributes as PathABias; `force` is
    the MOLINKForce, `module_config` its configuration, `backend` = "molink".

    merge=True (CVGraph S1, docs/design_cvgraph.md, user CG1 / CG3 2026-11-20): no MOLINKForce of its own; the path B
    table bias's module (PathBMolink / PathBPBMolink with static=this) carries the static terms and global parameters,
    so every CV is evaluated once per step in one Force. `merged` is then True (recorded in the run identity)."""

    backend = "molink"

    def __init__(self, cvs, biases, system: mm.System, topology=None, *, force_group: int | None = None,
                 readout_device: str | None = None, hydration_neighbor_list: bool = False,
                 steinhardt_neighbor_list: bool = False, merge: bool = False, pair_share: bool = False, **ignored):
        super().__init__(cvs, biases, system, topology, cuda_graphs=False, readout_device=readout_device,
                         add_to_system=False)
        self.module = self.force = self.force_index = None
        self.module_config = None
        self.merged = bool(merge and self.biases)
        if not self.biases or self.merged:
            return
        self.module_config = geom_bias_config(self.cvs, self.biases, self.param_names, self.use_pbc, self.masses,
                                              hydration_neighbor_list, steinhardt_neighbor_list, pair_share)
        set_pair_share(self.module_config, pair_share)
        lists = self.module_config.pop("_hyd_lists", [])
        f = molinkforce().MOLINKForce("abi.module")
        f.setModuleLibrary(module_library("ost_geom_bias"))
        f.setModuleConfig(json.dumps(self.module_config))
        _attach_lists(f, lists)
        for g in self.param_names:
            f.addGlobalParameter(g, self.initial_parameters[g])
        if force_group is not None:
            f.setForceGroup(force_group)
        self.force = f
        self.force_index = system.addForce(f)

    @classmethod
    def from_config(cls, config, system, topology=None, **kw):
        return cls(config.cvs, config.biases, system, topology, **kw)


_SPLINE = {}


def _spline_lib():
    if "lib" not in _SPLINE:
        lib = ctypes.CDLL(module_library("ost_spline_host"))
        D = ctypes.POINTER(ctypes.c_double)
        lib.ost_spline1d.argtypes = [ctypes.c_int, D, D, ctypes.c_int, D]
        lib.ost_spline2d.argtypes = [ctypes.c_int, ctypes.c_int, D, D, D, ctypes.c_int, D]
        lib.ost_spline2d_mt.argtypes = [ctypes.c_int, ctypes.c_int, D, D, D, ctypes.c_int, D, ctypes.c_int]
        lib.ost_spline3d.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, D, D, D, D, ctypes.c_int, D]
        _SPLINE["lib"], _SPLINE["D"] = lib, D
    return _SPLINE["lib"], _SPLINE["D"]


SPLINE_MT_POINTS = 20000   # 2026-11-25: tables with at least this many nodes use SPLINE_MT_THREADS threads by default
SPLINE_MT_THREADS = 8


def _spline_threads(n_points: int = 0) -> int:
    """Threads of ost_spline2d_mt (bitwise equal for any count: experiments/2026-11-05_spline_mt/RESULTS.md, 390
    comparisons). OM_ES_SPLINE_THREADS overrides; otherwise 1 for small tables (threads did not help at 101x101 on the dev host)
    and SPLINE_MT_THREADS (at most the CPU count) from SPLINE_MT_POINTS nodes on (2026-11-25, RTX 5090 host, PTP1B
    composite 218x316: 5.87 ms with 1 thread, 3.27 ms with 8; experiments/2026-11-25_ptp1b_job_async/RESULTS.md)."""
    env = os.environ.get("OM_ES_SPLINE_THREADS")
    if env is not None:
        return max(1, int(env))
    if n_points >= SPLINE_MT_POINTS:
        return max(1, min(SPLINE_MT_THREADS, os.cpu_count() or 1))
    return 1


def spline_coefficients(values, shape, limits, periodic: bool) -> np.ndarray:
    """OpenMM's SplineFitter coefficients of a Continuous{1,2,3}DFunction table (values first axis fastest, nodes
    evenly spaced over [min, max] per axis) in the layout of ost_geom_bias (see its header)."""
    lib, D = _spline_lib()
    v = np.ascontiguousarray(values, dtype=np.float64)
    axes = [np.linspace(limits[2 * a], limits[2 * a + 1], n) for a, n in enumerate(shape)]
    ptr = lambda a: a.ctypes.data_as(D)
    if len(shape) == 1:
        d = np.zeros(shape[0])
        rc = lib.ost_spline1d(shape[0], ptr(axes[0]), ptr(v), int(periodic), ptr(d))
        out = np.concatenate([v, d])
    elif len(shape) == 2:
        # ost_spline2d_mt: OpenMM's create2DSpline arithmetic with per-axis prefactoring, bitwise equal to it and ~2x
        # faster single-threaded (experiments/2026-11-05_spline_mt/RESULTS.md); threads: _spline_threads (2026-11-25:
        # 8 from 20,000 nodes on). rc -2 = OpenMM's own refusal (e.g. periodic ends differ).
        out = np.zeros(16 * (shape[0] - 1) * (shape[1] - 1))
        rc = lib.ost_spline2d_mt(shape[0], shape[1], ptr(axes[0]), ptr(axes[1]), ptr(v), int(periodic), ptr(out),
                                 _spline_threads(shape[0] * shape[1]))
        if rc == -2:
            raise ValueError("spline coefficients: OpenMM refused the table (periodic: first and last nodes must be equal)")
    else:
        out = np.zeros(64 * (shape[0] - 1) * (shape[1] - 1) * (shape[2] - 1))
        rc = lib.ost_spline3d(shape[0], shape[1], shape[2], ptr(axes[0]), ptr(axes[1]), ptr(axes[2]), ptr(v),
                              int(periodic), ptr(out))
    if rc != 0:
        raise ValueError(f"spline coefficients: bad table shape {shape}")
    return out


def table_fit_on(shape, periodic) -> bool:
    """0.8.21 (docs/design_gpu_spline.md, user "走起" 2026-11-27; D3 / D4): a PathBMolink table is fitted on the device
    (module table_fit 1: only the node values are uploaded) when it is 2D and non-periodic, unless OM_ES_TABLE_FIT=host.
    The coefficients are bitwise those of spline_coefficients (V1), so the choice is recorded in run.json, not in the
    run identity."""
    mode = os.environ.get("OM_ES_TABLE_FIT", "device")
    if mode not in ("device", "host"):
        raise ValueError(f"OM_ES_TABLE_FIT must be 'device' or 'host', got {mode!r}")
    return mode == "device" and len(shape) == 2 and not any(periodic)


def _table_array(coeffs) -> np.ndarray:
    """Coefficients for MOLINKForce.setTableValues as a contiguous float64 ndarray: OpenMM's SWIG typemap for
    std::vector<double> (which molinkforce.i reuses) copies an ndarray in one go, whereas a Python list of 160k floats
    costs ~15 ms on the dev host (list build 10.6 + per-item conversion 4.6 ms vs 0.27 ms;
    experiments/2026-11-05_molink_table_commit/RESULTS.md). Values are identical."""
    return np.ascontiguousarray(coeffs, dtype=np.float64)


def set_pair_share(cfg: dict, on: bool) -> None:
    """CVGraph S2 (docs/design_cvgraph.md; module 0.8.8): pair terms with the same atoms, PBC flag and switch are
    evaluated once (same numbers as without sharing). Only sent when the module has pair CVs and sharing is on, so
    other configurations are byte-for-byte the 0.8.7 ones."""
    if on and cfg.get("pair_i") and not any(cfg.get("pcv_fn", [])):   # 0.8.20: no sharing with pcv_fn > 0
        cfg["pair_share"] = [1]


def _table_module_cvs(cfg: dict, table_cvs, pa, byname, hyd_list: bool, st_list: bool, share: bool = False) -> None:
    """CV entries of a path B table module: the table's CVs first (module indices 0..n-1, the table axes / families),
    then - if pa.merged (CVGraph S1) - the static biases' CVs not already there and their term_* rows, so the static
    terms and the table share one module and every CV is evaluated once."""
    names = list(table_cvs)
    if getattr(pa, "merged", False):
        names += [n for n in static_cvs(pa.biases) if n not in names]
    _cv_entries(cfg, names, byname, pa.use_pbc, pa.masses, hyd_list, st_list, share)
    finish_config(cfg)
    if getattr(pa, "merged", False):
        term_entries(cfg, pa.biases, byname, {n: i for i, n in enumerate(names)}, pa.param_names)


def _merged_globals(f, pa) -> None:
    """The static biases' global parameters on the merged module, same names and order as PathAMolink's own Force
    would have (term_kappa / term_at index this order); Context.setParameter reaches them unchanged."""
    if getattr(pa, "merged", False):
        for g in pa.param_names:
            f.addGlobalParameter(g, pa.initial_parameters[g])


class PathBMolink(PathBMetaD):
    """Path B single-table bias (metad / opes_metad / opes_explore / ves / opes_expanded) on a MOLINKForce: attributes,
    checks (periodic grids [-pi, pi], no mixed periodicity, VES bases), clamp limits (incl. the 8-ulp pull, interval),
    Sidecar method, stop rule (VES does not stop outside) and check_inside are PathBMetaD's (_init_table_spec /
    _clamp_limits; its constructor is not run: it would build the CustomCVForce); the table is the module's, its
    coefficients come from spline_coefficients. `values` are the node values as for PathBMetaD."""

    backend = "molink"

    def __init__(self, pa: PathABias, spec, system: mm.System, *, force_group: int | None = None,
                 hydration_neighbor_list: bool = False, steinhardt_neighbor_list: bool = False,
                 pair_share: bool = False, host=None, **ignored):
        """host (2026-12-24, composite): a path A / path B object whose MOLINKForce takes this table as one more module"""
        if host is not None and getattr(pa, "merged", False):
            raise ValueError(f"{spec.name}: host is for composite, where the static terms keep their own module")
        if spec.kind == "pbmetad":
            raise ValueError(f"{spec.name}: pbmetad uses PathBPBMolink (N one-dimensional families), not PathBMolink")
        # Sidecar method, VES stop rule and basis checks, periodicity checks, grid, table name: PathBMetaD's own code
        byname = self._init_table_spec(pa, spec)
        p = spec.parameters
        lo_hi = [(float(p["grid_min"][i]), float(p["grid_max"][i])) if self.periodic[i] else self._clamp_limits(i)
                 for i in range(len(self.cv_names))]
        cfg = {k: [] for k in ("cv_kind", "cv_atoms", "cv_pbc")}
        _table_module_cvs(cfg, self.cv_names, pa, byname, hydration_neighbor_list, steinhardt_neighbor_list, pair_share)
        set_pair_share(cfg, pair_share)
        lists = cfg.pop("_hyd_lists", [])
        cfg.update({"table_cv": list(range(len(self.cv_names))), "table_n": [int(n) for n in self.grid_shape],
                    "table_min": [float(p["grid_min"][i]) for i in range(len(self.cv_names))],
                    "table_max": [float(p["grid_max"][i]) for i in range(len(self.cv_names))],
                    "table_periodic": [1 if all(self.periodic) else 0],
                    "table_lo": [lh[0] for lh in lo_hi], "table_hi": [lh[1] for lh in lo_hi]})
        # 0.8.21: 2D non-periodic tables are fitted on the device (table_fit_on): `tables` = node values, the module
        # refits when the global <name>_mlk_table_seq changes (set_values bumps it); its slot follows the merged
        # static biases' globals (_merged_globals adds those first)
        self.table_fit = table_fit_on(self.grid_shape, self.periodic)
        self.table_seq_name, self.table_seq = f"{self.name}_mlk_table_seq", 0
        if self.table_fit:
            lims = self._limits()
            cfg.update({"table_fit": [1],
                        "table_seq": [len(pa.param_names) if getattr(pa, "merged", False) else 0],
                        "table_x": [float(v) for a, n in enumerate(self.grid_shape)
                                    for v in np.linspace(lims[2 * a], lims[2 * a + 1], n)]})
        # 0.8.22 (docs/design_opes_gpu_table.md): an OPES table is computed on the device from the Sidecar's kernels
        # (the Sidecar applies the same rule, sidecar.methods.opes.opes_gpu_table_on); `tables` = [n, zed, kdenorm,
        # 5 x capacity kernel rows], the kernel count in the global <name>_mlk_opes_n (-1 = the all-zero table)
        from ..sidecar.methods.opes import OPES_GPU_KINDS, opes_gpu_table_env
        self.opes_gpu = (self.table_fit and spec.kind in OPES_GPU_KINDS and len(self.cv_names) == 2
                         and opes_gpu_table_env())
        self.opes_n_name = f"{self.name}_mlk_opes_n"
        if self.opes_gpu:
            self._opes_config(cfg, spec, pa)
        self.module_config = cfg
        if self.opes_gpu:
            self._opes_buf = np.zeros(3 + 5 * self.opes_cap)
            self._opes_buf[:3] = (-1.0, 1.0, 1.0)
            table = self._opes_buf
            self.values = {"kernels": np.zeros((0, 5)), "zed": 1.0, "kdenorm": 1.0, "n": -1}
        else:
            table = _table_array(self.values) if self.table_fit else _table_array(self._coefficients(self.values))
        f, self._m = _module_on(None if host is None else host.force, cfg)
        self.table_index = f.addTable("bias", [len(table)], *self._m)
        f.setTableValues(self.table_index, table, *self._m)
        _attach_lists(f, lists, self._m)
        _merged_globals(f, pa)
        if self.table_fit:
            f.addGlobalParameter(self.table_seq_name, 0.0, *self._m)
        if self.opes_gpu:
            f.addGlobalParameter(self.opes_n_name, -1.0, *self._m)
        if force_group is not None:
            f.setForceGroup(force_group)
        self.cvforce = self.force = f
        self.force_index = system.addForce(f) if host is None else host.force_index

    OPES_KERNEL_CAPACITY = 65536   # design_opes_gpu_table.md D2 (OM_ES_OPES_KERNEL_CAP overrides)

    def _opes_config(self, cfg: dict, spec, pa) -> None:
        """The module keys of table_src 1: the Sidecar method's constants (the same functions), its grid's nodes
        (PlumedGrid.axes, the coordinates grid_values uses) and spacings, the kernel capacity and the n slot."""
        from ..sidecar.methods.metad import PlumedGrid
        p = spec.parameters
        if spec.kind == "opes_explore":
            from ..sidecar.methods.opes_explore import opes_explore_constants as consts
        else:
            from ..sidecar.methods.opes import opes_constants as consts
        c = consts(p)
        g = PlumedGrid(list(p["grid_min"]), list(p["grid_max"]), [int(n) for n in p["grid_bin"]], list(self.periodic))
        if [int(n) for n in g.nbin] != [int(n) for n in self.grid_shape]:
            raise ValueError(f"opes {self.name}: Sidecar grid {g.nbin} != table shape {self.grid_shape}")
        self.opes_cap = int(os.environ.get("OM_ES_OPES_KERNEL_CAP", self.OPES_KERNEL_CAPACITY))
        if self.opes_cap < 1:
            raise ValueError("OM_ES_OPES_KERNEL_CAP must be >= 1")
        seq_slot = cfg["table_seq"][0]
        cfg.update({"table_src": [1], "opes_scale": [float(c["kbt"] * c["prefactor"])], "opes_eps": [float(c["epsilon"])],
                    "opes_cut2": [float(c["cutoff2"])], "opes_vac": [float(c["val_at_cutoff"])],
                    "opes_cap": [self.opes_cap], "opes_n": [seq_slot + 1],
                    "opes_x": [float(v) for a in range(2) for v in g.axes[a]],
                    "opes_dx": [float(g.dx[0]), float(g.dx[1])]})

    def _set_opes(self, context: mm.Context, values) -> None:
        """design_opes_gpu_table.md B5: the Sidecar's {"kernels", "zed", "kdenorm"} (or a stored state with "n": -1)
        into the `tables` buffer, the kernel count into its global, then the version bump of 0.8.21."""
        if not isinstance(values, dict) or "kernels" not in values:
            raise ValueError(f"opes {self.name}: the MD computes this OPES table on the GPU and expects the Sidecar's "
                             f"kernels, got a {type(values).__name__} (Sidecar and MD disagree on OM_ES_OPES_TABLE / "
                             "OM_ES_TABLE_FIT / run.force_backend)")
        K = np.asarray(values["kernels"], dtype=np.float64).reshape(-1, 5)
        n = int(values.get("n", len(K)))
        if n > self.opes_cap:
            raise ValueError(f"opes {self.name}: {n} kernels exceed the GPU table capacity {self.opes_cap}; "
                             "rerun with a larger OM_ES_OPES_KERNEL_CAP (design_opes_gpu_table.md D2)")
        buf = self._opes_buf
        buf[0], buf[1], buf[2] = float(n), float(values["zed"]), float(values["kdenorm"])
        if n > 0:
            buf[3:3 + 5 * n] = K.ravel()
        if hasattr(self.force, "setTableValuesRange"):
            # molink B6 (build b6-20261127T102558): write only the header and the kernels in use; the plugin uploads
            # only the range that changed. Older builds: the whole capacity.
            self.force.setTableValuesRange(self.table_index, 0, buf[:3 + 5 * max(n, 0)], *self._m)
        else:
            self.force.setTableValues(self.table_index, buf, *self._m)
        context.setParameter(self.opes_n_name, float(n))
        self.values = {"kernels": np.array(K), "zed": float(values["zed"]), "kdenorm": float(values["kdenorm"])}
        if n < 0:
            self.values["n"] = -1

    def _coefficients(self, values):
        return spline_coefficients(values, self.grid_shape, self._limits(), all(self.periodic))

    def set_values(self, context: mm.Context, values) -> None:
        """Commit a new table (only between step() calls): host coefficients, then one upload."""
        if self.opes_gpu:
            self._set_opes(context, values)
            self.table_seq = max(self.table_seq, int(context.getParameter(self.table_seq_name))) + 1
            context.setParameter(self.table_seq_name, float(self.table_seq))
            self.force.updateParametersInContext(context)
            return
        if isinstance(values, dict):
            raise ValueError(f"metad {self.name}: got OPES kernels but this table is computed on the host "
                             "(Sidecar and MD disagree on OM_ES_OPES_TABLE / OM_ES_TABLE_FIT / run.force_backend)")
        if len(values) != len(self.values):
            raise ValueError(f"metad {self.name}: table has {len(values)} values, expected {len(self.values)}")
        # 2026-11-27 (1126-01, docs/design_boundary_binary.md C1): a float64 ndarray copy (a decoded RESULT table is a
        # read-only np.frombuffer; a list is converted), no Python float list; the same doubles
        vals = np.array(values, dtype=np.float64)
        if vals.ndim != 1:
            raise ValueError(f"metad {self.name}: table must be 1-D, got shape {vals.shape}")
        if self.table_fit:   # 0.8.21: node values only; the new version makes the module refit before its next use
            self.force.setTableValues(self.table_index, _table_array(vals), *self._m)
            # strictly above every value this Force has set and the Context's current value (a checkpoint restores
            # it): the module refits whenever the value differs from its last fit, so it must never come back
            self.table_seq = max(self.table_seq, int(context.getParameter(self.table_seq_name))) + 1
            context.setParameter(self.table_seq_name, float(self.table_seq))
        else:
            self.force.setTableValues(self.table_index, _table_array(self._coefficients(vals)), *self._m)
        self.force.updateParametersInContext(context)
        self.values = vals

    def cv_values(self, context: mm.Context) -> np.ndarray:
        raise NotImplementedError("PathBMolink has no CustomCVForce readout; use the PathABias readout (§5.5)")


class PathBPBMolink(PathBPBMetaD):
    """PBMetaD on a MOLINKForce (docs/design_pbmetad_molink.md, user decisions PM1-PM4 2026-11-18 "可以"; module
    0.8.7): the module's pb_* families evaluate PathBPBMetaD's bmin-shifted log-sum-exp natively. Checks, family grids,
    sizes / offsets, kT and check_inside are PathBPBMetaD's (_init_pb_spec; its constructor is not run: it would build
    the CustomCVForce). PM1: one runtime table "bias" holding the families' OpenMM 1D spline tables back to back
    ([y, y''] each, coefficients from spline_coefficients with the family's own periodic flag); PM2: at most 64
    families (the module's CV limit, refused by the module at create). `values` = the concatenated node values, as
    for PathBPBMetaD; set_values recomputes only the families that changed and uploads once."""

    backend = "molink"

    def __init__(self, pa: PathABias, spec, system: mm.System, *, force_group: int | None = None,
                 hydration_neighbor_list: bool = False, steinhardt_neighbor_list: bool = False,
                 pair_share: bool = False, **ignored):
        byname = self._init_pb_spec(pa, spec)
        n = len(self.cv_names)
        cfg = {k: [] for k in ("cv_kind", "cv_atoms", "cv_pbc")}
        _table_module_cvs(cfg, self.cv_names, pa, byname, hydration_neighbor_list, steinhardt_neighbor_list, pair_share)
        set_pair_share(cfg, pair_share)
        lists = cfg.pop("_hyd_lists", [])
        lo_hi = [self._limits(i) if self.periodic[i] else self._clamp_limits(i) for i in range(n)]
        cfg.update({"pb_cv": list(range(n)), "pb_n": [int(k) for k in self.sizes],
                    "pb_min": [self._limits(i)[0] for i in range(n)], "pb_max": [self._limits(i)[1] for i in range(n)],
                    "pb_periodic": [1 if per else 0 for per in self.periodic],
                    "pb_lo": [lh[0] for lh in lo_hi], "pb_hi": [lh[1] for lh in lo_hi], "pb_kbt": [float(self.kbt)]})
        self.module_config = cfg
        self._coeffs = [self._family_coefficients(self.values, i) for i in range(n)]
        f = molinkforce().MOLINKForce("abi.module")
        f.setModuleLibrary(module_library("ost_geom_bias"))
        f.setModuleConfig(json.dumps(cfg))
        self.table_index = f.addTable("bias", [int(sum(len(c) for c in self._coeffs))])
        f.setTableValues(self.table_index, _table_array(np.concatenate(self._coeffs)))
        _attach_lists(f, lists)
        _merged_globals(f, pa)
        if force_group is not None:
            f.setForceGroup(force_group)
        self.cvforce = self.force = f
        self.force_index = system.addForce(f)

    def _family_coefficients(self, values, i: int) -> np.ndarray:
        return spline_coefficients(self._family(values, i), (self.sizes[i],), list(self._limits(i)), self.periodic[i])

    def set_values(self, context: mm.Context, values) -> None:
        """Commit the concatenated family tables (only between step() calls): changed families' coefficients, one
        upload."""
        if len(values) != len(self.values):
            raise ValueError(f"pbmetad {self.name}: table has {len(values)} values, expected {len(self.values)} "
                             f"(families {self.sizes})")
        vals = [float(v) for v in values]
        for i in range(len(self.cv_names)):
            if self._family(vals, i) != self._family(self.values, i):
                self._coeffs[i] = self._family_coefficients(vals, i)
        self.force.setTableValues(self.table_index, _table_array(np.concatenate(self._coeffs)))
        self.force.updateParametersInContext(context)
        self.values = vals

    def cv_values(self, context: mm.Context) -> np.ndarray:
        raise NotImplementedError("PathBPBMolink has no CustomCVForce readout; use the PathABias readout (§5.5)")


class PathBEABFMolink(PathBEABF):
    """eABF (1 or 2 CVs) on a MOLINKForce (M2b). PathBEABF builds everything as usual (dummy pairs, k = 0 bonds,
    NonbondedForce entries, tether without PBC, lambda readout, table shape and limits); then its CustomCVForce (the
    last Force it added) is removed and replaced by one MOLINKForce running ost_geom_bias with: the xi CVs (M1 kinds),
    lambda_i = xdiff of pair i, springs 0.5 kappa_i wrap(xi_i - lambda_i)^2, one table over lambda (nodes at the bin
    edges, as PathBEABF; periodic: wrapped into [-pi, pi); non-periodic: clamped 8 ulp inside the grid) and the lambda
    walls as upper / lower wall terms with exp 2, eps 1, offset 0 (= PathBEABF's kappa step(arg) arg^2). kappa, the
    wall kappa / at are constant global parameters "<bias>_mlk_<...>". set_values uploads the table's spline
    coefficients (spline_coefficients)."""

    backend = "molink"

    def __init__(self, pa: PathABias, spec, system: mm.System, *, force_group: int | None = None,
                 hydration_neighbor_list: bool = False, steinhardt_neighbor_list: bool = False, **ignored):
        super().__init__(pa, spec, system, cuda_graphs=False, force_group=None)
        if self.force_index != system.getNumForces() - 1:
            raise RuntimeError("PathBEABFMolink: the CustomCVForce is not the last Force of the System")
        system.removeForce(self.force_index)
        byname = {c.name: c for c in pa.cvs}
        nd = 1 if self.nd == 1 else 2
        cv_names = [self.cv_name] if nd == 1 else list(self.cv_names)
        pairs = [self.dummies] if nd == 1 else self.pairs
        kappas = [self.kappa] if nd == 1 else list(self.kappa)
        p = spec.parameters
        lims = [self.limits[0:2]] if nd == 1 else [self.limits[0:2], self.limits[2:4]]
        shape = [len(self.values)] if nd == 1 else list(self.table_shape)
        cfg = {k: [] for k in ("cv_kind", "cv_atoms", "cv_pbc", "term_cv", "term_kind", "term_exp", "term_eps",
                               "term_offset", "term_period", "term_kappa", "term_at", "spring_a", "spring_b",
                               "spring_kappa", "spring_period")}
        _cv_entries(cfg, cv_names, byname, pa.use_pbc, pa.masses,          # CVs 0 .. nd-1: xi (then combine args)
                    hydration_neighbor_list, steinhardt_neighbor_list)    # 2026-11-15: neighbor lists as PathB
        lam0 = len(cfg["cv_kind"])                                # CVs lam0 .. lam0 + nd - 1: lambda
        for pr in pairs:
            cfg["cv_kind"].append(6)
            cfg["cv_atoms"] += [int(pr[0]), int(pr[1]), -1, -1]
            cfg["cv_pbc"].append(0)
        globals_ = []                                             # (name, value) in addGlobalParameter order
        period = 2 * math.pi if self.periodic else 0.0
        for i in range(nd):
            globals_.append((f"{self.name}_mlk_kappa_{i}", float(kappas[i])))
            cfg["spring_a"].append(i)
            cfg["spring_b"].append(lam0 + i)
            cfg["spring_kappa"].append(len(globals_) - 1)
            cfg["spring_period"].append(period)
        for wk, kind in (("lambda_lower_wall", 2), ("lambda_upper_wall", 1)):
            w = p.get(wk)
            if w is None:
                continue
            per_axis = [w] if nd == 1 else list(w)
            for i, wi in enumerate(per_axis):
                if wi is None:
                    continue
                globals_ += [(f"{self.name}_mlk_{wk}_kappa_{i}", float(wi["kappa"])),
                             (f"{self.name}_mlk_{wk}_at_{i}", float(wi["at"]))]
                cfg["term_cv"].append(lam0 + i)
                cfg["term_kind"].append(kind)
                cfg["term_exp"].append(2.0)
                cfg["term_eps"].append(1.0)
                cfg["term_offset"].append(0.0)
                cfg["term_period"].append(0.0)
                cfg["term_kappa"].append(len(globals_) - 2)
                cfg["term_at"].append(len(globals_) - 1)
        lo_hi = []
        for lo, hi in lims:
            if self.periodic:
                lo_hi.append((lo, hi))
            else:
                m = 8 * math.ulp(max(abs(lo), abs(hi)))
                lo_hi.append((lo + m, hi - m))
        finish_config(cfg)
        lists = cfg.pop("_hyd_lists", [])
        cfg.update({"table_cv": [lam0 + i for i in range(nd)], "table_n": [int(n) for n in shape],
                    "table_min": [float(l[0]) for l in lims], "table_max": [float(l[1]) for l in lims],
                    "table_periodic": [1 if self.periodic else 0], "table_lo": [l[0] for l in lo_hi],
                    "table_hi": [l[1] for l in lo_hi]})
        self.module_config = cfg
        self._shape, self._lims = shape, [x for l in lims for x in l]
        coeffs = spline_coefficients(self.values, self._shape, self._lims, self.periodic)
        f = molinkforce().MOLINKForce("abi.module")
        f.setModuleLibrary(module_library("ost_geom_bias"))
        f.setModuleConfig(json.dumps(cfg))
        _attach_lists(f, lists)
        for g, v in globals_:
            f.addGlobalParameter(g, v)
        self.table_index = f.addTable("bias", [len(coeffs)])
        f.setTableValues(self.table_index, _table_array(coeffs))
        if force_group is not None:
            f.setForceGroup(force_group)
        self.cvforce = self.force = f
        self.force_index = system.addForce(f)

    def set_values(self, context: mm.Context, values) -> None:
        if len(values) != len(self.values):
            raise ValueError(f"eabf {self.name}: table has {len(values)} values, expected {len(self.values)}")
        vals = [float(v) for v in values]
        coeffs = spline_coefficients(vals, self._shape, self._lims, self.periodic)
        self.force.setTableValues(self.table_index, _table_array(coeffs))
        self.force.updateParametersInContext(context)
        self.values = vals


__all__ = ["PathAMolink", "PathBMolink", "PathBEABFMolink", "geom_bias_config", "molinkforce", "module_library", "spline_coefficients"]


class OpesKernelsNative:
    """Kernel-sum OPES on one MOLINKForce (module 0.8.25 ok_*, 2026-12-12; d up to 8 needs 0.8.26, 12-15; the MOLINK form of IBS-OPES's
    LiveOPES3DModule): B(y) = pref logaddexp(log p(y) - log Z, log eps), log p = logsumexp_k (logw_k - 1/2 sum_j
    is_kj (y_j - c_kj)^2), y = the d (1-8) non-periodic CVs `cv_names` of pa (e.g. COMBINE projections of native
    features), or with dz (module ok_dz) y = A r + b, r = the `cv_names` (up to 64), A / b in the table, so the
    projection can be set after the Context exists; diagonal widths, every kernel. The caller owns deposition / merging / Z; set_values uploads the whole
    kernel table [n, log Z, log eps, pref, capacity x (c (d), is (d), logw)] - no globals, so inside a CustomCVForce it
    is enough to write the inner clone (inner_force). Without `system` the force is only built (self.force), e.g. to be
    added to a CustomCVForce as a collective variable."""

    backend = "molink"

    def __init__(self, pa: PathABias, cv_names, capacity: int, system: mm.System | None = None, *,
                 dz: int | None = None, force_group: int | None = None, hydration_neighbor_list: bool = False,
                 steinhardt_neighbor_list: bool = False, pair_share: bool = False, **ignored):
        self.cv_names = list(cv_names)
        self.n_in, self.cap = len(self.cv_names), int(capacity)
        self.proj = dz is not None          # 12-12 (IBS-OPES): y = A r + b with A, b in the table (module ok_dz)
        self.d = int(dz) if self.proj else self.n_in
        if not 1 <= self.d <= 8:          # 12-15 (IBS-OPES 6D/7D): 1-8 with module 0.8.26 (0.8.25: 1-4)
            raise ValueError(f"OpesKernelsNative: 1-8 kernel dimensions, got {self.d}")
        byname = {c.name: c for c in pa.cvs}
        per = [n for n in self.cv_names if byname[n].period > 0]
        if per and self.proj:
            raise ValueError(f"OpesKernelsNative: periodic CVs {per} cannot go through a projection")
        cfg, lists = self.build_config(pa, self.cv_names, self.cap, dz, hydration_neighbor_list,
                                       steinhardt_neighbor_list, pair_share)
        self.module_config = cfg
        empty = self.pack(np.zeros((0, self.d)), np.ones((0, self.d)), np.zeros(0), 0.0, 0.0, 0.0)
        f = molinkforce().MOLINKForce("abi.module")
        f.setModuleLibrary(module_library("ost_geom_bias"))
        f.setModuleConfig(json.dumps(cfg))
        self.table_index = f.addTable("okernels", [len(empty)])
        f.setTableValues(self.table_index, empty)
        _attach_lists(f, lists)
        _merged_globals(f, pa)
        if force_group is not None:
            f.setForceGroup(force_group)
        self.force = f
        self.force_index = None if system is None else system.addForce(f)

    @staticmethod
    def build_config(pa, cv_names, capacity: int, dz: int | None = None, hyd_list: bool = False, st_list: bool = False,
                     pair_share: bool = False):
        """(module config, neighbour lists); needs no molink build, so runtime.check uses it to see whether the module
        has these CVs."""
        cfg = {k: [] for k in ("cv_kind", "cv_atoms", "cv_pbc")}
        _table_module_cvs(cfg, list(cv_names), pa, {c.name: c for c in pa.cvs}, hyd_list, st_list, pair_share)
        set_pair_share(cfg, pair_share)
        lists = cfg.pop("_hyd_lists", [])
        cfg.update({"ok_cv": list(range(len(cv_names))), "ok_cap": [int(capacity)]})
        if dz is not None:
            cfg["ok_dz"] = [int(dz)]
        per = [1 if c.period > 0 else 0 for n in cv_names for c in pa.cvs if c.name == n]
        if any(per):
            cfg["ok_per"] = per                         # angles (module 0.8.27): von Mises kernels, bias/kernel_table.py
        return cfg, lists

    def pack(self, centers, inv_s2, logw, log_z: float, log_eps: float, pref: float, A=None, b=None) -> np.ndarray:
        """the module table: the first n = len(logw) rows hold the kernels, the rest of the capacity is zero. With dz
        (projection mode) also A (dz x n_in) and b (dz): y = A r + b; None = zeros (before the fit; with no kernels
        and pref 0 the bias is 0 everywhere)."""
        c = np.asarray(centers, dtype=np.float64).reshape(-1, self.d)
        n = len(c)
        if n > self.cap:
            raise ValueError(f"OpesKernelsNative: {n} kernels exceed the capacity {self.cap}")
        head = 4 + (self.d * self.n_in + self.d if self.proj else 0)
        buf = np.zeros(head + self.cap * (2 * self.d + 1))
        buf[:4] = (float(n), float(log_z), float(log_eps), float(pref))
        if self.proj:
            if A is not None:
                buf[4:4 + self.d * self.n_in] = np.asarray(A, dtype=np.float64).reshape(self.d, self.n_in).ravel()
            if b is not None:
                buf[4 + self.d * self.n_in:head] = np.asarray(b, dtype=np.float64).reshape(self.d)
        elif A is not None or b is not None:
            raise ValueError("OpesKernelsNative: A / b need the projection mode (dz)")
        rows = buf[head:].reshape(self.cap, 2 * self.d + 1)
        rows[:n, :self.d] = c
        rows[:n, self.d:2 * self.d] = np.asarray(inv_s2, dtype=np.float64).reshape(n, self.d)
        rows[:n, 2 * self.d] = np.asarray(logw, dtype=np.float64).reshape(n)
        return _table_array(buf)

    def set_values(self, context: mm.Context, packed, force=None) -> None:
        """upload a packed table (only between step() calls). Inside a CustomCVForce pass the inner context and its
        own force: f, inner = OpesKernelsNative.inner_force(cvforce, outer_context, index)."""
        f = self.force if force is None else force
        f.setTableValues(self.table_index, np.asarray(packed, dtype=np.float64))
        f.updateParametersInContext(context)

    @staticmethod
    def inner_force(cvforce, outer_context: mm.Context, index: int):
        """(the MOLINKForce clone that the inner Context of `cvforce` evaluates, that inner Context). The inner
        Context holds clones of the collective variables, so the Python object that was added cannot update it
        (OpenMM: "This Force is not present in the Context"); globals of inner forces follow the outer Context."""
        inner = cvforce.getInnerContext(outer_context)
        return molinkforce().MOLINKForce.cast(inner.getSystem().getForce(int(index))), inner


def _need_kernel_module(name: str, d: int, periodic: bool = False) -> None:
    need, have = kernel_module_version(d, periodic), module_version()
    if have < need:
        raise RuntimeError(f"bias {name}: {d} kernel dimensions{' with angles' if periodic else ''} need ost_geom_bias >= {'.'.join(map(str, need))}, "
                           f"{module_library('ost_geom_bias')} is {'.'.join(map(str, have))} (choose a build with "
                           "OM_ES_MOLINK_MODULES)")


class KernelTableBias:
    """Static bias kind kernel_table (2026-12-22, plan 12-16 T132): the fixed table of bias/kernel_table.py on one
    OpesKernelsNative force. The table is uploaded before the Context exists and never changes."""

    backend = "molink"

    def __init__(self, pa: PathABias, spec, table, system: mm.System, **nl):
        table.check_bias(spec, pa.cvs)
        _need_kernel_module(spec.name, table.d, any(table.periodic))
        self.spec, self.name, self.table = spec, spec.name, table
        cap = spec.parameters.get("capacity") or max(1, table.n)
        self.native = ok = OpesKernelsNative(pa, table.cvs, cap, system, dz=None if table.A is None else table.d, **nl)
        self.force, self.force_index = ok.force, ok.force_index
        self.packed = ok.pack(table.centers, 1.0 / table.sigma ** 2, table.logw, table.log_z, table.log_eps,
                              table.pref, A=table.A, b=table.b)
        ok.force.setTableValues(ok.table_index, self.packed)


class PathBKernels:
    """opes_kernels on the MD side (2026-12-22, plan 12-16 T133; Sidecar method sidecar/methods/opes_kernels.py): the
    committed {kernels (n x (1 + 2d)), zed, kdenorm} become one OpesKernelsNative table upload. CV readout is the
    PathABias readout (contract §5.5), as PathBMolink."""

    method = "opes_kernels"
    backend = "molink"

    def __init__(self, pa: PathABias, spec, system: mm.System, **nl):
        from ..sidecar.methods.opes import opes_constants
        self.spec, self.name, self.cv_names = spec, spec.name, list(spec.cvs)
        p = spec.parameters
        self.A = None if p.get("projection") is None else np.array(p["projection"], dtype=np.float64)
        self.b = None if self.A is None else np.array(p["projection_offset"], dtype=np.float64)
        self.d = len(self.cv_names) if self.A is None else len(self.A)
        from ..bias.kernel_table import periodic_flags
        _need_kernel_module(spec.name, self.d, any(periodic_flags(spec.name, spec.cvs, {c.name: c for c in pa.cvs}, self.A is not None)))
        c = opes_constants(p)
        self.log_eps, self.pref = float(np.log(c["epsilon"])), c["kbt"] * c["prefactor"]
        self.native = OpesKernelsNative(pa, self.cv_names, p["capacity"], system,
                                        dz=None if self.A is None else self.d, **nl)
        self.force, self.force_index = self.native.force, self.native.force_index
        self.values = {"kernels": np.zeros((0, 1 + 2 * self.d)), "zed": 1.0, "kdenorm": 1.0}
        self.force.setTableValues(self.native.table_index, self._pack(self.values))

    def _pack(self, v) -> np.ndarray:
        K = np.asarray(v["kernels"], dtype=np.float64).reshape(-1, 1 + 2 * self.d)
        return self.native.pack(K[:, 1:1 + self.d], 1.0 / K[:, 1 + self.d:] ** 2,
                                np.log(K[:, 0]) - np.log(float(v["kdenorm"])), float(np.log(float(v["zed"]))),
                                self.log_eps, self.pref, A=self.A, b=self.b)

    def set_values(self, context: mm.Context, values) -> None:
        """commit a new kernel list (only between step() calls)."""
        self.native.set_values(context, self._pack(values))
        self.values = values

    def cv_values(self, context: mm.Context) -> np.ndarray:
        raise NotImplementedError("PathBKernels has no CustomCVForce readout; use the PathABias readout (§5.5)")

    def check_inside(self, s, step: int) -> None:
        pass   # no grid


class PathBLowRankNative:
    """lowrank_opes on one MOLINKForce (module 0.8.23 lr_*; subspace mode needs 0.8.24 lr_dz, docs/design_lowrank_opes.md, 2026-12-09): the module
    evaluates the Sidecar's density directly (basis sums, no tables to fit; one thread per factor), so there is no
    CustomCVForce. CVs are the bias CVs at module indices 0..d-1 (_table_module_cvs). The runtime table "lowrank" holds
    [on, zed, pi (R), mu (K x dn), Q (K x dn x dn), w (R x d x NB)] of the committed target {mu, Q, pi, w, zed, fitted};
    set_values uploads it. CV readout is the PathABias readout (§5.5), as PathBMolink."""

    method = "lowrank_opes"
    backend = "molink"

    def __init__(self, pa: PathABias, spec, system: mm.System, *, force_group: int | None = None,
                 hydration_neighbor_list: bool = False, steinhardt_neighbor_list: bool = False,
                 pair_share: bool = False, **ignored):
        from ..sidecar.methods.lowrank_opes import lowrank_constants
        self.spec, self.name, self.cv_names = spec, spec.name, list(spec.cvs)
        byname = {c.name: c for c in pa.cvs}
        p = spec.parameters
        c = lowrank_constants(p)
        d, R, K, nb = len(self.cv_names), int(p["rank"]), int(p["clusters"]), int(p["basis_n"])
        self.d, self.R, self.K = d, R, K
        self.per = [byname[cv].period > 0 for cv in self.cv_names]
        dn = sum(1 for x in self.per if not x)
        sub = p.get("subspace")                 # subspace mode (module 0.8.24 lr_dz): dz projections are the factors
        dz = dn if sub is None else int(sub)
        nf = d if sub is None else dz
        cfg = {k: [] for k in ("cv_kind", "cv_atoms", "cv_pbc")}
        _table_module_cvs(cfg, self.cv_names, pa, byname, hydration_neighbor_list, steinhardt_neighbor_list, pair_share)
        set_pair_share(cfg, pair_share)
        lists = cfg.pop("_hyd_lists", [])
        cfg.update({"lr_cv": list(range(d)), "lr_per": [1 if x else 0 for x in self.per],
                    "lr_scale": [float(p["scale"][i]) for i in range(d)], "lr_rank": [R], "lr_clusters": [K],
                    "lr_basis": [nb, float(p["basis_lo"]), float(p["basis_hi"]), float(p["basis_width"])],
                    "lr_kp": [c["kbt"] * c["pref"]], "lr_eps": [c["eps"]]})
        if sub is not None:
            cfg["lr_dz"] = [dz]
        self.module_config = cfg
        self.values = {"mu": np.zeros((K, dn)), "Q": np.repeat(np.eye(dn)[None, :, :dz], K, axis=0),
                       "pi": np.full(R, 1.0 / R), "w": np.full((R, nf, nb), 1.0 / nb), "zed": 1.0, "fitted": False}
        packed = self._pack(self.values)
        f = molinkforce().MOLINKForce("abi.module")
        f.setModuleLibrary(module_library("ost_geom_bias"))
        f.setModuleConfig(json.dumps(cfg))
        self.table_index = f.addTable("lowrank", [len(packed)])
        f.setTableValues(self.table_index, packed)
        _attach_lists(f, lists)
        _merged_globals(f, pa)
        if force_group is not None:
            f.setForceGroup(force_group)
        self.cvforce = self.force = f
        self.force_index = system.addForce(f)

    @staticmethod
    def _pack(v) -> np.ndarray:
        return _table_array(np.concatenate([[1.0 if v["fitted"] else 0.0, float(v["zed"])],
                                            np.ravel(v["pi"]), np.ravel(v["mu"]), np.ravel(v["Q"]),
                                            np.ravel(v["w"])]))

    def set_values(self, context: mm.Context, values) -> None:
        """Commit a new model (only between step() calls): one table upload."""
        self.force.setTableValues(self.table_index, self._pack(values))
        self.force.updateParametersInContext(context)
        self.values = values

    def cv_values(self, context: mm.Context) -> np.ndarray:
        raise NotImplementedError("PathBLowRankNative has no CustomCVForce readout; use the PathABias readout (§5.5)")

    def check_inside(self, s, step: int) -> None:
        pass   # no grid: the model is defined everywhere
