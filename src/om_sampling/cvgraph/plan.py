"""CVGraph plan report (docs/design_cvgraph.md CG-0, user decisions CG1-CG5 2026-11-20): for a resolved configuration,
what each force backend computes per step as requested vs after deduplication, with no Context and no GPU.

Counts (all host-side, from the same CVSpecs the runtimes build from):
  * forces: MOLINK (PathAMolink if a static bias exists + one adaptive-bias module) and TorchForce (path A one module,
    path B one TorchForce per table CV with its combine closure), and the CVs each of them evaluates;
  * CV evaluations per step on each leg (a CV in two modules counts twice) vs the unique CVs needed (S1);
  * points (atoms / group centres): requested references vs unique keys (CVSet point_id, molink _group_index);
  * pair terms of coordination / contacts: requested (what ost_geom_bias <= 0.8.8 evaluates) vs unique (i, j, pbc)
    (what CVSet evaluates; S2);
  * MSD entries (rmsd / pathmsd frames): requested vs unique (atoms, pbc, type, frame, weights) (S4);
  * hydration solvent x solute pairs per CV and how many hydration CVs share a solvent set and r_off (S3, second version);
  * combine: depth and closure size per combine (S6).
The keys are the semantic parameters themselves (tuples), never hashes (project rule)."""
from __future__ import annotations

from ..cv.pairs import pair_indices
from ..cv.selection import combine_closure, combine_depth
from ..spec.bias import EABF_KINDS, STATIC_KINDS, TABLE_KINDS
from ..spec.cv import DERIVED_KINDS

EXTENDED_KINDS = EABF_KINDS


def _closure(names, byname) -> list:
    """names plus everything their combines depend on, first-use order."""
    out = []
    for n in names:
        deps = combine_closure(n, byname) if byname[n].kind in DERIVED_KINDS else []
        for d in deps + [n]:
            if d not in out:
                out.append(d)
    return out


def _point_key(entry, center, pbc):
    group = entry if isinstance(entry, tuple) else (entry,)
    return (group, center if len(group) > 1 else "atom", bool(pbc and len(group) > 1))


def plan(cvs, biases, use_pbc: bool) -> dict:
    """cvs: resolved CVSpecs; biases: BiasSpecs; use_pbc: the System is periodic. Returns a JSON-able dict."""
    byname = {c.name: c for c in cvs}
    static = [b for b in biases if b.kind in STATIC_KINDS]
    adaptive = [b for b in biases if b.kind in TABLE_KINDS or b.kind in EXTENDED_KINDS]
    static_cvs = _closure([cv for b in static for cv in b.cvs], byname)
    adaptive_cvs = _closure([cv for b in adaptive for cv in b.cvs], byname)
    needed = _closure([c for c in static_cvs + adaptive_cvs], byname)

    # ---- forces and CV evaluations per step
    molink = []
    if static:
        molink.append({"module": "PathAMolink (static biases)", "cvs": static_cvs})
    if adaptive:
        molink.append({"module": f"{adaptive[0].kind} bias module", "cvs": adaptive_cvs})
    torch = []
    if static:
        torch.append({"force": "path A TorchForce (CVSet)", "cvs": static_cvs})
    for b in adaptive:
        if b.kind in TABLE_KINDS:
            for cv in b.cvs:
                torch.append({"force": f"path B TorchForce for {cv}", "cvs": _closure([cv], byname)})
        else:
            torch.append({"force": f"{b.kind} CustomCVForce", "cvs": _closure(list(b.cvs), byname)})
    ml_evals = sum(len(m["cvs"]) for m in molink)
    tf_evals = sum(len(t["cvs"]) for t in torch)

    # ---- points, pairs, MSD entries, hydration over the CVs actually evaluated (each module counted)
    def tally(names):
        pts_req, pts, pair_req, pairs, msd_req, msd, hyd = 0, set(), 0, set(), 0, set(), []
        path_blocks = set()
        for n in names:
            c = byname[n]
            pbc = bool(use_pbc and c.pbc)
            if c.kind in ("distance", "angle", "torsion", "position"):
                for e in c.atoms:
                    pts_req += 1
                    pts.add(_point_key(e, c.parameters.get("center", "mass"), pbc))
            elif c.kind in ("coordination", "contacts", "drmsd"):
                pl = pair_indices(c)
                pair_req += len(pl)
                pairs.update((min(i, j), max(i, j), pbc) for i, j in pl)
            elif c.kind in ("rmsd", "pathmsd"):
                p = c.parameters
                frames = (p["reference"],) if c.kind == "rmsd" else p["frames"]
                al = (p["align"],) if c.kind == "rmsd" else p["align"]
                di = (p["displace"],) if c.kind == "rmsd" else p["displace"]
                typ = "optimal" if c.kind == "pathmsd" else p["type"]
                if c.kind == "pathmsd":      # ost_geom_bias already shares a path block between its s and z CVs
                    blk = (tuple(c.atoms), pbc, p["frames"], p["align"], p["displace"])
                    if blk in path_blocks:
                        frames = ()
                    path_blocks.add(blk)
                for f, a, d in zip(frames, al, di):
                    msd_req += 1
                for f, a, d in zip(*(((p["reference"],), (p["align"],), (p["displace"],)) if c.kind == "rmsd"
                                     else (p["frames"], p["align"], p["displace"]))):
                    msd.add((tuple(c.atoms), pbc, typ, f, a, d))
            elif c.kind == "hydration":
                hyd.append({"cv": n, "solvent": len(c.atoms[0]), "solute": len(c.atoms[1]),
                            "pairs": len(c.atoms[0]) * len(c.atoms[1]), "key": (tuple(c.atoms[0]), c.parameters["r_off"])})
        return {"points_requested": pts_req, "points_unique": len(pts), "pair_terms_requested": pair_req,
                "pairs_unique": len(pairs), "msd_requested": msd_req, "msd_unique": len(msd), "hydration": hyd}

    per_module = [tally(m["cvs"]) for m in molink]
    whole = tally(needed)
    hyd_sets = {}
    for h in whole["hydration"]:
        hyd_sets.setdefault(h["key"], []).append(h["cv"])
    for h in whole["hydration"]:
        del h["key"]
    for t in per_module:
        for h in t["hydration"]:
            h.pop("key", None)

    # ---- MOLINK with the CVGraph sharing on (run.cv_sharing default): S1 one module when static + table (not eabf);
    # S2 one switch evaluation per (i, j, pbc, switch parameters) in a module; S4-lite identical rmsd CVs share one
    # MSD entry (path s / z already share their frames). Same keys as molink_force / ost_geom_bias 0.8.8.
    def shared_counts(names):
        pairs, msd, path_blocks = set(), 0, set()
        rmsd_seen = set()
        for n in names:
            c = byname[n]
            pbc = bool(use_pbc and c.pbc)
            p = c.parameters
            if c.kind in ("coordination", "contacts"):
                sw = (p["r0"], p["nn"], p.get("cutoff_start", 0.0) if "cutoff" in p else 0.0, p.get("cutoff", 0.0))
                pairs.update((min(i, j), max(i, j), pbc) + sw for i, j in pair_indices(c))
            elif c.kind == "drmsd":     # module 0.8.20: drmsd terms are never shared (pcv_fn 1, no pair_share)
                pairs.update((min(i, j), max(i, j), pbc, "drmsd", n, k) for k, (i, j) in enumerate(pair_indices(c)))
            elif c.kind == "rmsd":
                key = (tuple(c.atoms), pbc, p["type"], p["squared"], p["reference"], p["align"], p["displace"])
                if key not in rmsd_seen:
                    rmsd_seen.add(key)
                    msd += 1
            elif c.kind == "pathmsd":
                blk = (tuple(c.atoms), pbc, p["frames"], p["align"], p["displace"])
                if blk not in path_blocks:
                    path_blocks.add(blk)
                    msd += len(p["frames"])
        return len(pairs), msd

    merge = bool(static) and any(b.kind in TABLE_KINDS for b in adaptive)
    shared_modules = [needed] if merge else [m["cvs"] for m in molink]
    sc = [shared_counts(names) for names in shared_modules]
    molink_shared = {"modules": len(shared_modules), "merged_static_and_table": merge,
                     "cv_evaluations_per_step": sum(len(n) for n in shared_modules),
                     "pair_switch_evaluations_per_step": sum(x[0] for x in sc),
                     "msd_entries_per_step": sum(x[1] for x in sc)}

    depth = combine_depth(cvs)
    combines = [{"cv": n, "kind": byname[n].kind, "depth": depth[n], "closure": len(combine_closure(n, byname))}
                for n in needed if byname[n].kind in DERIVED_KINDS]
    return {
        "cvs_needed": needed,
        "molink": {"modules": molink, "cv_evaluations_per_step": ml_evals,
                   "cv_evaluated_twice": sorted(set(static_cvs) & set(adaptive_cvs)) if len(molink) == 2 else [],
                   "pair_terms_per_step": sum(t["pair_terms_requested"] for t in per_module),
                   "msd_entries_per_step": sum(t["msd_requested"] for t in per_module)},
        "molink_shared": molink_shared,
        "torchforce": {"forces": torch, "cv_evaluations_per_step": tf_evals},
        "unique": {"cvs": len(needed), "points": whole["points_unique"], "pairs": whole["pairs_unique"],
                   "msd_entries": whole["msd_unique"]},
        "requested_in_one_module": {"points": whole["points_requested"], "pair_terms": whole["pair_terms_requested"],
                                    "msd_entries": whole["msd_requested"]},
        "hydration": whole["hydration"],
        "hydration_shared_solvent_sets": [v for v in hyd_sets.values() if len(v) > 1],
        "combines": combines,
    }


def summary(p: dict) -> str:
    """A few human-readable lines of a plan()."""
    m, t, u, r = p["molink"], p["torchforce"], p["unique"], p["requested_in_one_module"]
    lines = [f"CVs needed {u['cvs']}",
             f"MOLINK: {len(m['modules'])} module(s), {m['cv_evaluations_per_step']} CV evaluations/step"
             + (f", evaluated twice: {m['cv_evaluated_twice']}" if m["cv_evaluated_twice"] else "")
             + f"; pair terms/step {m['pair_terms_per_step']} (unique pairs {u['pairs']}); "
               f"MSD entries/step {m['msd_entries_per_step']} (unique {u['msd_entries']})",
             f"MOLINK with sharing (run.cv_sharing default): {p['molink_shared']['modules']} module(s), "
             f"{p['molink_shared']['cv_evaluations_per_step']} CV evaluations/step, "
             f"{p['molink_shared']['pair_switch_evaluations_per_step']} pair switch evaluations/step, "
             f"{p['molink_shared']['msd_entries_per_step']} MSD entries/step",
             f"TorchForce: {len(t['forces'])} force(s), {t['cv_evaluations_per_step']} CV evaluations/step",
             f"points requested {r['points']} -> unique {u['points']}"]
    if p["hydration"]:
        lines.append(f"hydration: {[(h['cv'], h['pairs']) for h in p['hydration']]}; "
                     f"shared solvent sets {p['hydration_shared_solvent_sets']}")
    if p["combines"]:
        lines.append(f"combines (depth, closure): {[(c['cv'], c['depth'], c['closure']) for c in p['combines']]}")
    return "\n".join(lines)
