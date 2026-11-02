"""Acceptance 1 of the hydration CV (request from session abfe-ibs-66, 2026-11-01): on stored HSP90 ligand-25 window-3
frames, the smooth N (HydrationBlock, the code that runs in the TorchForce; CPU float64) against the hard count N
(water oxygens within 0.35 nm, minimum image, of any of the 25 ligand heavy atoms).

Inputs (read only): <runs>/HSP90_ligand-25/rep{1,2,3}/vanishing{,_2,_3}/dual_window_3_vdw_coords.npz (ligand from xyz,
water atoms of a 0.8 nm shell, ragged) and the requester's hard counts
ABFE_IBS/experiments/2026-11-01_review_analyses/water_frames/HSP90_ligand-25__rep{r}.npz (s{seg}_w3_N, s{seg}_w3_idx).
Atom identities (water O, ligand heavy atoms) are taken from the rep's topology.cif, not assumed.
The hard count is also recomputed here from the same frames (checks the frame mapping).

    PYTHONPATH=src python experiments/2026-11-01_hydration_cv/accept1_frames.py
"""
import json
import os
import time

import numpy as np
import torch

from om_sampling.backends.torch.hydration import HydrationBlock

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = "/home/ruigengji/fragment-opt-abfe-benchmark/openmmIBS/cvdw2ns/runs/HSP90_ligand-25"
HARD = "/home/ruigengji/ABFE_IBS/ABFE_IBS/experiments/2026-11-01_review_analyses/water_frames"
SEGS = {1: "vanishing", 2: "vanishing_2", 3: "vanishing_3"}
WINDOWS = [(0.325, 0.375), (0.33, 0.37), (0.3, 0.4)]   # (r_on, r_off); the first is the proposed default


def identities(rep):
    import openmm.app as app
    top = app.PDBxFile(os.path.join(RUNS, rep, "topology.cif")).topology
    lig = json.load(open(os.path.join(RUNS, rep, "ligand_indices.json")))["ligand_indices"]
    atoms = list(top.atoms())
    heavy = [i for i in lig if atoms[i].element is not None and atoms[i].element.symbol != "H"]
    water = {a.index for a in atoms if a.residue.name in ("HOH", "WAT", "TIP3", "SOL") and
             a.element is not None and a.element.symbol == "O"}
    return heavy, water, len(atoms), sorted({atoms[i].residue.name for i in lig})


def main():
    out, rows = {}, []
    for rep in ("rep1", "rep2", "rep3"):
        heavy, water_o, n_atoms, lig_res = identities(rep)
        print(f"{rep}: {n_atoms} atoms, ligand residue(s) {lig_res}, {len(heavy)} ligand heavy atoms "
              f"[{min(heavy)}..{max(heavy)}], {len(water_o)} water O [{min(water_o)}..{max(water_o)}]", flush=True)
        hard = np.load(os.path.join(HARD, f"HSP90_ligand-25__{rep}.npz"))
        for seg, sub in SEGS.items():
            path = os.path.join(RUNS, rep, sub, "dual_window_3_vdw_coords.npz")
            if not os.path.exists(path) or f"s{seg}_w3_N" not in hard.files:
                print(f"  {rep} s{seg}: missing ({path} or s{seg}_w3_N)", flush=True)
                continue
            c = np.load(path)
            assert np.array_equal(c["idx"], hard[f"s{seg}_w3_idx"]), "frame index mismatch"
            pos_of = {int(a): k for k, a in enumerate(c["atom_indices"])}
            lig_rows = [pos_of[a] for a in heavy]
            n_hard_given = hard[f"s{seg}_w3_N"].astype(float)
            n_hard, n_soft = [], {w: [] for w in WINDOWS}
            for f in range(len(c["idx"])):
                lo, hi = c["water_offsets"][f], c["water_offsets"][f + 1]
                widx, wxyz = c["water_idx"][lo:hi], c["water_xyz"][lo:hi].astype(np.float64)
                o = np.array([k for k, a in enumerate(widx) if int(a) in water_o], dtype=np.int64)
                x = np.concatenate([c["xyz"][f, lig_rows].astype(np.float64), wxyz[o]])
                box = c["box"][f].astype(np.float64)
                L = len(lig_rows)
                d = x[L:, None, :] - x[None, :L, :]
                for k in (2, 1, 0):
                    d = d - np.floor(d[..., k:k + 1] / box[k, k] + 0.5) * box[k]
                n_hard.append(float((np.sqrt((d * d).sum(-1)).min(1) < 0.35).sum()))
                xt, bt = torch.tensor(x), torch.tensor(box)
                for w in WINDOWS:
                    blk = HydrationBlock(list(range(L, len(x))), list(range(L)), w[0], w[1], True)
                    n_soft[w].append(float(blk(xt, bt)))
            n_hard = np.array(n_hard)
            mism = int((n_hard != n_hard_given).sum())
            row = {"rep": rep, "seg": seg, "frames": len(n_hard), "hard_mismatch_vs_given": mism,
                   "hard_mean": float(n_hard_given.mean())}
            for w in WINDOWS:
                s = np.array(n_soft[w])
                row[f"{w}"] = {"corr": float(np.corrcoef(s, n_hard_given)[0, 1]),
                               "mean_dev": float((s - n_hard_given).mean()),
                               "mean_abs_dev": float(np.abs(s - n_hard_given).mean()),
                               "max_abs_dev": float(np.abs(s - n_hard_given).max()), "soft_mean": float(s.mean())}
                out.setdefault(f"{w}", {"soft": [], "hard": []})
                out[f"{w}"]["soft"] += list(s)
                out[f"{w}"]["hard"] += list(n_hard_given)
            rows.append(row)
            print(f"  {rep} s{seg}: {json.dumps(row)}", flush=True)
    pooled = {}
    for w, d in out.items():
        s, h = np.array(d["soft"]), np.array(d["hard"])
        pooled[w] = {"frames": len(s), "corr": float(np.corrcoef(s, h)[0, 1]), "mean_dev": float((s - h).mean()),
                     "mean_abs_dev": float(np.abs(s - h).mean()), "max_abs_dev": float(np.abs(s - h).max()),
                     "sd_soft": float(s.std(ddof=1)), "sd_hard": float(h.std(ddof=1))}
        print(f"POOLED window {w}: {json.dumps(pooled[w])}", flush=True)
    json.dump({"rows": rows, "pooled": pooled, "date": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(os.path.join(HERE, "accept1_frames.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
