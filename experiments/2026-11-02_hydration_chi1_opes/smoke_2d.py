"""Smoke: 2D OPES_METAD on (pocket hydration N, Asn41 N-CG distance) through api.Job with the requester's loader
(request from session abfe-ibs-8c, 2026-11-02). chi1 is periodic and N is not; one OpenMM table has one periodic flag
and mixing is refused (docs/design_nonperiodic_tables.md N3), so chi1 enters as d(N 647, CG 654), the 1-4 distance of
the chi1 dihedral: d^2 = a - b cos(chi1) for rigid bonds (stored frames: corr(d^2, cos chi1) = -0.974; -75 deg state
d = 0.315 +- 0.011 nm, -170 deg state 0.379 +- 0.006 nm, no overlap; chi1_frames.log).

Runs 4000 steps (8 segments = 8 OPES updates, checkpoints at 2000 / 4000), then a new Job on the same outdir extends
to 6000 (resume path incl. the identity check). Timing per phase from wall clock; the per-segment ms/step comes from
the md log timestamps when present.

    PYTHONPATH=src:<requester dir> python experiments/2026-11-02_hydration_chi1_opes/smoke_2d.py
"""
import json
import os
from pathlib import Path
import shutil
import time

HERE = Path(__file__).resolve().parent
RUNS = Path("/home/ruigengji/fragment-opt-abfe-benchmark/openmmIBS/cvdw2ns/runs/HSP90_ligand-25")


def config():
    import openmm.app as app
    top = app.PDBxFile(str(RUNS / "rep1" / "topology.cif")).topology
    atoms = list(top.atoms())
    lig = [a.index for a in atoms if a.residue.name == "LIG" and a.element is not None and a.element.symbol != "H"]
    wat = [a.index for a in atoms if a.residue.name in ("HOH", "WAT") and a.element is not None and a.element.symbol == "O"]
    chi = [(i, atoms[i].name, atoms[i].residue.name, atoms[i].residue.id) for i in (647, 649, 651, 654)]
    assert [c[1] for c in chi] == ["N", "CA", "CB", "CG"] and {c[2] for c in chi} == {"ASN"}, chi
    assert len(lig) == 25 and len(wat) == 16549, (len(lig), len(wat))
    return {
        "system_loader": "w3_system:make_system",
        "system_params": {"ham": "rep1", "start": "rep3_w2", "state": 0},
        "cvs": [{"name": "nw", "kind": "hydration", "atoms": [wat, lig], "r_on": 0.325, "r_off": 0.375},
                {"name": "dncg", "kind": "distance", "atoms": [647, 654]}],
        "biases": [{"name": "op", "kind": "opes_metad", "cvs": ["nw", "dncg"], "sigma": [1.0, 0.008],
                    "barrier": 20.0, "pace": 500, "temperature": 300.0,
                    "grid_min": [-2.0, 0.22], "grid_max": [40.0, 0.44], "grid_bin": [210, 110]}],
        "sidecar": {"method": "opes", "update_stride": 1},
        "run": {"platform": "CUDA", "precision": "mixed", "segment_steps": 500, "checkpoint_every": 4,
                "temperature_K": 300.0, "friction_per_ps": 2.0, "timestep_ps": 0.002, "seed": 20261102},
    }


def main():
    from om_sampling.runtime import api
    out = HERE / "run_smoke"
    if out.exists():
        shutil.rmtree(out)          # this script's own scratch output only
    cfg = config()
    res = {}
    t0 = time.time()
    job = api.Job.from_config(cfg, outdir=str(out))
    t1 = time.time()
    job.run(4000)
    t2 = time.time()
    job2 = api.Job.from_config(config(), outdir=str(out))
    t3 = time.time()
    job2.run(6000)
    t4 = time.time()
    res["setup_s"], res["run_0_4000_s"], res["resume_setup_s"], res["run_4000_6000_s"] = t1 - t0, t2 - t1, t3 - t2, t4 - t3
    print(json.dumps(res), flush=True)
    json.dump(res, open(HERE / "smoke_2d_times.json", "w"), indent=1)


if __name__ == "__main__":
    main()
