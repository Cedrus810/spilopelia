"""S-V5 setup (docs/design_string.md §3 S-V5, docs/STATUS.md T3): restrained string on ala2 (explicit water, PME) with
CVs phi, psi (periodic torsions), one image per walker of a shared Sidecar, path A restraint on CUDA (mixed precision,
CUDA Graphs on or off). GPU engineering check only: no path convergence or performance claim.
Every image starts from the minimized crd structure; its restraint pulls it to its centre during the first iteration's
discarded steps (smoke only; a real run would pre-equilibrate each image)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
ALA2 = "/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/openmmtools/data/alanine-dipeptide-explicit"

N_SEG = 25
C7EQ = [-1.45, 1.29]      # rad, approximate basin centres (smoke)
C7AX = [1.22, -1.22]


def config_dict(n_images, kappa, h, discard, stride, points=None, fixed_metric=None):
    so = {"bias": "st", "points": points or [C7EQ, C7AX], "h": h, "discard_steps": discard}
    if fixed_metric is not None:
        so["fixed_metric"] = fixed_metric
    return {"cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"},
                    {"name": "psi", "kind": "torsion", "atoms": "psi:1"}],
            "biases": [{"name": "st", "kind": "harmonic", "cvs": ["phi", "psi"], "kappa": [kappa, kappa],
                        "at": list((points or [C7EQ])[0])}],
            "sidecar": {"method": "string", "walkers": n_images, "update_stride": stride, "string": so}}


def topology_and_system():
    import openmm.app as app
    import openmm.unit as u
    prmtop = app.AmberPrmtopFile(os.path.join(ALA2, "alanine-dipeptide.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(ALA2, "alanine-dipeptide.crd"))
    system = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    return prmtop, crd, system


def image_start(cd, k):
    from om_sampling.sidecar.methods.string_method import linear_string
    so = cd["sidecar"]["string"]
    return linear_string(np.array(so["points"]), cd["sidecar"]["walkers"], [1.0, 1.0], [2 * np.pi, 2 * np.pi])[k]


def setup(cfg, k, positions=True, cuda_graphs=True, seed=20261023, deterministic=False):
    import openmm as mm
    import openmm.unit as u
    from om_sampling.runtime.openmm_torchforce import PathABias
    prmtop, crd, system = topology_and_system()
    pa = PathABias.from_config(cfg, system, prmtop.topology, cuda_graphs=cuda_graphs)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(seed + k)
    props = {"Precision": "mixed"}
    if deterministic:                   # bitwise resume checks (OpenMM CUDA otherwise sums forces in arbitrary order)
        props["DeterministicForces"] = "true"
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), props)
    ctx.setPeriodicBoxVectors(*crd.boxVectors)
    if positions:
        ctx.setPositions(crd.positions)
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 104729 + k)
    return pa, ctx
