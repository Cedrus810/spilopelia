"""Pair CVs without cutoff vs `plumed driver` (contract §1.1: 1 / (1 + (r/r0)^nn) = PLUMED RATIONAL with MM = 2 NN):
coordination -> COORDINATION GROUPA / GROUPB, unit-weight contacts -> COORDINATION PAIR, weighted contacts ->
CONTACTMAP ... SUM. PathABias (TorchForce, Reference platform = float64) and the numpy reference on the ala2 frames
(water oxygens near the peptide, so the switches are not saturated). Tolerance as test_plumed.py: 1e4 eps64 max|Q|.
Pair CVs WITH a cutoff (quintic r^2 taper) have no PLUMED form and are refused (checked)."""
import os

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest

from conftest import EPS64, OUT

pytestmark = [pytest.mark.plumed]


def _case(ala2):
    from om_sampling.cv.selection import resolve
    from om_sampling.spec import config_from_dict
    heavy = [a.index for a in ala2.topology.atoms() if a.residue.index < 3 and a.element.symbol != "H"]
    wat = [a.index for a in ala2.topology.atoms() if a.residue.name == "HOH" and a.name == "O"][:60]
    pairs = [[heavy[k], wat[3 * k % 60]] for k in range(len(heavy))]
    cvs = [{"name": "co", "kind": "coordination", "atoms": [heavy, wat], "r0": 0.4, "nn": 6},
           {"name": "cu", "kind": "contacts", "atoms": pairs, "r0": 0.5, "nn": 8},
           {"name": "cw", "kind": "contacts", "atoms": pairs[:6], "r0": 0.45, "nn": 6,
            "weights": [1.0, 0.5, 2.0, 1.5, 0.3, 1.0]}]
    biases = [{"name": "h", "kind": "harmonic", "cvs": ["co", "cu", "cw"], "kappa": [5.0, 8.0, 10.0],
               "at": [2.0, 1.0, 0.5]}]
    cfg = config_from_dict({"cvs": cvs, "biases": biases})
    return resolve(cfg.cvs, ala2.topology, len(ala2.masses)), cfg.biases


def test_pairs_vs_plumed(ala2):
    from om_sampling.cv.reference import evaluate
    from om_sampling.diagnostics.plumed_driver import plumed_input, run_driver
    from om_sampling.runtime.openmm_torchforce import PathABias
    cvs, biases = _case(ala2)
    text = plumed_input(cvs, biases)
    assert "COORDINATION PAIR" in text and "CONTACTMAP" in text and "MM=12" in text
    pl = run_driver(os.path.join(OUT, "plumed_pairs"), ala2.frames, ala2.box, ala2.masses, cvs, biases)
    system = ala2.make_system()
    for f in list(system.getForces()):
        f.setForceGroup(0)
    bias = PathABias(cvs, biases, system, ala2.topology, force_group=1, cuda_graphs=False, readout_device="cpu")
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    S, E, F, S_np = [], [], [], []
    for x in pl["frames"]:
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in ala2.box])
        ctx.setPositions(x * u.nanometer)
        st = ctx.getState(getEnergy=True, getForces=True, groups={1})
        E.append(st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
        F.append(np.asarray(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)))
        S.append(bias.cv_values(ctx))
        S_np.append(list(evaluate(cvs, x, ala2.box, ala2.masses).values()))
    S, E, F, S_np = map(np.array, (S, E, F, S_np))
    ok = True
    for i, c in enumerate(cvs):
        tol = 1e4 * EPS64 * max(1.0, np.abs(pl["cv"][:, i]).max())
        d, dn = np.abs(S[:, i] - pl["cv"][:, i]).max(), np.abs(S_np[:, i] - pl["cv"][:, i]).max()
        print(f"  {c.name:4s} range {S[:, i].min():.3f}..{S[:, i].max():.3f}  readout-plumed {d:.1e}  "
              f"numpy-plumed {dn:.1e}  tol {tol:.1e}")
        ok &= d <= tol and dn <= tol and np.ptp(S[:, i]) > 1e-3
    tolE, tolF = 1e4 * EPS64 * np.abs(pl["bias"]).max(), 1e4 * EPS64 * np.abs(pl["forces"]).max()
    dE, dF = np.abs(E - pl["bias"]).max(), np.abs(F - pl["forces"]).max()
    print(f"  bias |E| <= {np.abs(pl['bias']).max():.1f}: dE {dE:.1e} tol {tolE:.1e}; "
          f"|F| <= {np.abs(pl['forces']).max():.1f}: dF {dF:.1e} tol {tolF:.1e}")
    assert ok and dE <= tolE and dF <= tolF


def test_cutoff_refused(ala2):
    from om_sampling.cv.selection import resolve
    from om_sampling.diagnostics.plumed_driver import plumed_input
    from om_sampling.spec import config_from_dict
    cfg = config_from_dict({"cvs": [{"name": "co", "kind": "coordination", "atoms": [[0, 1], [5, 6]], "r0": 0.4,
                                     "nn": 6, "cutoff_start": 0.6, "cutoff": 0.8}]})
    with pytest.raises(NotImplementedError, match="cutoff"):
        plumed_input(resolve(cfg.cvs, ala2.topology, len(ala2.masses)), [])


def test_drmsd_vs_plumed(ala2):
    """drmsd (docs/design_drmsd.md) vs `plumed driver` with the DRMSD shortcut's expansion (plumed_input): heavy atoms
    of residues 0-2 x 40 water oxygens, d0 from a perturbed first frame; plain and squared; CV values (readout and
    numpy) and the harmonic bias's energy / forces (PathABias, Reference = float64) vs PLUMED. Tolerances as
    test_pairs_vs_plumed: 1e4 eps64 x max(1, max|value|)."""
    from om_sampling.cv.pairs import drmsd_cv
    from om_sampling.cv.reference import evaluate
    from om_sampling.diagnostics.plumed_driver import plumed_input, run_driver
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec import BiasSpec
    heavy = [a.index for a in ala2.topology.atoms() if a.residue.index < 3 and a.element.symbol != "H"]
    wat = [a.index for a in ala2.topology.atoms() if a.residue.name == "HOH" and a.name == "O"][:40]
    ref = np.asarray(ala2.frames[0]) + np.random.default_rng(3).normal(0, 0.05, np.asarray(ala2.frames[0]).shape)
    cvs = [drmsd_cv("dr", heavy, wat, ref[heavy], ref[wat]),
           drmsd_cv("dq", heavy[:4], wat[:10], ref[heavy[:4]], ref[wat[:10]], squared=True)]
    biases = [BiasSpec("h", "harmonic", ("dr", "dq"), {"kappa": [300.0, 1000.0], "at": [0.05, 0.002]})]
    text = plumed_input(cvs, biases)
    assert "dr_d: DISTANCE" in text and f"FUNC=sqrt(x/{len(heavy) * 40})" in text and "FUNC=x/40" in text
    pl = run_driver(os.path.join(OUT, "plumed_drmsd"), ala2.frames, ala2.box, ala2.masses, cvs, biases)
    system = ala2.make_system()
    for f in list(system.getForces()):
        f.setForceGroup(0)
    bias = PathABias(cvs, biases, system, ala2.topology, force_group=1, cuda_graphs=False, readout_device="cpu")
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    S, E, F, S_np = [], [], [], []
    for x in pl["frames"]:
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in ala2.box])
        ctx.setPositions(x * u.nanometer)
        st = ctx.getState(getEnergy=True, getForces=True, groups={1})
        E.append(st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
        F.append(np.asarray(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)))
        S.append(bias.cv_values(ctx))
        S_np.append(list(evaluate(cvs, x, ala2.box, ala2.masses).values()))
    S, E, F, S_np = map(np.array, (S, E, F, S_np))
    ok = True
    for i, c in enumerate(cvs):
        tol = 1e4 * EPS64 * max(1.0, np.abs(pl["cv"][:, i]).max())
        d, dn = np.abs(S[:, i] - pl["cv"][:, i]).max(), np.abs(S_np[:, i] - pl["cv"][:, i]).max()
        print(f"  {c.name:4s} range {S[:, i].min():.4f}..{S[:, i].max():.4f}  readout-plumed {d:.1e}  "
              f"numpy-plumed {dn:.1e}  tol {tol:.1e}")
        ok &= d <= tol and dn <= tol and np.ptp(S[:, i]) > 1e-4
    tolE, tolF = 1e4 * EPS64 * max(1.0, np.abs(pl["bias"]).max()), 1e4 * EPS64 * max(1.0, np.abs(pl["forces"]).max())
    dE, dF = np.abs(E - pl["bias"]).max(), np.abs(F - pl["forces"]).max()
    print(f"  bias |E| <= {np.abs(pl['bias']).max():.2f}: dE {dE:.1e} tol {tolE:.1e}; "
          f"|F| <= {np.abs(pl['forces']).max():.1f}: dF {dF:.1e} tol {tolF:.1e}")
    assert ok and dE <= tolE and dF <= tolF
