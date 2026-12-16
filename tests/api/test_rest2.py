"""runtime.rest2 (2026-12-16, TODOLIST 1215 H42): REST2 solute tempering in one process.

Energy check (ala2 explicit, PME, Reference, solute = residues 0-2): the REST2 System at lambda = 0.6 (parameter
offsets + CustomTorsionForce) has the same potential energy as a copy whose parameters are scaled by hand (solute q *
sqrt(lambda), eps * lambda; exceptions by lambda / sqrt(lambda); torsions by lambda / sqrt(lambda)); at lambda = 1 the
energy of the unmodified System. Compared with the LJ dispersion correction off in both copies: with it on, OpenMM's
offset System keeps a different long-range correction than the hand-scaled copy (measured 0.88 kJ/mol at lambda 0.6
here, experiments/2026-12-16_rest2_test/diag.py); at a fixed box that is a constant per window and cancels in the
swap acceptance (NVT), so the run keeps the loader's setting. Tolerance 1e-9 relative: both are the same double-precision Reference evaluation up to
the rounding of q + (sqrt(lambda) - 1) q vs sqrt(lambda) q (measured difference printed). Run: three windows, short,
exchanges attempted, a run of N steps equals one stopped at N/2 and resumed, row for row.
"""
import copy
import math

import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.cpu]


def _ala2(tmp_path):
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    raw = {"system": {"loader": "ala2"},
           "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}],
           "run": {"steps": 10, "segment_steps": 10, "platform": "Reference", "temperature_K": 300.0,
                   "friction_per_ps": 1.0, "timestep_ps": 0.002}}
    return Job.from_config(config_from_dict(raw), outdir=str(tmp_path / "_j"))


def _energy(system, positions, box, params=None):
    import openmm as mm
    import openmm.unit as u
    c = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    c.setPeriodicBoxVectors(*box)
    c.setPositions(positions)
    for k, v in (params or {}).items():
        c.setParameter(k, v)
    return c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)


def test_energy_matches_manual_scaling(tmp_path):
    import openmm as mm
    from om_sampling.runtime.rest2 import apply_rest2, lambda_globals
    job = _ala2(tmp_path)
    solute = [a.index for r in job.topology.residues() if r.index in (0, 1, 2) for a in r.atoms()]
    S = set(solute)
    for f in job.system.getForces():
        if isinstance(f, mm.NonbondedForce):
            f.setUseDispersionCorrection(False)
    base = mm.XmlSerializer.serialize(job.system)
    e0 = _energy(mm.XmlSerializer.deserialize(base), job.positions, job.box)
    rs = mm.XmlSerializer.deserialize(base)
    counts = apply_rest2(rs, solute)
    e1 = _energy(rs, job.positions, job.box, lambda_globals(1.0))
    lam = 0.6
    e_rest = _energy(rs, job.positions, job.box, lambda_globals(lam))
    man = mm.XmlSerializer.deserialize(base)
    sq = math.sqrt(lam)
    for f in man.getForces():
        if isinstance(f, mm.NonbondedForce):
            for a in S:
                q, sig, eps = f.getParticleParameters(a)
                f.setParticleParameters(a, q * sq, sig, eps * lam)
            for e in range(f.getNumExceptions()):
                i, j, qq, sig, eps = f.getExceptionParameters(e)
                n = (i in S) + (j in S)
                s = 1.0 if n == 0 else (lam if n == 2 else sq)
                f.setExceptionParameters(e, i, j, qq * s, sig, eps * s)
        if isinstance(f, mm.PeriodicTorsionForce):
            for t in range(f.getNumTorsions()):
                a, b, c, d, per, ph, k = f.getTorsionParameters(t)
                n = sum(x in S for x in (a, b, c, d))
                s = 1.0 if n == 0 else (lam if n == 4 else sq)
                f.setTorsionParameters(t, a, b, c, d, per, ph, k * s)
    e_man = _energy(man, job.positions, job.box)
    print(f"  rest2: {counts}; lambda 1: {e1:.6f} vs {e0:.6f}; lambda {lam}: {e_rest:.6f} vs manual {e_man:.6f} "
          f"(rel {abs(e_rest - e_man) / abs(e_man):.1e})")
    assert abs(e1 - e0) <= 1e-9 * abs(e0)
    assert abs(e_rest - e_man) <= 1e-9 * abs(e_man)
    assert abs(e_rest - e0) > 1.0                       # the scaling does change the energy


def test_rest2_run_and_resume(tmp_path):
    from om_sampling.runtime.rest2 import REST2
    raw = {"system": {"loader": "ala2"},
           "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}],
           "rest2": {"lambdas": [1.0, 0.85, 0.7], "solute_residues": [0, 1, 2], "exchange_every": 20, "seed": 2},
           "run": {"steps": 200, "segment_steps": 10, "checkpoint_every": 2, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 1.0, "timestep_ps": 0.002, "seed": 20261216}}
    p = tmp_path / "r.yaml"
    p.write_text(yaml.safe_dump(raw))
    a = tmp_path / "a"
    r = REST2(str(p), str(a)).run()
    assert r["rounds"] == 10 and r["solute_atoms"] == 22 and sum(r["attempts"]) == 10
    b = tmp_path / "b"
    REST2(str(p), str(b)).run(100)
    REST2(str(p), str(b)).run(200)
    for w in range(3):
        ra = [l for l in open(a / f"win{w}" / "colvar.dat") if not l.startswith("#")]
        rb = [l for l in open(b / f"win{w}" / "colvar.dat") if not l.startswith("#")]
        assert ra == rb
    print("  rest2 acceptance", r["acceptance"])
