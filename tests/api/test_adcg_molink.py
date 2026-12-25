"""runtime.adcg with run.force_backend molink (2026-12-22), CUDA, the 2D double well: the CVs read as energies of native forces equal the
readout; those forces do not act on the dynamics; the slow force is minus the slope; an interrupted run gives the same rows."""
import os

import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]


def _cfg(tmp_path):
    raw = {"system": {"loader": "analytic", "model": "doublewell", "positions": [[-0.5, 0.2, 0.0]]},
           "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False},
                   {"name": "y", "kind": "position", "atoms": [0], "component": "y", "pbc": False},
                   {"name": "m", "kind": "combine", "args": ["x", "y"], "coefficients": [1.0, -0.5]}],
           "biases": [{"name": "h", "kind": "harmonic", "cvs": ["y"], "kappa": [20.0], "at": [0.1]}],
           "adcg": {"cvs": ["x", "m"], "length": 0.4, "strengths": [0.0, 0.6, 0.9], "alpha": 8.0, "exchange_every": 20, "seed": 3},
           "run": {"steps": 200, "segment_steps": 10, "checkpoint_every": 2, "platform": "CUDA", "precision": "mixed", "force_backend": "molink",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.004, "mts_slow_every": 2, "seed": 20261222}}
    p = tmp_path / "a.yaml"
    p.write_text(yaml.safe_dump(raw))
    return str(p)


def test_native_readout_and_kick(tmp_path):
    import openmm as mm
    import openmm.unit as u
    from om_sampling.runtime.adcg import ADCG
    a = ADCG(_cfg(tmp_path), str(tmp_path / "k"))
    a._contexts()
    assert len(a.value_groups) == 2 and a.ro["mts_slow_group"] not in a.value_groups
    c = a.ctx[1]
    for name, v in zip(a.slopes, (3.0, -7.0)):
        c.setParameter(name, v)
    c.getIntegrator().step(5)
    z = [c.getState(getEnergy=True, groups={g}).getPotentialEnergy()._value for g in a.value_groups]
    full = a.pa.cv_values(c)
    assert z == pytest.approx([full[i] for i in a.col], abs=1e-6)         # float32 coordinates in the module
    st = c.getState(getForces=True, groups={a.ro["mts_slow_group"]})
    f = st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)[0]
    assert f[:2] == pytest.approx([-(3.0 - 7.0), -(20.0 * (full[1] - 0.1) + 3.5)], abs=1e-4)
    # the same System without the value forces, same seeds: same positions, bit for bit
    s2 = mm.XmlSerializer.clone(a.job.system)
    for _ in a.value_groups:
        s2.removeForce(s2.getNumForces() - 1)
    i2 = a.job._mts_integrator.__func__
    a.job.system, keep = s2, a.job.system
    integ = i2(a.job, keep.getNumForces() - len(a.value_groups) - 1)
    a.job.system = keep
    integ.setRandomNumberSeed(a.ro["seed"] + 1)
    d = mm.Context(s2, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    d.setPositions(np.asarray(a.job.positions) * u.nanometer)
    d.setVelocitiesToTemperature(a.ro["temperature_K"] * u.kelvin, a.ro["seed"] + 1000001)
    for name, v in zip(a.slopes, (3.0, -7.0)):
        d.setParameter(name, v)
    integ.step(5)
    pos = [np.asarray(q.getState(getPositions=True).getPositions(asNumpy=True)._value) for q in (c, d)]
    assert np.array_equal(*pos)


def test_native_resume(tmp_path):
    from om_sampling.runtime.adcg import ADCG
    cfg = _cfg(tmp_path)
    r = ADCG(cfg, str(tmp_path / "a")).run()
    ADCG(cfg, str(tmp_path / "b")).run(80)
    r2 = ADCG(cfg, str(tmp_path / "b")).run()
    for f in ("slot0/colvar.dat", "slot1/colvar.dat", "slot2/colvar.dat", "replica_slots.dat"):
        assert (tmp_path / "a" / f).read_text() == (tmp_path / "b" / f).read_text()
    assert r == r2 and r["rounds"] == 10 and r["mean_log_det"] < 0
