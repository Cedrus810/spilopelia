"""MOLINK leg M3, second CV (2026-11-07, user "继续往下做"): ALPHARMSD / ANTIBETARMSD with type drmsd (contract §1.3)
in ost_geom_bias 0.3.0 (cv_kind 8) vs the TorchForce leg (backends/torch/secondary.py).

DHFR (openmmtools JAC, periodic, one protein molecule): alpharmsd over residues 0..59, antibetarmsd (intra) over 0..39
with and without a strands cutoff, plus a coordination CV sharing atoms (sum CVs of both kinds in one module).
Frames: the crd structure plus N(0, 0.02 nm) noise (moves the switches off their plateaus).
  1. parity: energy / forces of the bias group, MOLINK mixed / double vs TorchForce double, bound 3x TorchForce's own
     mixed-vs-double difference + 1e3 eps (as M1); CV readout vs the numpy reference;
  2. determinism: same positions -> bitwise-equal energy and forces after other positions in between;
  3. optimal / simple are refused by name.
"""
import os

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u
import pytest

from conftest import EPS64

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]


def _dhfr():
    import openmmtools
    d = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
    prm = app.AmberPrmtopFile(os.path.join(d, "JAC.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(d, "JAC.inpcrd"))
    pos = np.array(crd.positions.value_in_unit(u.nanometer))
    box = np.array([[v.x, v.y, v.z] for v in crd.boxVectors.value_in_unit(u.nanometer)])
    return prm, pos, box


def _specs(ss_type="drmsd"):
    from om_sampling.spec import BiasSpec, CVSpec
    cvs = [CVSpec("alpha", "alpharmsd", (), True, {"type": ss_type, "residues": list(range(60))}),
           CVSpec("beta", "antibetarmsd", (), True, {"type": ss_type, "residues": list(range(40)), "style": "intra"}),
           CVSpec("betac", "antibetarmsd", (), True, {"type": ss_type, "residues": list(range(40)), "style": "intra",
                                                       "strands_cutoff": 0.9}),
           CVSpec("coord", "coordination", ((0, 4, 8, 12, 16), (20, 24, 28, 32)), True, {"r0": 0.5, "nn": 6})]
    biases = [BiasSpec("h", "harmonic", ("alpha", "beta", "betac", "coord"),
                       {"kappa": [10.0, 40.0, 40.0, 5.0], "at": [30.0, 0.5, 0.2, 2.0]})]
    return cvs, biases


def _legs():
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import PathABias
    prm, pos, box = _dhfr()
    cvs, biases = _specs()
    legs = {}
    for leg, cls in (("torch", PathABias), ("molink", PathAMolink)):
        for prec in ("mixed", "double"):
            system = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
            kw = {"cuda_graphs": False} if leg == "torch" else {}
            pa = cls(cvs, biases, system, prm.topology, force_group=1, readout_device="cpu", **kw)
            ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"),
                             {"Precision": prec})
            ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
            legs[(leg, prec)] = (pa, ctx)
    return legs, pos, box


def _eval(ctx, pos):
    ctx.setPositions(pos * u.nanometer)
    st = ctx.getState(getEnergy=True, getForces=True, groups={1})
    return (st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
            st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))


def test_parity_and_determinism():
    from om_sampling.cv import reference as cref
    legs, pos0, box = _legs()
    pa_ref = legs[("torch", "double")][0]
    rng = np.random.default_rng(17)
    frames = [pos0 + rng.normal(0, 0.02, pos0.shape) for _ in range(20)]
    E, F = {k: [] for k in legs}, {k: [] for k in legs}
    s_np, s_ro = [], []
    for pos in frames:
        for k, (pa, ctx) in legs.items():
            e, f = _eval(ctx, pos)
            E[k].append(e)
            F[k].append(f)
        cvv = cref.evaluate(pa_ref.cvs, pos, box, pa_ref.masses)
        s_np.append([cvv[c] for c in ("alpha", "beta", "betac", "coord")])
        ro = legs[("molink", "mixed")][0].cv_values(legs[("molink", "mixed")][1])
        s_ro.append([ro[pa_ref.cv_names.index(c)] for c in ("alpha", "beta", "betac", "coord")])
    E = {k: np.array(v) for k, v in E.items()}
    F = {k: np.array(v) for k, v in F.items()}
    s_np, s_ro = np.array(s_np), np.array(s_ro)
    ref_e, ref_f = E[("torch", "double")], F[("torch", "double")]
    noise_e = np.abs(E[("torch", "mixed")] - ref_e).max()
    noise_f = np.abs(F[("torch", "mixed")] - ref_f).max()
    floor_e, floor_f = 1e3 * EPS64 * np.abs(ref_e).max(), 1e3 * EPS64 * np.abs(ref_f).max()
    n_seg = {c.name: len(c.parameters.get("segments", ())) for c in pa_ref.cvs}
    print(f"\n  segments {n_seg}; s ranges alpha {s_np[:, 0].min():.2f}..{s_np[:, 0].max():.2f}, beta "
          f"{s_np[:, 1].min():.3f}..{s_np[:, 1].max():.3f}, betac {s_np[:, 2].min():.3f}..{s_np[:, 2].max():.3f}; "
          f"|E| <= {np.abs(ref_e).max():.1f}, |F| <= {np.abs(ref_f).max():.1f}; readout vs numpy "
          f"{np.abs(s_ro - s_np).max():.1e}; TorchForce mixed vs double: E {noise_e:.1e}, F {noise_f:.1e}")
    for prec in ("mixed", "double"):
        de = np.abs(E[("molink", prec)] - ref_e).max()
        df = np.abs(F[("molink", prec)] - ref_f).max()
        print(f"  MOLINK {prec} vs TorchForce double: E {de:.1e} (bound {3 * noise_e + floor_e:.1e}), "
              f"F {df:.1e} (bound {3 * noise_f + floor_f:.1e})")
        assert de <= 3 * noise_e + floor_e and df <= 3 * noise_f + floor_f
    assert np.abs(s_ro - s_np).max() <= 1e-9
    assert np.ptp(s_np[:, 0]) > 0.1 and np.ptp(s_np[:, 1]) > 1e-3
    # determinism
    pa, ctx = legs[("molink", "mixed")]
    e0, f0 = _eval(ctx, frames[0])
    same = []
    for pos in frames[1:6]:
        _eval(ctx, pos)
        e, f = _eval(ctx, frames[0])
        same.append(e == e0 and np.array_equal(f, f0))
    print(f"  deterministic: {sum(same)}/5 repeats bitwise equal")
    assert all(same)


@pytest.mark.parametrize("ss_type", ["optimal", "simple"])
def test_refuses_rmsd_types(ss_type):
    from om_sampling.runtime.molink_force import PathAMolink
    prm, pos, box = _dhfr()
    cvs, biases = _specs(ss_type)
    system = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    with pytest.raises(ValueError, match="only type drmsd"):
        PathAMolink(cvs, biases, system, prm.topology, readout_device="cpu")
