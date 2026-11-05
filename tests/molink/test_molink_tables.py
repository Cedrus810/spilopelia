"""MOLINK leg M2a (docs/design_molink_leg.md, decision K2 (a)): path B table biases on MOLINKForce (PathBMolink, module
ost_geom_bias 0.2.0, spline coefficients from OpenMM's SplineFitter on the host) vs PathBMetaD (TorchForce CVs in a
CustomCVForce with a Continuous{1,2,3}DFunction).

  1. parity, CUDA mixed / double: 1D non-periodic (distance; arguments outside the grid -> clamp, zero table force),
     1D periodic (torsion, arguments wrapped), 2D periodic (two torsions), 2D non-periodic (distance, position),
     3D non-periodic (distance, angle, position); random smooth node values; energy and forces of the bias group.
     Tolerance as M1: MOLINK vs PathBMetaD double within 3x PathBMetaD's own mixed-vs-double difference + a double
     rounding floor;
  2. set_values acts on the next force evaluation (both legs, same new table);
  3. strict Sidecar MetaD on the MOLINK leg (PathAMolink readout + PathBMolink, DoubleWell2D, CV = x): an MD crash with
     a pending commit + resume in a new Context equals the uninterrupted run bitwise; the table changes during the run.
Needs OM_ES_MOLINK_BUILD and build/molink/lib{ost_geom_bias,ost_spline_host}.so.
"""
import json
import math
import os
import shutil

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest

from conftest import EPS64, OUT

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]
BOX = np.array([[3.0, 0.0, 0.0], [0.5, 3.0, 0.0], [0.3, -0.4, 3.0]])
N_PART = 8
CVS = [{"name": "d01", "kind": "distance", "atoms": [0, 1]},
       {"name": "a234", "kind": "angle", "atoms": [2, 3, 4]},
       {"name": "t1234", "kind": "torsion", "atoms": [1, 2, 3, 4]},
       {"name": "t5674", "kind": "torsion", "atoms": [5, 6, 7, 4]},
       {"name": "px", "kind": "position", "atoms": [5], "component": "x"}]
CASES = {  # name: (CVs, grid_min, grid_max, grid_bin, interval)
    "1d_nonperiodic": (["d01"], [0.4], [2.0], [40], None),
    "1d_interval": (["d01"], [0.4], [2.0], [40], [0.7, 1.6]),
    "1d_periodic": (["t1234"], ["-pi"], ["pi"], [36], None),
    "2d_periodic": (["t1234", "t5674"], ["-pi", "-pi"], ["pi", "pi"], [24, 20], None),
    "2d_nonperiodic": (["d01", "px"], [0.4, -1.0], [2.0, 2.0], [20, 18], None),
    "3d_nonperiodic": (["d01", "a234", "px"], [0.4, 0.3, -1.0], [2.0, 2.9, 2.0], [10, 9, 8], None),
}


def _cfg(case):
    from om_sampling.spec import config_from_dict
    cvs, gmin, gmax, gbin, interval = CASES[case]
    b = {"name": "mtd", "kind": "metad", "cvs": cvs, "sigma": [0.1] * len(cvs), "height": 1.0, "pace": 50,
         "biasfactor": 6.0, "temperature": 300.0, "grid_min": gmin, "grid_max": gmax, "grid_bin": gbin}
    if interval is not None:
        b["interval"] = interval
    return config_from_dict({"cvs": CVS, "biases": [b]})


def _system():
    s = mm.System()
    for _ in range(N_PART):
        s.addParticle(12.0)
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
    f = mm.CustomBondForce("0")
    f.setUsesPeriodicBoundaryConditions(True)
    s.addForce(f)
    return s


def _legs(case):
    from om_sampling.runtime.molink_force import PathBMolink
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD
    cfg = _cfg(case)
    out = {}
    for leg in ("torch", "molink"):
        for prec in ("mixed", "double"):
            system = _system()
            pa = PathABias(cfg.cvs, [], system, None, readout_device="cpu", add_to_system=False)
            if leg == "torch":
                pb = PathBMetaD(pa, cfg.biases[0], system, cuda_graphs=False, force_group=1)
            else:
                pb = PathBMolink(pa, cfg.biases[0], system, force_group=1)
            ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"),
                             {"Precision": prec})
            ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
            out[(leg, prec)] = (pa, pb, ctx)
    return cfg, out


def _table(pb, seed):
    """Smooth random node values (periodic axes: the closing node repeats the first, as PathBMetaD tables)."""
    rng = np.random.default_rng(seed)
    shape = pb.grid_shape
    axes = np.meshgrid(*[np.linspace(0, 1, n) for n in shape], indexing="ij")
    v = 5.0 * np.ones(shape)
    for k in range(4):
        w = rng.normal(0, 1, len(shape)) * 2 * math.pi
        v = v + rng.normal(0, 3) * np.cos(sum(wi * a for wi, a in zip(np.round(w / (2 * math.pi)) * 2 * math.pi, axes))
                                           + rng.uniform(0, 6))
    if all(pb.periodic):     # OpenMM's periodic splines need the closing nodes exactly equal to the first ones
        for ax in range(len(shape)):
            first = np.take(v, [0], axis=ax)
            idx = [slice(None)] * len(shape)
            idx[ax] = slice(-1, None)
            v[tuple(idx)] = first
    return list(v.flatten(order="F"))


def _eval(ctx, pos):
    ctx.setPositions(pos * u.nanometer)
    st = ctx.getState(getEnergy=True, getForces=True, groups={1})
    return (st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
            st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))


@pytest.mark.parametrize("case", list(CASES))
def test_parity_with_pathbmetad(case):
    cfg, legs = _legs(case)
    vals = _table(legs[("torch", "double")][1], 7)
    for pa, pb, ctx in legs.values():
        pb.set_values(ctx, vals)
    rng = np.random.default_rng(13)
    E, F = {k: [] for k in legs}, {k: [] for k in legs}
    for _ in range(200):
        pos = rng.uniform(-1.0, 4.0, (N_PART, 3))
        for k, (pa, pb, ctx) in legs.items():
            e, f = _eval(ctx, pos)
            E[k].append(e)
            F[k].append(f)
    E = {k: np.array(v) for k, v in E.items()}
    F = {k: np.array(v) for k, v in F.items()}
    ref_e, ref_f = E[("torch", "double")], F[("torch", "double")]
    noise_e = np.abs(E[("torch", "mixed")] - ref_e).max()
    noise_f = np.abs(F[("torch", "mixed")] - ref_f).max()
    floor_e, floor_f = 1e3 * EPS64 * np.abs(ref_e).max(), 1e3 * EPS64 * np.abs(ref_f).max()
    print(f"\n  {case}: |E| <= {np.abs(ref_e).max():.2f}, |F| <= {np.abs(ref_f).max():.1f}; PathBMetaD mixed vs double: "
          f"E {noise_e:.1e}, F {noise_f:.1e}")
    for prec in ("mixed", "double"):
        de = np.abs(E[("molink", prec)] - ref_e).max()
        df = np.abs(F[("molink", prec)] - ref_f).max()
        print(f"  MOLINK {prec} vs PathBMetaD double: E {de:.1e} (bound {3 * noise_e + floor_e:.1e}), "
              f"F {df:.1e} (bound {3 * noise_f + floor_f:.1e})")
        assert de <= 3 * noise_e + floor_e and df <= 3 * noise_f + floor_f
    assert np.ptp(ref_e) > 1.0


def test_set_values_next_evaluation():
    cfg, legs = _legs("2d_periodic")
    pos = np.random.default_rng(4).uniform(0, 3, (N_PART, 3))
    v1, v2 = _table(legs[("torch", "double")][1], 1), _table(legs[("torch", "double")][1], 2)
    out = {}
    for k in (("torch", "double"), ("molink", "mixed")):
        pa, pb, ctx = legs[k]
        pb.set_values(ctx, v1)
        e1 = _eval(ctx, pos)[0]
        pb.set_values(ctx, v2)
        out[k] = (e1, _eval(ctx, pos)[0])
    print(f"\n  set_values: TorchForce double {out[('torch', 'double')]}, MOLINK mixed {out[('molink', 'mixed')]}")
    (t1, t2), (m1, m2) = out[("torch", "double")], out[("molink", "mixed")]
    assert abs(t2 - t1) > 1e-2 and abs(m1 - t1) < 1e-4 and abs(m2 - t2) < 1e-4


class Crash(Exception):
    pass


def test_metad_sidecar_resume_bitwise():
    from om_sampling.models import DoubleWell2D
    from om_sampling.runtime.molink_force import PathAMolink, PathBMolink
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    from om_sampling.spec import config_from_dict
    N, STRIDE, TOTAL, CK = 25, 2, 1000, 3
    cfg = config_from_dict({
        "cvs": [{"name": "x", "kind": "position", "atoms": [0], "pbc": False, "component": "x"}],
        "biases": [{"name": "mtd", "kind": "metad", "cvs": ["x"], "sigma": [0.05], "height": 1.0, "pace": N * STRIDE,
                    "biasfactor": 8.0, "temperature": 300.0, "grid_min": [-1.0], "grid_max": [1.0], "grid_bin": [80]}],
        "sidecar": {"method": "metad", "update_stride": STRIDE}})

    def setup(fresh):
        system = DoubleWell2D().create_system()
        pa = PathAMolink(cfg.cvs, cfg.biases, system, None, readout_device="cpu")
        pb = PathBMolink(pa, cfg.biases[0], system, force_group=1)
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261105)
        ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
        if fresh:
            ctx.setPositions([mm.Vec3(-0.5, 0.0, 0.0)])
            ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)
        return pa, pb, ctx

    def outdir(name):
        d = os.path.join(OUT, "molink_m2", name)
        shutil.rmtree(d, ignore_errors=True)
        remove_workdir(default_workdir(os.path.join(d, "sidecar")))
        return d

    def final(ctx):
        st = ctx.getState(getPositions=True, getVelocities=True)
        return st.getPositions(asNumpy=True)._value, st.getVelocities(asNumpy=True)._value

    a = outdir("once")
    pa, pb, ctx = setup(True)
    SidecarRunner(ctx, pa, N, a, run_id="m2", checkpoint_every=CK, config=cfg, metad=pb).run(TOTAL)
    ref = final(ctx)
    b = outdir("crash")
    pa, pb, ctx = setup(True)

    class R(SidecarRunner):
        def _boundary(self, step):
            super()._boundary(step)
            if step == 175:
                raise Crash(step)

    with pytest.raises(Crash):
        R(ctx, pa, N, b, run_id="m2", checkpoint_every=CK, config=cfg, metad=pb).run(TOTAL)
    st = json.load(open(os.path.join(b, "state.json")))
    assert st["step"] == 150 and st["sidecar"]["lag_pending"]["update"]
    del ctx, pa, pb
    pa, pb, ctx = setup(False)
    SidecarRunner(ctx, pa, N, b, run_id="ignored", checkpoint_every=CK, config=cfg, metad=pb).run(TOTAL)
    got = final(ctx)
    ca, cb = open(os.path.join(a, "colvar.dat")).read(), open(os.path.join(b, "colvar.dat")).read()
    vers = [json.loads(l) for l in open(os.path.join(a, "bias_versions.jsonl"))]
    rows = np.loadtxt(os.path.join(a, "colvar.dat"), comments="#")
    print(f"\n  MetaD on MOLINK, MD crash + resume: |dpos| {np.abs(ref[0] - got[0]).max():.1e}, |dvel| "
          f"{np.abs(ref[1] - got[1]).max():.1e}, colvar identical {ca == cb}; {len(vers) - 1} table commits; "
          f"x {rows[:, 3].min():.3f}..{rows[:, 3].max():.3f}")
    assert np.array_equal(ref[0], got[0]) and np.array_equal(ref[1], got[1]) and ca == cb and len(vers) > 5
