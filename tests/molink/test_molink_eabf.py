"""MOLINK leg M2b (docs/design_molink_leg.md): eABF on MOLINKForce (PathBEABFMolink: PathBEABF's dummy pairs, its
CustomCVForce swapped for module ost_geom_bias 0.2.0 with xdiff lambda CVs, springs, a lambda table and lambda walls)
vs PathBEABF (TorchForce CVs in a CustomCVForce).

  1. parity, CUDA mixed / double, energy and forces of the eABF force group (incl. the dummies): 1D non-periodic with
     both lambda walls, 1D periodic (torsion), 2D non-periodic with one wall per axis, 2D periodic (two torsions);
     random smooth table values (periodic: closing nodes equal to the first); random particle and lambda positions,
     lambda also outside the grid (clamp / wrap). Tolerance as M1 / M2a;
  2. strict Sidecar 2D eABF on the MOLINK leg (MullerBrown2D, CVs x, y): MD crash with a pending commit + resume in a
     new Context equals the uninterrupted run bitwise.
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
N_PART = 6
CVS = [{"name": "px", "kind": "position", "atoms": [0], "component": "x"},
       {"name": "py", "kind": "position", "atoms": [0], "component": "y"},
       {"name": "t1", "kind": "torsion", "atoms": [1, 2, 3, 4]},
       {"name": "t2", "kind": "torsion", "atoms": [2, 3, 4, 5]}]
CASES = {
    "1d_nonperiodic": {"cvs": ["px"], "grid_min": [-0.8], "grid_max": [0.8], "grid_bin": [16],
                       "lambda_lower_wall": {"at": -0.6, "kappa": 300.0}, "lambda_upper_wall": {"at": 0.5, "kappa": 200.0}},
    "1d_periodic": {"cvs": ["t1"], "grid_min": ["-pi"], "grid_max": ["pi"], "grid_bin": [24]},
    "2d_nonperiodic": {"cvs": ["px", "py"], "grid_min": [-0.8, -0.5], "grid_max": [0.8, 0.9], "grid_bin": [16, 14],
                       "lambda_lower_wall": [{"at": -0.6, "kappa": 300.0}, None],
                       "lambda_upper_wall": [None, {"at": 0.7, "kappa": 150.0}]},
    "2d_periodic": {"cvs": ["t1", "t2"], "grid_min": ["-pi", "-pi"], "grid_max": ["pi", "pi"], "grid_bin": [18, 20]},
}


def _cfg(case):
    from om_sampling.spec import config_from_dict
    b = {"name": "ea", "kind": "eabf", "temperature": 300.0, "pace": 50, **CASES[case]}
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
    from om_sampling.runtime.molink_force import PathBEABFMolink
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBEABF
    cfg = _cfg(case)
    out = {}
    for leg in ("torch", "molink"):
        for prec in ("mixed", "double"):
            system = _system()
            pa = PathABias(cfg.cvs, [], system, None, readout_device="cpu", add_to_system=False)
            if leg == "torch":
                ea = PathBEABF(pa, cfg.biases[0], system, cuda_graphs=False, force_group=1)
            else:
                ea = PathBEABFMolink(pa, cfg.biases[0], system, force_group=1)
            ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"),
                             {"Precision": prec})
            ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
            out[(leg, prec)] = (pa, ea, ctx)
    return cfg, out


def _table(ea, seed):
    rng = np.random.default_rng(seed)
    shape = [len(ea.values)] if ea.nd == 1 else list(ea.table_shape)
    axes = np.meshgrid(*[np.linspace(0, 1, n) for n in shape], indexing="ij")
    v = np.zeros(shape)
    for _ in range(4):
        k = rng.integers(1, 3, len(shape))
        v = v + rng.normal(0, 3) * np.cos(sum(2 * math.pi * ki * a for ki, a in zip(k, axes)) + rng.uniform(0, 6))
    if ea.periodic:
        for ax in range(len(shape)):
            idx = [slice(None)] * len(shape)
            idx[ax] = slice(-1, None)
            v[tuple(idx)] = np.take(v, [0], axis=ax)
    return list(v.flatten(order="F"))


@pytest.mark.parametrize("case", list(CASES))
def test_parity_with_pathbeabf(case):
    cfg, legs = _legs(case)
    vals = _table(legs[("torch", "double")][1], 3)
    for pa, ea, ctx in legs.values():
        ea.set_values(ctx, vals)
    nd = len(CASES[case]["cvs"])
    rng = np.random.default_rng(17)
    E, F = {k: [] for k in legs}, {k: [] for k in legs}
    for _ in range(200):
        pos = rng.uniform(-0.9, 3.5, (N_PART, 3))
        pos[0] = rng.uniform(-1.0, 1.0, 3)
        lam = list(rng.uniform(-1.0, 1.0, nd)) if "nonperiodic" in case else list(rng.uniform(-4, 4, nd))
        for k, (pa, ea, ctx) in legs.items():
            dummies = [[v.x, v.y, v.z] for v in ea.dummy_positions(lam[0] if nd == 1 else lam, BOX)]
            ctx.setPositions(np.vstack([pos, dummies]) * u.nanometer)
            st = ctx.getState(getEnergy=True, getForces=True, groups={1})
            E[k].append(st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
            F[k].append(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
    E = {k: np.array(v) for k, v in E.items()}
    F = {k: np.array(v) for k, v in F.items()}
    ref_e, ref_f = E[("torch", "double")], F[("torch", "double")]
    noise_e = np.abs(E[("torch", "mixed")] - ref_e).max()
    noise_f = np.abs(F[("torch", "mixed")] - ref_f).max()
    floor_e, floor_f = 1e3 * EPS64 * np.abs(ref_e).max(), 1e3 * EPS64 * np.abs(ref_f).max()
    print(f"\n  {case}: |E| <= {np.abs(ref_e).max():.1f}, |F| <= {np.abs(ref_f).max():.1f}; PathBEABF mixed vs double: "
          f"E {noise_e:.1e}, F {noise_f:.1e}")
    for prec in ("mixed", "double"):
        de = np.abs(E[("molink", prec)] - ref_e).max()
        df = np.abs(F[("molink", prec)] - ref_f).max()
        print(f"  MOLINK {prec} vs PathBEABF double: E {de:.1e} (bound {3 * noise_e + floor_e:.1e}), "
              f"F {df:.1e} (bound {3 * noise_f + floor_f:.1e})")
        assert de <= 3 * noise_e + floor_e and df <= 3 * noise_f + floor_f
    assert np.ptp(ref_e) > 1.0


class Crash(Exception):
    pass


def test_eabf_2d_sidecar_resume_bitwise():
    from om_sampling.models import MullerBrown2D
    from om_sampling.runtime.molink_force import PathAMolink, PathBEABFMolink
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    from om_sampling.spec import config_from_dict
    N, STRIDE, TOTAL, CK = 25, 2, 1000, 3
    cfg = config_from_dict({
        "cvs": [{"name": "x", "kind": "position", "atoms": [0], "pbc": False, "component": "x"},
                {"name": "y", "kind": "position", "atoms": [0], "pbc": False, "component": "y"}],
        "biases": [{"name": "ea", "kind": "eabf", "cvs": ["x", "y"], "grid_min": [-0.8, -0.3], "grid_max": [0.6, 1.05],
                    "grid_bin": [28, 27], "temperature": 300.0, "pace": N * STRIDE, "fullsamples": 4.0}],
        "sidecar": {"method": "eabf", "update_stride": STRIDE}})
    xy0 = [-0.28, 0.72]

    def setup(fresh):
        system = MullerBrown2D().create_system()
        pa = PathAMolink(cfg.cvs, cfg.biases, system, None, readout_device="cpu")
        ea = PathBEABFMolink(pa, cfg.biases[0], system, force_group=1)
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261105)
        ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
        if fresh:
            ctx.setPositions([mm.Vec3(xy0[0], xy0[1], 0.0)] + ea.dummy_positions(xy0))
            ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)
        return pa, ea, ctx

    def outdir(name):
        d = os.path.join(OUT, "molink_m2b", name)
        shutil.rmtree(d, ignore_errors=True)
        remove_workdir(default_workdir(os.path.join(d, "sidecar")))
        return d

    def final(ctx):
        st = ctx.getState(getPositions=True, getVelocities=True)
        return st.getPositions(asNumpy=True)._value, st.getVelocities(asNumpy=True)._value

    a = outdir("once")
    pa, ea, ctx = setup(True)
    SidecarRunner(ctx, pa, N, a, run_id="m2b", checkpoint_every=CK, config=cfg, metad=ea).run(TOTAL)
    ref = final(ctx)
    b = outdir("crash")
    pa, ea, ctx = setup(True)

    class R(SidecarRunner):
        def _boundary(self, step):
            super()._boundary(step)
            if step == 175:
                raise Crash(step)

    with pytest.raises(Crash):
        R(ctx, pa, N, b, run_id="m2b", checkpoint_every=CK, config=cfg, metad=ea).run(TOTAL)
    assert json.load(open(os.path.join(b, "state.json")))["sidecar"]["lag_pending"]["update"]
    del ctx, pa, ea
    pa, ea, ctx = setup(False)
    SidecarRunner(ctx, pa, N, b, run_id="ignored", checkpoint_every=CK, config=cfg, metad=ea).run(TOTAL)
    got = final(ctx)
    ca, cb = open(os.path.join(a, "colvar.dat")).read(), open(os.path.join(b, "colvar.dat")).read()
    vers = [json.loads(l) for l in open(os.path.join(a, "bias_versions.jsonl"))]
    print(f"\n  2D eABF on MOLINK, MD crash + resume: |dpos| {np.abs(ref[0] - got[0]).max():.1e}, |dvel| "
          f"{np.abs(ref[1] - got[1]).max():.1e}, colvar identical {ca == cb}; {len(vers) - 1} table commits")
    assert np.array_equal(ref[0], got[0]) and np.array_equal(ref[1], got[1]) and ca == cb and len(vers) > 3
