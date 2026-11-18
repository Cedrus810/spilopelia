"""MOLINK leg for the single-table methods of 2026-11-18 (opes_explore, ves, opes_expanded): PathBMolink hosts them
with PathBMetaD's own spec code (_init_table_spec: Sidecar method, VES stop rule and basis checks, grid, table name),
so only the force differs from the TorchForce leg. The table evaluation itself is the M2a module (test_molink_tables).

Per kind, DoubleWell2D (barrier 8 kJ/mol, minima x = +-0.5), CUDA mixed, strict Sidecar:
  1. an MD crash with the last checkpoint at step 300 + resume in a new Context == the uninterrupted run bitwise
     (positions, velocities, colvar), and the table changes during the run;
     ves: basis interval [-0.6, 0.6] (narrower than the wells' excursions): the run crosses it and must not stop;
     opes_expanded: 2 CVs (x, y), observation phase 4 PACE (initialisation at step 200, before the crash);
  2. the final table of that run on fresh TorchForce (PathBMetaD) and MOLINK legs, CUDA mixed / double: bias-group
     energy and forces at random positions (x beyond the grid too: clamp); tolerance as test_molink_tables: MOLINK vs
     PathBMetaD double within 3x PathBMetaD's own mixed-vs-double difference + a double rounding floor.
Needs OM_ES_MOLINK_BUILD and build/molink/lib{ost_geom_bias,ost_spline_host}.so.
"""
import json
import os
import shutil

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest

from conftest import EPS64, OUT

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]
N, STRIDE, TOTAL, CK, CRASH = 25, 2, 1000, 3, 325     # PACE 50; checkpoints every 75 steps -> last one at 300
PACE = N * STRIDE
CVS = [{"name": "x", "kind": "position", "atoms": [0], "pbc": False, "component": "x"},
       {"name": "y", "kind": "position", "atoms": [0], "pbc": False, "component": "y"}]
BIASES = {
    "opes_explore": {"cvs": ["x"], "sigma": [0.05], "barrier": 20.0, "grid_min": [-1.0], "grid_max": [1.0],
                     "grid_bin": [80]},
    "ves": {"cvs": ["x"], "basis": "legendre", "order": 8, "basis_min": -0.6, "basis_max": 0.6, "grid_bin": 60,
            "stepsize": 2.0, "target": "welltempered", "biasfactor": 8.0, "targetdist_stride": 2},
    "opes_expanded": {"cvs": ["x", "y"], "cv_min": [-0.7, 0.0], "cv_max": [0.7, 0.0], "sigma": 0.1, "add_p0": True,
                      "observation_steps": 4, "grid_min": [-1.3, -1.0], "grid_max": [1.3, 1.0], "grid_bin": [52, 40]},
}


class Crash(Exception):
    pass


def _cfg(kind):
    from om_sampling.spec import config_from_dict
    b = {"name": "nb", "kind": kind, "pace": PACE, "temperature": 300.0, **BIASES[kind]}
    return config_from_dict({"cvs": CVS, "biases": [b], "sidecar": {"method": kind, "update_stride": STRIDE}})


def _run_setup(cfg, fresh):
    from om_sampling.models import DoubleWell2D
    from om_sampling.runtime.molink_force import PathAMolink, PathBMolink
    system = DoubleWell2D().create_system()
    pa = PathAMolink(cfg.cvs, cfg.biases, system, None, readout_device="cpu")
    pb = PathBMolink(pa, cfg.biases[0], system, force_group=1)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(20261118)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    if fresh:
        ctx.setPositions([mm.Vec3(-0.5, 0.0, 0.0)])
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)
    return pa, pb, ctx


def _outdir(kind, name):
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    d = os.path.join(OUT, "molink_new_tables", kind, name)
    shutil.rmtree(d, ignore_errors=True)
    remove_workdir(default_workdir(os.path.join(d, "sidecar")))
    return d


def _final(ctx):
    st = ctx.getState(getPositions=True, getVelocities=True)
    return st.getPositions(asNumpy=True)._value, st.getVelocities(asNumpy=True)._value


def _strict_run_with_crash(kind):
    """(final table of the uninterrupted run, colvar rows) after asserting crash + resume bitwise."""
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = _cfg(kind)
    a = _outdir(kind, "once")
    pa, pb, ctx = _run_setup(cfg, True)
    SidecarRunner(ctx, pa, N, a, run_id="nt", checkpoint_every=CK, config=cfg, metad=pb).run(TOTAL)
    ref, table = _final(ctx), list(pb.values)
    del ctx, pa, pb
    b = _outdir(kind, "crash")
    pa, pb, ctx = _run_setup(cfg, True)

    class R(SidecarRunner):
        def _boundary(self, step):
            super()._boundary(step)
            if step == CRASH:
                raise Crash(step)

    with pytest.raises(Crash):
        R(ctx, pa, N, b, run_id="nt", checkpoint_every=CK, config=cfg, metad=pb).run(TOTAL)
    assert json.load(open(os.path.join(b, "state.json")))["step"] == 300
    del ctx, pa, pb
    pa, pb, ctx = _run_setup(cfg, False)
    SidecarRunner(ctx, pa, N, b, run_id="ignored", checkpoint_every=CK, config=cfg, metad=pb).run(TOTAL)
    got = _final(ctx)
    ca, cb = open(os.path.join(a, "colvar.dat")).read(), open(os.path.join(b, "colvar.dat")).read()
    vers = [json.loads(l) for l in open(os.path.join(a, "bias_versions.jsonl"))]
    rows = np.loadtxt(os.path.join(a, "colvar.dat"), comments="#")
    print(f"\n  {kind} on MOLINK, MD crash + resume: |dpos| {np.abs(ref[0] - got[0]).max():.1e}, |dvel| "
          f"{np.abs(ref[1] - got[1]).max():.1e}, colvar identical {ca == cb}; {len(vers) - 1} table commits; "
          f"x {rows[:, 3].min():.3f}..{rows[:, 3].max():.3f}; table {min(table):.2f}..{max(table):.2f} kJ/mol")
    assert np.array_equal(ref[0], got[0]) and np.array_equal(ref[1], got[1]) and ca == cb and len(vers) > 5
    return cfg, table, rows


def _eval(ctx, pos):
    ctx.setPositions(pos * u.nanometer)
    st = ctx.getState(getEnergy=True, getForces=True, groups={1})
    return (st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
            st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))


def _parity(cfg, table):
    from om_sampling.models import DoubleWell2D
    from om_sampling.runtime.molink_force import PathBMolink
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD
    legs = {}
    for leg in ("torch", "molink"):
        for prec in ("mixed", "double"):
            system = DoubleWell2D().create_system()
            pa = PathABias(cfg.cvs, [], system, None, readout_device="cpu", add_to_system=False)
            pb = (PathBMetaD(pa, cfg.biases[0], system, cuda_graphs=False, force_group=1) if leg == "torch"
                  else PathBMolink(pa, cfg.biases[0], system, force_group=1))
            ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"),
                             {"Precision": prec})
            pb.set_values(ctx, table)
            legs[(leg, prec)] = (pa, pb, ctx)
    rng = np.random.default_rng(13)
    E, F = {k: [] for k in legs}, {k: [] for k in legs}
    for _ in range(200):
        pos = np.array([[rng.uniform(-1.5, 1.5), rng.uniform(-1.2, 1.2), rng.uniform(-0.3, 0.3)]])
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
    print(f"  final table: |E| <= {np.abs(ref_e).max():.2f}, |F| <= {np.abs(ref_f).max():.1f}; PathBMetaD mixed vs "
          f"double: E {noise_e:.1e}, F {noise_f:.1e}")
    for prec in ("mixed", "double"):
        de = np.abs(E[("molink", prec)] - ref_e).max()
        df = np.abs(F[("molink", prec)] - ref_f).max()
        print(f"  MOLINK {prec} vs PathBMetaD double: E {de:.1e} (bound {3 * noise_e + floor_e:.1e}), "
              f"F {df:.1e} (bound {3 * noise_f + floor_f:.1e})")
        assert de <= 3 * noise_e + floor_e and df <= 3 * noise_f + floor_f
    assert np.ptp(ref_e) > 1.0


@pytest.mark.parametrize("kind", list(BIASES))
def test_molink_new_table_kind(kind):
    cfg, table, rows = _strict_run_with_crash(kind)
    if kind == "ves":   # the run crossed the basis interval and was not stopped (design_ves.md §7.2)
        assert np.abs(rows[:, 3]).max() > 0.6
    _parity(cfg, table)


def test_molink_stop_rule():
    """check_inside on the MOLINK host: ves keeps running outside its interval, opes_explore stops (N1)."""
    from om_sampling.runtime.molink_force import PathAMolink, PathBMolink
    from om_sampling.models import DoubleWell2D
    from om_sampling.runtime.openmm_torchforce import CVOutsideGridError
    for kind, stops in (("ves", False), ("opes_explore", True)):
        cfg = _cfg(kind)
        system = DoubleWell2D().create_system()
        pa = PathAMolink(cfg.cvs, cfg.biases, system, None, readout_device="cpu")
        pb = PathBMolink(pa, cfg.biases[0], system, force_group=1)
        s = np.zeros(len(pa.cv_names))
        s[pa.cv_names.index("x")] = 1.4
        assert pb.method == kind
        if stops:
            with pytest.raises(CVOutsideGridError):
                pb.check_inside(s, 100)
        else:
            pb.check_inside(s, 100)
