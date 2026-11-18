"""PBMetaD on the MOLINK leg (docs/design_pbmetad_molink.md, user decisions PM1-PM4 2026-11-18 "可以"; module 0.8.7
pb_* families): PathBPBMolink vs PathBPBMetaD (TorchForce CVs + N Continuous1DFunction in a CustomCVForce).

  PBM-V1  combiner parity, CUDA mixed / double, same family tables (smooth random node values), 200 random
          configurations of 8 particles in a triclinic box (non-periodic families also beyond their grids: clamp):
          N=2 periodic (two torsions), N=2 non-periodic (distance, position x), N=4 mixed periodicity. Tolerance as
          test_molink_tables: MOLINK vs PathBPBMetaD double within 3x PathBPBMetaD's own mixed-vs-double difference + a
          double rounding floor;
  PBM-V2  (1) ties: two families on two identical distance CVs with identical tables (V_0 == V_1 always, min has two
          branches); (2) every family ~800 kT: both legs finite and equal within the same bound (the unshifted
          log-sum-exp overflows: checked in numpy);
  PBM-V3  strict Sidecar PBMetaD on the MOLINK leg (DoubleWell2D, families x and y): an MD crash with the last
          checkpoint at step 300 + resume in a new Context == the uninterrupted run bitwise; its final table on both
          legs within the PBM-V1 bound;
  PBM-V4  module create errors of the pb_* keys, each by its reason text (Reference platform, as the other
          create-error tests: a failed CUDA Context leaks its CUDA context in OpenMM 8.5.2).
Needs OM_ES_MOLINK_BUILD and a module >= 0.8.7 (OM_ES_MOLINK_MODULES or build/molink).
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
from test_molink_tables import BOX, CVS, N_PART, _eval, _system

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]
from om_sampling.sidecar.methods.metad import KB_PLUMED  # noqa: E402

KBT = KB_PLUMED * 300.0                     # as PathBPBMetaD.kbt
CVS_PB = CVS + [{"name": "d01b", "kind": "distance", "atoms": [0, 1]}]
CASES = {  # name: (CVs, grid_min, grid_max, grid_bin)
    "2_periodic": (["t1234", "t5674"], ["-pi", "-pi"], ["pi", "pi"], [36, 30]),
    "2_nonperiodic": (["d01", "px"], [0.4, -1.0], [2.0, 2.0], [40, 36]),
    "4_mixed": (["d01", "t1234", "a234", "t5674"], [0.4, "-pi", 0.3, "-pi"], [2.0, "pi", 2.9, "pi"], [40, 36, 30, 24]),
    "tie": (["d01", "d01b"], [0.4, 0.4], [2.0, 2.0], [40, 40]),
}


def _cfg(cvs, gmin, gmax, gbin, cv_defs=CVS_PB, sidecar=None):
    from om_sampling.spec import config_from_dict
    b = {"name": "pb", "kind": "pbmetad", "cvs": cvs, "sigma": [0.1] * len(cvs), "height": 1.0, "pace": 50,
         "biasfactor": 6.0, "temperature": 300.0, "grid_min": gmin, "grid_max": gmax, "grid_bin": gbin}
    d = {"cvs": cv_defs, "biases": [b]}
    if sidecar:
        d["sidecar"] = sidecar
    return config_from_dict(d)


def _family_tables(pb, seed, same=False, shift=0.0):
    """Smooth random node values per family (periodic: the closing node repeats the first), concatenated."""
    rng = np.random.default_rng(seed)
    out, first = [], None
    for i, n in enumerate(pb.sizes):
        x = np.linspace(0, 1, n)
        v = 5.0 + sum(rng.normal(0, 3) * np.cos(2 * math.pi * rng.integers(1, 4) * x + rng.uniform(0, 6))
                      for _ in range(3))
        if pb.periodic[i]:
            v[-1] = v[0]
        if same:
            first = v if first is None else first
            v = first
        out += list(v + shift)
    return out


def _legs(cfg, system_fn, box=True):
    from om_sampling.runtime.molink_force import PathBPBMolink
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBPBMetaD
    legs = {}
    for leg in ("torch", "molink"):
        for prec in ("mixed", "double"):
            system = system_fn()
            pa = PathABias(cfg.cvs, [], system, None, readout_device="cpu", add_to_system=False)
            pb = (PathBPBMetaD(pa, cfg.biases[0], system, cuda_graphs=False, force_group=1) if leg == "torch"
                  else PathBPBMolink(pa, cfg.biases[0], system, force_group=1))
            ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"),
                             {"Precision": prec})
            if box:
                ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
            legs[(leg, prec)] = (pa, pb, ctx)
    return legs


def _compare(legs, table, positions, tag):
    for pa, pb, ctx in legs.values():
        pb.set_values(ctx, table)
    E, F = {k: [] for k in legs}, {k: [] for k in legs}
    for pos in positions:
        for k, (pa, pb, ctx) in legs.items():
            e, f = _eval(ctx, pos)
            E[k].append(e)
            F[k].append(f)
    E = {k: np.array(v) for k, v in E.items()}
    F = {k: np.array(v) for k, v in F.items()}
    ref_e, ref_f = E[("torch", "double")], F[("torch", "double")]
    assert np.all(np.isfinite(ref_e)) and np.all(np.isfinite(ref_f))
    noise_e = np.abs(E[("torch", "mixed")] - ref_e).max()
    noise_f = np.abs(F[("torch", "mixed")] - ref_f).max()
    floor_e, floor_f = 1e3 * EPS64 * np.abs(ref_e).max(), 1e3 * EPS64 * np.abs(ref_f).max()
    print(f"\n  {tag}: E {ref_e.min():.2f}..{ref_e.max():.2f}, |F| <= {np.abs(ref_f).max():.1f}; PathBPBMetaD mixed vs "
          f"double: E {noise_e:.1e}, F {noise_f:.1e}")
    for prec in ("mixed", "double"):
        de = np.abs(E[("molink", prec)] - ref_e).max()
        df = np.abs(F[("molink", prec)] - ref_f).max()
        print(f"  MOLINK {prec} vs PathBPBMetaD double: E {de:.1e} (bound {3 * noise_e + floor_e:.1e}), "
              f"F {df:.1e} (bound {3 * noise_f + floor_f:.1e})")
        assert np.all(np.isfinite(E[("molink", prec)])) and np.all(np.isfinite(F[("molink", prec)]))
        assert de <= 3 * noise_e + floor_e and df <= 3 * noise_f + floor_f
    return ref_e


def _random_positions(seed, n=200):
    rng = np.random.default_rng(seed)
    return [rng.uniform(-1.0, 4.0, (N_PART, 3)) for _ in range(n)]


# ---------------------------------------------------------------- PBM-V1 / PBM-V2 (1)

@pytest.mark.parametrize("case", list(CASES))
def test_combiner_parity(case):
    cfg = _cfg(*CASES[case])
    legs = _legs(cfg, _system)    # CVS_PB only adds a CV on existing particles
    table = _family_tables(legs[("torch", "double")][1], 7, same=(case == "tie"))
    ref_e = _compare(legs, table, _random_positions(13), case)
    # not a flat bias: the energies span >> the ~1e-6 kJ/mol noise (tie: 0.60 kJ/mol, most distances are clamped)
    assert np.ptp(ref_e) > 0.1


# ---------------------------------------------------------------- PBM-V2 (2)

def test_large_bias_finite():
    cfg = _cfg(*CASES["4_mixed"])
    legs = _legs(cfg, _system)
    table = _family_tables(legs[("torch", "double")][1], 3, shift=800 * KBT)
    vals = np.array(table)
    with np.errstate(over="ignore"):
        naive = -KBT * np.log(np.mean(np.exp(-vals[:4] / KBT)))       # unshifted, on node values: 0 -> inf
    print(f"\n  ~800 kT: unshifted log-sum-exp of the node values = {naive}")
    assert not np.isfinite(naive)
    _compare(legs, table, _random_positions(5, 100), "4_mixed + 800 kT")


# ---------------------------------------------------------------- PBM-V3 runner

class Crash(Exception):
    pass


N, STRIDE, TOTAL, CK, CRASH = 25, 2, 1000, 3, 325     # PACE 50; checkpoints every 75 steps -> last one at 300
XY = [{"name": "x", "kind": "position", "atoms": [0], "pbc": False, "component": "x"},
      {"name": "y", "kind": "position", "atoms": [0], "pbc": False, "component": "y"}]


def _runner_cfg():
    return _cfg(["x", "y"], [-1.2, -1.0], [1.2, 1.0], [96, 80], cv_defs=XY,
                sidecar={"method": "pbmetad", "update_stride": STRIDE})


def _run_setup(cfg, fresh):
    from om_sampling.models import DoubleWell2D
    from om_sampling.runtime.molink_force import PathAMolink, PathBPBMolink
    system = DoubleWell2D().create_system()
    pa = PathAMolink(cfg.cvs, cfg.biases, system, None, readout_device="cpu")
    pb = PathBPBMolink(pa, cfg.biases[0], system, force_group=1)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(20261118)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    if fresh:
        ctx.setPositions([mm.Vec3(-0.5, 0.0, 0.0)])
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)
    return pa, pb, ctx


def _outdir(name):
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    d = os.path.join(OUT, "molink_pbmetad", name)
    shutil.rmtree(d, ignore_errors=True)
    remove_workdir(default_workdir(os.path.join(d, "sidecar")))
    return d


def _final(ctx):
    st = ctx.getState(getPositions=True, getVelocities=True)
    return st.getPositions(asNumpy=True)._value, st.getVelocities(asNumpy=True)._value


def test_runner_resume_bitwise_and_final_table():
    from om_sampling.models import DoubleWell2D
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    cfg = _runner_cfg()
    a = _outdir("once")
    pa, pb, ctx = _run_setup(cfg, True)
    SidecarRunner(ctx, pa, N, a, run_id="pbm", checkpoint_every=CK, config=cfg, metad=pb).run(TOTAL)
    ref, table = _final(ctx), list(pb.values)
    del ctx, pa, pb
    b = _outdir("crash")
    pa, pb, ctx = _run_setup(cfg, True)

    class R(SidecarRunner):
        def _boundary(self, step):
            super()._boundary(step)
            if step == CRASH:
                raise Crash(step)

    with pytest.raises(Crash):
        R(ctx, pa, N, b, run_id="pbm", checkpoint_every=CK, config=cfg, metad=pb).run(TOTAL)
    assert json.load(open(os.path.join(b, "state.json")))["step"] == 300
    del ctx, pa, pb
    pa, pb, ctx = _run_setup(cfg, False)
    SidecarRunner(ctx, pa, N, b, run_id="ignored", checkpoint_every=CK, config=cfg, metad=pb).run(TOTAL)
    got = _final(ctx)
    ca, cb = open(os.path.join(a, "colvar.dat")).read(), open(os.path.join(b, "colvar.dat")).read()
    vers = [json.loads(l) for l in open(os.path.join(a, "bias_versions.jsonl"))]
    rows = np.loadtxt(os.path.join(a, "colvar.dat"), comments="#")
    print(f"\n  pbmetad on MOLINK, MD crash + resume: |dpos| {np.abs(ref[0] - got[0]).max():.1e}, |dvel| "
          f"{np.abs(ref[1] - got[1]).max():.1e}, colvar identical {ca == cb}; {len(vers) - 1} table commits; "
          f"x {rows[:, 3].min():.3f}..{rows[:, 3].max():.3f}; table {min(table):.2f}..{max(table):.2f} kJ/mol")
    assert np.array_equal(ref[0], got[0]) and np.array_equal(ref[1], got[1]) and ca == cb and len(vers) > 5
    legs = _legs(cfg, lambda: DoubleWell2D().create_system(), box=False)
    rng = np.random.default_rng(17)
    pos = [np.array([[rng.uniform(-1.5, 1.5), rng.uniform(-1.3, 1.3), rng.uniform(-0.3, 0.3)]]) for _ in range(200)]
    _compare(legs, table, pos, "runner final table")


# ---------------------------------------------------------------- PBM-V4 create errors

GOOD = {"cv_kind": [0, 0], "cv_atoms": [0, 1, -1, -1, 2, 3, -1, -1], "cv_pbc": [0, 0],
        "pb_cv": [0, 1], "pb_n": [5, 6], "pb_min": [0.1, 0.1], "pb_max": [1.0, 1.5], "pb_periodic": [0, 0],
        "pb_lo": [0.1001, 0.1001], "pb_hi": [0.9999, 1.4999], "pb_kbt": [KBT]}


def _module_context(config, table_len=None):
    from om_sampling.runtime.molink_force import module_library, molinkforce
    s = mm.System()
    for _ in range(4):
        s.addParticle(12.0)
    f = molinkforce().MOLINKForce("abi.module")
    f.setModuleLibrary(module_library("ost_geom_bias"))
    f.setModuleConfig(json.dumps(config))
    n = table_len if table_len is not None else 2 * sum(int(k) for k in config.get("pb_n", [])) or 1
    i = f.addTable("bias", [n])
    f.setTableValues(i, np.zeros(n))
    s.addForce(f)
    ctx = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(np.array([[0, 0, 0], [0.5, 0, 0], [0, 1, 0], [0, 1, 0.7]], dtype=float) * u.nanometer)
    return ctx


@pytest.mark.parametrize("change,reason", [
    ({"pb_n": [5]}, "every pb_\\* list \\(except pb_kbt\\) must hold one entry per family"),
    ({"pb_kbt": [0.0]}, "pb_kbt must hold one value > 0"),
    ({"pb_kbt": [KBT, KBT]}, "pb_kbt must hold one value > 0"),
    ({"pb_cv": [0, 2]}, "PBMetaD family 1: pb_cv out of range"),
    ({"pb_cv": [0, 0]}, "PBMetaD family 1: pb_cv repeats CV 0"),
    ({"pb_n": [5, 2]}, "PBMetaD family 1: pb_n must be an integer >= 3"),
    ({"pb_max": [1.0, 0.1]}, "PBMetaD family 1: pb_max must exceed pb_min"),
    ({"pb_lo": [0.05, 0.1001]}, "PBMetaD family 0: need pb_min <= pb_lo < pb_hi <= pb_max"),
    ({"table_cv": [0], "table_min": [0.1], "table_max": [1.0], "table_n": [5], "table_periodic": [0],
      "table_lo": [0.2], "table_hi": [0.9]}, "pb_\\* \\(PBMetaD families\\) and table_\\* cannot be used together"),
    ({k: v * 33 for k, v in [("pb_cv", [0, 1]), ("pb_n", [5, 6]), ("pb_min", [0.1, 0.1]), ("pb_max", [1.0, 1.5]),
                              ("pb_periodic", [0, 0]), ("pb_lo", [0.2, 0.2]), ("pb_hi", [0.9, 0.9])]},
     "at most 64 PBMetaD families"),
])
def test_create_errors(change, reason):
    _module_context(GOOD).getState(getEnergy=True)       # the unchanged config creates and evaluates
    with pytest.raises(Exception, match=reason):
        _module_context(dict(GOOD, **change)).getState(getEnergy=True)


def test_table_length_error():
    with pytest.raises(Exception, match="buffer slot 'tables' nbytes"):
        _module_context(GOOD, table_len=21).getState(getEnergy=True)
