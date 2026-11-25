"""MOLINK leg of the composite method (docs/design_multibias.md §2 / §4, M4: one MOLINKForce per component, each with
its own table; TODOLIST 1120-08). DoubleWell2D, CV x / y = position components, bias "ox" OPES on x (PACE 50), "oy" OPES
on y (PACE 100), CUDA mixed, strict Sidecar, one force group for both tables.

  1. MOLINK leg: an MD crash with the last checkpoint at 300 + resume in a new Context == the uninterrupted run bitwise
     (positions, velocities, colvar, both components' kernels); both tables change during the run;
  2. the two final tables on fresh TorchForce (PathBMulti of PathBMetaD) and MOLINK (PathBMulti of PathBMolink) legs,
     CUDA mixed / double: energy and forces of the bias group (= V_ox(x) + V_oy(y)) at random positions; tolerance as
     test_molink_tables: MOLINK vs TorchForce double within 3x TorchForce's own mixed-vs-double difference + a double
     rounding floor;
  3. api.Job with sidecar method composite on both force backends (the api wiring): runs, both components deposit,
     the identity names both biases.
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
N, STRIDE, TOTAL, CK, CRASH = 25, 2, 1000, 3, 325
PACE = N * STRIDE
CVS = [{"name": "x", "kind": "position", "atoms": [0], "pbc": False, "component": "x"},
       {"name": "y", "kind": "position", "atoms": [0], "pbc": False, "component": "y"}]


class Crash(Exception):
    pass


def _raw():
    common = {"kind": "opes_metad", "barrier": 20.0, "temperature": 300.0, "grid_bin": [80], "grid_min": [-1.0],
              "grid_max": [1.0]}
    return {"cvs": CVS, "biases": [dict(common, name="ox", cvs=["x"], sigma=[0.05], pace=PACE),
                                   dict(common, name="oy", cvs=["y"], sigma=[0.04], pace=2 * PACE)],
            "sidecar": {"method": "composite", "update_stride": STRIDE}}


def _cfg():
    from om_sampling.spec import config_from_dict
    return config_from_dict(_raw())


def _run_setup(cfg, fresh):
    from om_sampling.models import DoubleWell2D
    from om_sampling.runtime.molink_force import PathAMolink, PathBMolink
    from om_sampling.runtime.openmm_torchforce import PathBMulti
    system = DoubleWell2D().create_system()
    pa = PathAMolink(cfg.cvs, cfg.biases, system, None, readout_device="cpu")
    pb = PathBMulti([PathBMolink(pa, b, system, force_group=1) for b in cfg.biases])
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(20261123)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    if fresh:
        ctx.setPositions([mm.Vec3(-0.5, 0.05, 0.0)])
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)
    return pa, pb, ctx


def _outdir(name):
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    d = os.path.join(OUT, "molink_composite", name)
    shutil.rmtree(d, ignore_errors=True)
    remove_workdir(default_workdir(os.path.join(d, "sidecar")))
    return d


def _final(ctx):
    st = ctx.getState(getPositions=True, getVelocities=True)
    return st.getPositions(asNumpy=True)._value, st.getVelocities(asNumpy=True)._value


def _logs(d):
    return {b: open(os.path.join(d, "sidecar", f"hills_{b}.jsonl")).read() for b in ("ox", "oy")}


def _eval(ctx, pos):
    ctx.setPositions(pos * u.nanometer)
    st = ctx.getState(getEnergy=True, getForces=True, groups={1})
    return (st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
            st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))


def test_molink_composite_crash_resume_and_parity():
    from om_sampling.models import DoubleWell2D
    from om_sampling.runtime.molink_force import PathBMolink
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD, PathBMulti, SidecarRunner
    cfg = _cfg()
    a = _outdir("once")
    pa, pb, ctx = _run_setup(cfg, True)
    SidecarRunner(ctx, pa, N, a, run_id="cm", checkpoint_every=CK, config=cfg, metad=pb).run(TOTAL)
    ref, tables = _final(ctx), {c.name: list(c.values) for c in pb.components}
    del ctx, pa, pb
    b = _outdir("crash")
    pa, pb, ctx = _run_setup(cfg, True)

    class R(SidecarRunner):
        def _boundary(self, step):
            super()._boundary(step)
            if step == CRASH:
                raise Crash(step)

    with pytest.raises(Crash):
        R(ctx, pa, N, b, run_id="cm", checkpoint_every=CK, config=cfg, metad=pb).run(TOTAL)
    assert json.load(open(os.path.join(b, "state.json")))["step"] == 300
    del ctx, pa, pb
    pa, pb, ctx = _run_setup(cfg, False)
    SidecarRunner(ctx, pa, N, b, run_id="ignored", checkpoint_every=CK, config=cfg, metad=pb).run(TOTAL)
    got = _final(ctx)
    same_c = open(os.path.join(a, "colvar.dat")).read() == open(os.path.join(b, "colvar.dat")).read()
    same_k = _logs(a) == _logs(b)
    nk = {k: v.count("\n") for k, v in _logs(a).items()}
    print(f"\n  composite on MOLINK, MD crash at {CRASH} + resume: |dpos| {np.abs(ref[0] - got[0]).max():.1e}, |dvel| "
          f"{np.abs(ref[1] - got[1]).max():.1e}, colvar identical {same_c}, kernels identical {same_k}; kernels {nk}; "
          f"tables ox {min(tables['ox']):.2f}..{max(tables['ox']):.2f}, oy {min(tables['oy']):.2f}.."
          f"{max(tables['oy']):.2f} kJ/mol")
    assert np.array_equal(ref[0], got[0]) and np.array_equal(ref[1], got[1]) and same_c and same_k
    assert nk == {"ox": TOTAL // PACE, "oy": TOTAL // (2 * PACE)}
    assert all(np.ptp(t) > 1.0 for t in tables.values())

    legs = {}
    for leg in ("torch", "molink"):
        for prec in ("mixed", "double"):
            system = DoubleWell2D().create_system()
            pa = PathABias(cfg.cvs, [], system, None, readout_device="cpu", add_to_system=False)
            comps = [PathBMetaD(pa, bb, system, cuda_graphs=False, force_group=1) if leg == "torch"
                     else PathBMolink(pa, bb, system, force_group=1) for bb in cfg.biases]
            pm = PathBMulti(comps)
            c = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": prec})
            for comp in pm.components:
                comp.set_values(c, tables[comp.name])
            legs[(leg, prec)] = (pa, pm, c)
    rng = np.random.default_rng(23)
    E, F = {k: [] for k in legs}, {k: [] for k in legs}
    for _ in range(200):
        pos = np.array([[rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), rng.uniform(-0.3, 0.3)]])
        for k, (_, _, c) in legs.items():
            e, f = _eval(c, pos)
            E[k].append(e)
            F[k].append(f)
    E = {k: np.array(v) for k, v in E.items()}
    F = {k: np.array(v) for k, v in F.items()}
    ref_e, ref_f = E[("torch", "double")], F[("torch", "double")]
    noise_e = np.abs(E[("torch", "mixed")] - ref_e).max()
    noise_f = np.abs(F[("torch", "mixed")] - ref_f).max()
    floor_e, floor_f = 1e3 * EPS64 * np.abs(ref_e).max(), 1e3 * EPS64 * np.abs(ref_f).max()
    print(f"  both tables: |E| <= {np.abs(ref_e).max():.2f}, |F| <= {np.abs(ref_f).max():.1f}; TorchForce mixed vs "
          f"double: E {noise_e:.1e}, F {noise_f:.1e}")
    for prec in ("mixed", "double"):
        de = np.abs(E[("molink", prec)] - ref_e).max()
        df = np.abs(F[("molink", prec)] - ref_f).max()
        print(f"  MOLINK {prec} vs TorchForce double: E {de:.1e} (bound {3 * noise_e + floor_e:.1e}), "
              f"F {df:.1e} (bound {3 * noise_f + floor_f:.1e})")
        assert de <= 3 * noise_e + floor_e and df <= 3 * noise_f + floor_f
    # both components act: the y force is not zero where oy's table varies
    assert np.abs(ref_f[:, 0, 1]).max() > 1.0 and np.abs(ref_f[:, 0, 0]).max() > 1.0


@pytest.mark.parametrize("backend", ["torch", "molink"])
def test_job_composite(backend):
    from om_sampling.models import DoubleWell2D
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    raw = _raw()
    raw["biases"][1].update(grid_min=[-1.5], grid_max=[1.5], grid_bin=[120])   # longer run than above: y reached -1.03
    raw["run"] = {"platform": "CUDA", "precision": "mixed", "segment_steps": N, "checkpoint_every": CK,
                  "force_backend": backend, "temperature_K": 300.0, "friction_per_ps": 5.0,
                  "timestep_ps": 0.002, "seed": 20261123}
    d = _outdir(f"job_{backend}")
    Job.from_config(config_from_dict(raw), system=DoubleWell2D().create_system(), positions=[[-0.5, 0.05, 0.0]],
                    outdir=d).run(400)
    nk = {k: v.count("\n") for k, v in _logs(d).items()}
    ident = json.load(open(os.path.join(d, "identity.json")))
    print(f"\n  Job composite on {backend}: kernels {nk}; identity biases {sorted(ident['biases'])}")
    assert nk == {"ox": 400 // PACE, "oy": 400 // (2 * PACE)}
    assert sorted(ident["biases"]) == ["ox", "oy"]


def test_job_composite_multiwalker(monkeypatch):
    """Several walkers on composite, MOLINK leg (docs/design_multibias.md §3a): the api launcher, two walker processes
    (tests/api/walker_case system), OPES + MetaD components, CUDA mixed; both components deposit for both walkers at
    their own paces."""
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    api_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "api"))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src")), api_dir,
         os.environ.get("PYTHONPATH", "")]))
    monkeypatch.syspath_prepend(api_dir)        # the launcher process loads the System too
    raw = {"system_loader": "walker_case:make_system",
           "cvs": [{"name": "d", "kind": "distance", "atoms": [0, 1], "pbc": False}],
           "biases": [{"name": "o", "kind": "opes_metad", "cvs": ["d"], "sigma": [0.05], "barrier": 10.0, "pace": 10,
                       "temperature": 300.0, "grid_min": [0.0], "grid_max": [1.2], "grid_bin": [60]},
                      {"name": "m", "kind": "metad", "cvs": ["d"], "sigma": [0.05], "height": 1.0, "pace": 20,
                       "grid_min": [0.0], "grid_max": [1.2], "grid_bin": [60]}],
           "sidecar": {"method": "composite", "update_stride": 1, "walkers": 2},
           "run": {"steps": 40, "segment_steps": 10, "checkpoint_every": 1, "platform": "CUDA", "precision": "mixed",
                   "force_backend": "molink", "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.001,
                   "seed": 20261125}}
    d = _outdir("job_mw")
    rc = Job.from_config(config_from_dict(raw), outdir=d).run()
    assert rc == 0
    hills = {b: [json.loads(l) for l in open(os.path.join(d, "sidecar", f"hills_{b}.jsonl"))] for b in ("o", "m")}
    print(f"\n  MOLINK composite, 2 walkers: o kernels at {[(h['step'], h['walker']) for h in hills['o']]}, "
          f"m hills at {[(h['step'], h['walker']) for h in hills['m']]}")
    assert [(h["step"], h["walker"]) for h in hills["o"]] == [(s, k) for s in (10, 20, 30, 40) for k in (0, 1)]
    assert [(h["step"], h["walker"]) for h in hills["m"]] == [(s, k) for s in (20, 40) for k in (0, 1)]
