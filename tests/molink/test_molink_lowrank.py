"""lowrank_opes on the MOLINK leg (docs/design_lowrank_opes.md, 2026-12-09): PathBLowRankMolink (each CV a MOLINKForce
whose energy is its value, module 0.8.23 linear term, in the CustomCVForce) and PathBLowRankNative (the density in
the module kernel, module 0.8.23 lr_*) against PathBLowRank (TorchForce CVs) with
the same committed model, ala2 explicit water (PBC), CVs phi / psi (periodic basis), a cross-molecule distance and a
combine (closure on the module). Energy and forces of the bias group on the 21 G0 frames, CUDA mixed: MOLINK vs
TorchForce double within 3x TorchForce's own mixed-vs-double difference + a double rounding floor (as
test_molink_tables). Then api.Job with force_backend molink end to end and resumed.
Needs OM_ES_MOLINK_BUILD and ost_geom_bias >= 0.8.23 (OM_ES_MOLINK_MODULES or build/molink).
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
NAMES = ["phi", "psi", "dcross", "comb"]


def _setup():
    import ala2_case
    from om_sampling.sidecar.methods.lowrank_opes import LowRankOPESMethod
    from om_sampling.spec import config_from_dict
    case = ala2_case.load()
    cvs = [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}, {"name": "psi", "kind": "torsion", "atoms": "psi:1"},
           {"name": "dcross", "kind": "distance", "atoms": [8, 1408]}, {"name": "dintra", "kind": "distance", "atoms": [1, 18]},
           {"name": "comb", "kind": "combine", "args": ["dintra", "phi"], "coefficients": [1.0, 0.5],
            "offsets": [0.6, 1.0], "powers": [1, 2]}]                       # as ala2_case
    lr = {"name": "lr", "kind": "lowrank_opes", "cvs": NAMES, "barrier": 20.0, "temperature": 300.0, "pace": 10,
          "scale": [1.0, 1.0, 0.1, 0.5], "freeze_after": 10 ** 9, "frame_every": 5, "reservoir": 256, "rank": 4,
          "clusters": 2, "seed": 9}
    cfg = config_from_dict({"cvs": cvs, "biases": [lr]})
    idx = [[c.name for c in case.cvs].index(n) for n in NAMES]
    vals = case.cv_values[:, idx]
    m = LowRankOPESMethod(cfg, {})
    rng = np.random.default_rng(0)
    for k in range(200):
        s = vals[k % len(vals)] + np.array([0.05, 0.05, 0.01, 0.02]) * rng.normal(size=4)
        s[:2] = (s[:2] + np.pi) % (2 * np.pi) - np.pi
        full = [0.0] * len(cvs)                                            # the Sidecar sample is over every CV
        for i, n in enumerate(NAMES):
            full[[c["name"] for c in cvs].index(n)] = float(s[i])
        m.on_sample({"step": 10 * (k + 1), "sim_time_ps": 0.01 * k, "cv": full, "update": True,
                     "initial": False})
    target = m.prepare(2000)["lr"]
    assert target["fitted"]
    return case, cfg, m, target


def _eval(case, cfg, target, leg, precision, f32=False):
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBLowRank, PathBLowRankMolink
    system = case.make_system()
    if leg in ("molink", "native"):
        from om_sampling.runtime.molink_force import PathAMolink, PathBLowRankNative
        pa = PathAMolink.from_config(cfg, system, case.topology)
        cls = PathBLowRankMolink if leg == "molink" else PathBLowRankNative
        f = cls(pa, cfg.biases[0], system, force_group=5)
    else:
        pa = PathABias.from_config(cfg, system, case.topology, cuda_graphs=False)
        f = PathBLowRank(pa, cfg.biases[0], system, cuda_graphs=False, force_group=5)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"),
                     {"Precision": precision})
    ctx.setPeriodicBoxVectors(*(case.box * u.nanometer))
    f.set_values(ctx, target)
    E, F, S = [], [], []
    for fr in case.frames:
        ctx.setPositions((fr.astype(np.float32).astype(np.float64) if f32 else fr) * u.nanometer)
        st = ctx.getState(getEnergy=True, getForces=True, groups={5})
        E.append(st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
        F.append(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
        S.append(f.cv_values(ctx) if leg != "native" else None)
    return np.array(E), np.array(F), np.array(S)


def test_molink_leg_equals_torchforce_leg():
    case, cfg, m, target = _setup()
    et, ft, st = _eval(case, cfg, target, "torch", "double")
    etm, ftm, _ = _eval(case, cfg, target, "torch", "mixed")
    em, fm, sm = _eval(case, cfg, target, "molink", "mixed")
    floor = m.kbt * m.pref * np.log(m.eps)
    v_side = np.array([m.bias_and_derivatives(s)[0] for s in st])
    de_ref, df_ref = np.abs(etm - et).max(), np.abs(ftm - ft).max()
    de, df = np.abs(em - et).max(), np.abs(fm - ft).max()
    ds = np.abs(sm - st).max()
    print(f"\n  V on 21 frames in [{et.min():.2f}, {et.max():.2f}] (eps floor {floor:.2f}); Sidecar vs MD(double) "
          f"{np.abs(v_side - et).max():.2e} (all), {np.abs(v_side - et)[et > floor + 5].max():.2e} "
          f"(V > floor + 5, {int((et > floor + 5).sum())} frames)\n  CV values MOLINK vs TorchForce double: max {ds:.2e}"
          f"\n  E: MOLINK mixed vs TF double {de:.2e}, TF mixed vs TF double {de_ref:.2e}"
          f"\n  F: MOLINK mixed vs TF double {df:.2e}, TF mixed vs TF double {df_ref:.2e} (max |F| {np.abs(ft).max():.1f})")
    assert et.max() > floor + 5.0
    assert de <= 3 * de_ref + 1e3 * EPS64 * np.abs(et).max()
    assert df <= 3 * df_ref + 1e3 * EPS64 * np.abs(ft).max()


def test_api_molink_end_to_end_and_resume():
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    lr = {"name": "lr", "kind": "lowrank_opes", "cvs": ["phi", "psi"], "barrier": 20.0, "temperature": 300.0,
          "pace": 20, "scale": [1.0, 1.0], "freeze_after": 10 ** 9, "frame_every": 5, "reservoir": 128, "rank": 4,
          "clusters": 1, "seed": 4}
    raw = {"system": {"loader": "ala2"},
           "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}, {"name": "psi", "kind": "torsion", "atoms": "psi:1"}],
           "biases": [lr], "sidecar": {"method": "lowrank_opes"},
           "run": {"steps": 1000, "segment_steps": 20, "checkpoint_every": 10, "platform": "CUDA",
                   "force_backend": "molink", "temperature_K": 300.0, "friction_per_ps": 1.0, "timestep_ps": 0.002,
                   "seed": 20261209}}
    d = os.path.join(OUT, "molink_lowrank_api")
    shutil.rmtree(d, ignore_errors=True)
    Job.from_config(config_from_dict(raw), outdir=d).run()
    vers = [json.loads(l) for l in open(os.path.join(d, "bias_versions.jsonl"))]
    assert len(vers) > 5
    Job.from_config(config_from_dict(raw), outdir=d).run(1400)
    assert json.load(open(os.path.join(d, "state.json")))["step"] == 1400
    print(f"\n  api molink: 1000 steps, {len(vers)} versions; resumed to 1400")


def test_native_leg_equals_sidecar():
    """PathBLowRankNative (the density in the module kernel, no tables). The module always reads float positions
    (whatever the Context precision), so its CVs carry float rounding. (1) Frames rounded to float32, Context double:
    native E == the Sidecar's direct V at the TorchForce-double CV values of the same positions, which isolates the
    kernel's formula. (2) Original frames, CUDA mixed: native E vs Sidecar within 3x TorchForce's own mixed-vs-double
    difference + a double floor, on every frame including those at the eps floor; forces vs the TorchForce leg on the
    frames inside the sampled region (V > floor + 5, where the TorchForce leg's tables equal the Sidecar to ~1e-7)."""
    case, cfg, m, target = _setup()
    floor = m.kbt * m.pref * np.log(m.eps)
    e32, _, s32 = _eval(case, cfg, target, "torch", "double", f32=True)
    en32, _, _ = _eval(case, cfg, target, "native", "double", f32=True)
    v32 = np.array([m.bias_and_derivatives(x)[0] for x in s32])
    et, ft, st = _eval(case, cfg, target, "torch", "double")
    etm, ftm, _ = _eval(case, cfg, target, "torch", "mixed")
    enm, fnm, _ = _eval(case, cfg, target, "native", "mixed")
    v_side = np.array([m.bias_and_derivatives(x)[0] for x in st])
    inside = et > floor + 5
    de_ref, df_ref = np.abs(etm - et).max(), np.abs(ftm - ft)[inside].max()
    print(f"\n  float32 frames, double: native vs Sidecar {np.abs(en32 - v32).max():.2e} (all 21 frames; "
          f"V in [{v32.min():.2f}, {v32.max():.2f}])"
          f"\n  mixed: native vs Sidecar {np.abs(enm - v_side).max():.2e} (TF mixed vs double {de_ref:.2e})"
          f"\n  F inside ({int(inside.sum())} frames): native mixed vs TF double {np.abs(fnm - ft)[inside].max():.2e} "
          f"(TF mixed vs double {df_ref:.2e})")
    assert np.abs(en32 - v32).max() <= 1e3 * EPS64 * np.abs(v32).max()
    assert np.abs(enm - v_side).max() <= 3 * de_ref + 1e3 * EPS64 * np.abs(v_side).max()
    assert np.abs(fnm - ft)[inside].max() <= 3 * df_ref + 1e3 * EPS64 * np.abs(ft).max()


def test_subspace_mode_legs_equal_sidecar():
    """Subspace mode (design 子空间模式, module 0.8.24 lr_dz): 8 heavy-atom distances of ala2 as readouts, subspace 2,
    model fitted by the Sidecar on the G0 frames' readouts. Native leg vs the Sidecar's direct V on float32-rounded
    frames (double Context: the kernel's formula; rounding level); TorchForce leg (tabulated factors) vs the Sidecar on
    the frames inside the sampled region (V > floor + 5); native mixed forces vs TorchForce double there, within 3x
    TorchForce's own mixed-vs-double difference + a double floor."""
    import ala2_case
    from om_sampling.cv.reference import evaluate
    from om_sampling.cv.selection import resolve
    from om_sampling.sidecar.methods.lowrank_opes import LowRankOPESMethod
    from om_sampling.spec import config_from_dict
    case = ala2_case.load()
    heavy = [1, 4, 8, 10, 14, 16, 18]
    pairs = [(1, 8), (1, 14), (1, 18), (4, 14), (4, 16), (8, 16), (10, 18), (4, 18)]
    cvs = [{"name": f"r{a}x{b}", "kind": "distance", "atoms": [a, b]} for a, b in pairs]
    lr = {"name": "lr", "kind": "lowrank_opes", "cvs": [c["name"] for c in cvs], "barrier": 20.0, "temperature": 300.0,
          "pace": 10, "scale": 0.1, "freeze_after": 10 ** 9, "frame_every": 5, "reservoir": 256, "rank": 4,
          "clusters": 2, "seed": 9, "subspace": 2}
    cfg = config_from_dict({"cvs": cvs, "biases": [lr]})
    rcvs = resolve(cfg.cvs, case.topology, case.frames.shape[1])
    vals = np.array([list(evaluate(rcvs, f, case.box, case.masses).values()) for f in case.frames])
    m = LowRankOPESMethod(cfg, {})
    rng = np.random.default_rng(0)
    for k in range(200):
        s = vals[k % len(vals)] + 0.005 * rng.normal(size=len(pairs))
        m.on_sample({"step": 10 * (k + 1), "sim_time_ps": 0.01 * k, "cv": [float(x) for x in s], "update": True,
                     "initial": False})
    target = m.prepare(2000)["lr"]
    assert target["fitted"] and np.asarray(target["Q"]).shape == (2, len(pairs), 2)
    floor = m.kbt * m.pref * np.log(m.eps)
    e32, _, s32 = _eval(case, cfg, target, "torch", "double", f32=True)
    en32, _, _ = _eval(case, cfg, target, "native", "double", f32=True)
    v32 = np.array([m.bias_and_derivatives(x)[0] for x in s32])
    et, ft, st = _eval(case, cfg, target, "torch", "double")
    etm, ftm, _ = _eval(case, cfg, target, "torch", "mixed")
    enm, fnm, _ = _eval(case, cfg, target, "native", "mixed")
    v_side = np.array([m.bias_and_derivatives(x)[0] for x in st])
    inside = et > floor + 5
    df_ref = np.abs(ftm - ft)[inside].max()
    print(f"\n  subspace 2 of 8 readouts: V in [{v32.min():.2f}, {v32.max():.2f}], {int(inside.sum())} frames inside"
          f"\n  float32 frames, double: native vs Sidecar {np.abs(en32 - v32).max():.2e}"
          f"\n  TorchForce (tables) vs Sidecar inside: {np.abs(et - v_side)[inside].max():.2e}"
          f"\n  F inside: native mixed vs TF double {np.abs(fnm - ft)[inside].max():.2e} (TF mixed vs double {df_ref:.2e})")
    assert inside.sum() > 0
    assert np.abs(en32 - v32).max() <= 1e3 * EPS64 * np.abs(v32).max()
    assert np.abs(fnm - ft)[inside].max() <= 3 * df_ref + 1e3 * EPS64 * np.abs(ft).max()
