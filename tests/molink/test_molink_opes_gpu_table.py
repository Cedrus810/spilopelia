"""Module 0.8.22 / plan B (docs/design_opes_gpu_table.md, user "可" 2026-11-27): a 2D non-periodic OPES table computed on
the GPU from the Sidecar's kernels.

  1. ost_opes_table_gpu vs OPESMethod.grid_values (the host table) after real depositions on a synthetic 2D walk: the
     relative error of the probability (exp(V / (kT prefactor))) within 64 eps (the real 50 ns PTP1B states:
     experiments/2026-11-27_gpu_spline/b_table_check_181.txt, worst 1.2e-14);
  2. which tables switch (opes_gpu_table_on / OM_ES_OPES_TABLE) and the Sidecar's kernel payload;
  3. module create errors of the new keys;
  4. PathBMolink: kernels in, energy / forces as the host-table path within rounding (forces of a double Context), the
     zero table before the first commit, a payload of the wrong kind refused, the capacity limit (D2).
Needs OM_ES_MOLINK_BUILD and build/molink lib{ost_geom_bias,ost_spline_host,ost_opes_host}.so (0.8.22).
"""
import ctypes
import json
import os

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]
D = ctypes.POINTER(ctypes.c_double)
CVS = [{"name": "d01", "kind": "distance", "atoms": [0, 1]},
       {"name": "px", "kind": "position", "atoms": [2], "component": "x"},
       {"name": "t", "kind": "torsion", "atoms": [0, 1, 2, 3]}]
BIAS = {"name": "op", "kind": "opes_metad", "cvs": ["d01", "px"], "sigma": [0.08, 0.1], "pace": 50, "barrier": 20.0,
        "temperature": 300.0, "grid_min": [0.2, -1.0], "grid_max": [2.2, 2.0], "grid_bin": [80, 60]}


def _cfg(bias=None, backend="molink"):
    from om_sampling.spec import config_from_dict
    return config_from_dict({"cvs": CVS, "biases": [dict(bias or BIAS)], "run": {"force_backend": backend}})


def _walk(m, n, seed=1127):
    rng = np.random.default_rng(seed)
    x = np.array([1.0, 0.5])
    for k in range(n):
        x = np.clip(x + rng.normal(0, 0.12, 2), [0.3, -0.9], [2.1, 1.9])
        m.on_sample({"step": 50 * (k + 1), "sim_time_ps": 0.1 * (k + 1), "cv": [float(x[0]), float(x[1]), 0.0],
                     "update": True, "initial": False})


# ---------------------------------------------------------------- 1. table vs grid_values
def test_gpu_table_vs_host(monkeypatch):
    from om_sampling.runtime.molink_force import module_library
    from om_sampling.sidecar.methods.opes import OPESMethod
    monkeypatch.setenv("OM_ES_OPES_TABLE", "cpu")          # the host table as reference
    m = OPESMethod(_cfg(), {})
    lib = ctypes.CDLL(module_library("ost_geom_bias"))
    lib.ost_opes_table_gpu.argtypes = [ctypes.c_int, ctypes.c_int, D, D, D, ctypes.c_int] + [ctypes.c_double] * 6 + [D]
    g = m.grid
    x = np.concatenate([np.asarray(g.axes[0], float), np.asarray(g.axes[1], float)])
    dx = np.array([float(g.dx[0]), float(g.dx[1])])
    worst, checks = 0.0, 0
    for round_ in range(6):
        _walk(m, 40, seed=round_)
        cpu = np.asarray(m.grid_values(), float)
        K = np.ascontiguousarray(m._K, float)
        out = np.zeros(cpu.size)
        assert lib.ost_opes_table_gpu(int(g.nbin[0]), int(g.nbin[1]), x.ctypes.data_as(D), dx.ctypes.data_as(D),
                                      K.ctypes.data_as(D), len(K), m.zed, m.kdenorm, m.kbt * m.prefactor, m.epsilon,
                                      m.cutoff2, m.val_at_cutoff, out.ctypes.data_as(D)) == 0
        rel = float(np.max(np.abs(np.expm1((out - cpu) / (m.kbt * m.prefactor)))))
        worst, checks = max(worst, rel), checks + 1
    print(f"\n  {checks} tables, {len(m.kernels)} kernels at the end: max relative error of the probability {worst:.2e} "
          f"(64 eps = {64 * np.finfo(float).eps:.2e})")
    assert worst <= 64 * np.finfo(float).eps


# ---------------------------------------------------------------- 2. switch and payload
def test_switch_and_payload(monkeypatch):
    from om_sampling.sidecar.methods.opes import OPESMethod, opes_gpu_table_on
    monkeypatch.delenv("OM_ES_OPES_TABLE", raising=False)
    monkeypatch.delenv("OM_ES_TABLE_FIT", raising=False)
    cfg = _cfg()
    assert opes_gpu_table_on(cfg, cfg.biases[0])
    assert not opes_gpu_table_on(_cfg(backend="torch"), cfg.biases[0])               # TorchForce leg: host table
    per = dict(BIAS, cvs=["d01", "t"], grid_min=[0.2, "-pi"], grid_max=[2.2, "pi"])
    assert not opes_gpu_table_on(_cfg(per), _cfg(per).biases[0])                       # periodic axis
    one = dict(BIAS, cvs=["d01"], sigma=[0.08], grid_min=[0.2], grid_max=[2.2], grid_bin=[80])
    assert not opes_gpu_table_on(_cfg(one), _cfg(one).biases[0])                       # 1D
    monkeypatch.setenv("OM_ES_TABLE_FIT", "host")
    assert not opes_gpu_table_on(cfg, cfg.biases[0])
    monkeypatch.setenv("OM_ES_TABLE_FIT", "device")
    monkeypatch.setenv("OM_ES_OPES_TABLE", "cpu")
    assert not opes_gpu_table_on(cfg, cfg.biases[0])
    monkeypatch.setenv("OM_ES_OPES_TABLE", "gpu")
    m = OPESMethod(cfg, {})
    _walk(m, 30)
    t = m.prepare(1500)["op"]
    assert set(t) == {"kernels", "zed", "kdenorm"} and t["kernels"].shape == (len(m.kernels), 5)
    assert np.array_equal(t["kernels"], np.array([[k[0], *k[1], *k[2]] for k in m.kernels]))
    s = m.summary({"op": t})
    assert s["gpu_table"] and s["table_points"] is None
    monkeypatch.setenv("OM_ES_OPES_TABLE", "nope")
    with pytest.raises(ValueError, match="OM_ES_OPES_TABLE"):
        opes_gpu_table_on(cfg, cfg.biases[0])


# ---------------------------------------------------------------- 3. create errors
NX, NY, CAP = 6, 5, 4
X = [float(v) for v in np.linspace(0.0, 2.0, NX)] + [float(v) for v in np.linspace(0.5, 3.0, NY)]
GOOD = {"cv_kind": [0, 0], "cv_atoms": [0, 1, -1, -1, 1, 2, -1, -1], "cv_pbc": [0, 0],
        "table_cv": [0, 1], "table_n": [NX, NY], "table_min": [0.0, 0.5], "table_max": [2.0, 3.0],
        "table_periodic": [0], "table_lo": [0.0, 0.5], "table_hi": [2.0, 3.0], "table_fit": [1], "table_seq": [0],
        "table_x": X, "table_src": [1], "opes_scale": [2.4], "opes_eps": [1e-4], "opes_cut2": [25.0],
        "opes_vac": [1e-5], "opes_cap": [CAP], "opes_n": [1], "opes_x": X, "opes_dx": [0.4, 0.625]}


def _create(config, n_table):
    from om_sampling.runtime.molink_force import module_library, molinkforce
    s = mm.System()
    for _ in range(3):
        s.addParticle(12.0)
    f = molinkforce().MOLINKForce("abi.module")
    f.setModuleLibrary(module_library("ost_geom_bias"))
    f.setModuleConfig(json.dumps(config))
    t = f.addTable("bias", [n_table])
    f.setTableValues(t, [0.0] * n_table)
    f.addGlobalParameter("seq", 0.0)
    f.addGlobalParameter("n", -1.0)
    s.addForce(f)
    return mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))


@pytest.mark.parametrize("change,reason", [
    ({"table_src": [2]}, "table_src must hold one flag"),
    ({"table_fit": [0], "table_seq": [], "table_x": []}, "table_src 1 needs table_fit 1"),
    ({"opes_eps": []}, "one value each of opes_scale"),
    ({"opes_x": X[:-1]}, "opes_x"),
    ({"opes_dx": [0.4]}, "opes_dx"),
    ({"opes_cap": [0]}, "opes_cap must be an integer >= 1"),
    ({"opes_n": [2]}, "opes_n must index"),
])
def test_create_errors(change, reason):
    _create(GOOD, 3 + 5 * CAP)
    with pytest.raises(Exception, match=reason):
        _create(dict(GOOD, **change), 3 + 5 * CAP)


# ---------------------------------------------------------------- 4. PathBMolink
def _path_b(monkeypatch, mode, cap=None):
    from om_sampling.runtime.molink_force import PathAMolink, PathBMolink
    monkeypatch.setenv("OM_ES_OPES_TABLE", mode)
    if cap is not None:
        monkeypatch.setenv("OM_ES_OPES_KERNEL_CAP", str(cap))
    cfg = _cfg()
    s = mm.System()
    for _ in range(4):
        s.addParticle(12.0)
    pa = PathAMolink(cfg.cvs, [], s, None, readout_device="cpu")
    pb = PathBMolink(pa, cfg.biases[0], s, force_group=1)
    ctx = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "double"})
    return pb, ctx


def _eval(ctx, pos):
    ctx.setPositions(pos * u.nanometer)
    st = ctx.getState(getEnergy=True, getForces=True, groups={1})
    return (st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
            np.asarray(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)))


def test_path_b_kernels_vs_host_table(monkeypatch):
    from om_sampling.sidecar.methods.opes import OPESMethod
    monkeypatch.setenv("OM_ES_OPES_TABLE", "cpu")
    m = OPESMethod(_cfg(), {})
    pos = [np.array([[0.0, 0.0, 0.0], [0.6 + 0.15 * k, 0.3, -0.2], [0.4 - 0.2 * k, 1.0, 0.5], [1.0, 1.0, 1.0]])
           for k in range(4)]
    res = {"cpu": [], "gpu": []}
    pbs = {}
    for mode in ("cpu", "gpu"):
        pbs[mode] = _path_b(monkeypatch, mode)
    assert pbs["gpu"][0].opes_gpu and not pbs["cpu"][0].opes_gpu
    for mode in ("cpu", "gpu"):                                    # before the first commit: the zero table
        res[mode].append([_eval(pbs[mode][1], p) for p in pos])
    for r in range(3):
        _walk(m, 25, seed=10 + r)
        tab = np.asarray(m.grid_values(), float)
        pbs["cpu"][0].set_values(pbs["cpu"][1], tab)
        pbs["gpu"][0].set_values(pbs["gpu"][1], {"kernels": np.array(m._K), "zed": m.zed, "kdenorm": m.kdenorm})
        for mode in ("cpu", "gpu"):
            res[mode].append([_eval(pbs[mode][1], p) for p in pos])
    worst_e, worst_f = 0.0, 0.0
    for a, b in zip(res["cpu"], res["gpu"]):
        for (ea, fa), (eb, fb) in zip(a, b):
            worst_e = max(worst_e, abs(ea - eb) / max(1.0, abs(ea)))
            worst_f = max(worst_f, float(np.max(np.abs(fa - fb))) / max(1.0, float(np.max(np.abs(fa)))))
    print(f"\n  {len(m.kernels)} kernels: max rel |dE| {worst_e:.1e}, max rel |dF| {worst_f:.1e}")
    assert res["cpu"][0][0][0] == 0.0 and res["gpu"][0][0][0] == 0.0     # zero table before the first commit
    assert worst_e <= 1e-12 and worst_f <= 1e-10    # the table differs at ~1e-14 (test 1); the spline can amplify it
    with pytest.raises(ValueError, match="expects the Sidecar's kernels"):
        pbs["gpu"][0].set_values(pbs["gpu"][1], tab)
    with pytest.raises(ValueError, match="computed on the host"):
        pbs["cpu"][0].set_values(pbs["cpu"][1], {"kernels": np.array(m._K), "zed": m.zed, "kdenorm": m.kdenorm})


def test_capacity(monkeypatch):
    from om_sampling.sidecar.methods.opes import OPESMethod
    pb, ctx = _path_b(monkeypatch, "gpu", cap=5)
    m = OPESMethod(_cfg(), {})
    _walk(m, 40)
    assert len(m.kernels) > 5
    with pytest.raises(ValueError, match="exceed the GPU table capacity 5"):
        pb.set_values(ctx, {"kernels": np.array(m._K), "zed": m.zed, "kdenorm": m.kdenorm})
