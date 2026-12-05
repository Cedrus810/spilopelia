"""Module 0.8.21 (docs/design_gpu_spline.md, user "走起" 2026-11-27): 2D non-periodic PathBMolink tables fitted on the
device (table_fit 1; only node values uploaded).

  1. ost_spline2d_gpu (the module's device fit) equals ost_spline2d_mt (host, 1 and 4 threads) bit for bit on small
     shapes and several kinds of values (the PTP1B shapes and real 50 ns OPES tables: experiments/2026-11-27_gpu_spline
     v1_coeffs.txt);
  2. table_fit_on: which tables are fitted on the device; OM_ES_TABLE_FIT;
  3. create errors of the new keys;
  4. PathBMolink: device and host fit give bitwise the same energy / forces, before and after set_values, and a second
     set_values with the Context parameter restored to an older value (as loadCheckpoint does) still refits.
Needs OM_ES_MOLINK_BUILD and build/molink lib{ost_geom_bias,ost_spline_host}.so (0.8.21).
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


def _libs():
    from om_sampling.runtime.molink_force import module_library
    g = ctypes.CDLL(module_library("ost_geom_bias"))
    g.ost_spline2d_gpu.argtypes = [ctypes.c_int, ctypes.c_int, D, D, D, ctypes.c_int, D]
    h = ctypes.CDLL(module_library("ost_spline_host"))
    h.ost_spline2d_mt.argtypes = [ctypes.c_int, ctypes.c_int, D, D, D, ctypes.c_int, D, ctypes.c_int]
    return g, h


# ---------------------------------------------------------------- 1. coefficients bit for bit
@pytest.mark.parametrize("shape,lims", [((3, 3), (0.0, 1.0, 0.0, 1.0)), ((61, 51), (-1.0, 2.0, 0.5, 3.0)),
                                        ((5, 200), (0.1, 0.2, -7.0, 9.0)), ((120, 37), (0.0, 1.6, -1.1, 1.1))])
def test_device_fit_bitwise(shape, lims):
    g, h = _libs()
    ptr = lambda a: a.ctypes.data_as(D)
    nx, ny = shape
    x, y = np.linspace(lims[0], lims[1], nx), np.linspace(lims[2], lims[3], ny)
    rng = np.random.default_rng(nx * ny)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    smooth = -2.5 * np.log(1e-6 + sum(np.exp(-0.5 * ((xx - rng.uniform(lims[0], lims[1])) ** 2 / 0.01 +
                                                   (yy - rng.uniform(lims[2], lims[3])) ** 2 / 0.02)) for _ in range(20)))
    for v in (rng.normal(size=nx * ny) * 100, np.zeros(nx * ny), smooth.ravel()):
        v = np.ascontiguousarray(v)
        c_gpu = np.zeros(16 * (nx - 1) * (ny - 1))
        assert g.ost_spline2d_gpu(nx, ny, ptr(x), ptr(y), ptr(v), 0, ptr(c_gpu)) == 0
        for th in (1, 4):
            c = np.zeros_like(c_gpu)
            assert h.ost_spline2d_mt(nx, ny, ptr(x), ptr(y), ptr(v), 0, ptr(c), th) == 0
            assert np.array_equal(c.view(np.uint64), c_gpu.view(np.uint64))
    assert g.ost_spline2d_gpu(nx, ny, ptr(x), ptr(y), ptr(np.zeros(nx * ny)), 1, ptr(np.zeros(16 * (nx - 1) * (ny - 1)))) == -3


# ---------------------------------------------------------------- 2. which tables
def test_table_fit_on(monkeypatch):
    from om_sampling.runtime.molink_force import table_fit_on
    monkeypatch.delenv("OM_ES_TABLE_FIT", raising=False)
    assert table_fit_on((20, 18), [False, False])
    assert not table_fit_on((20, 18), [True, True])          # periodic 2D: host (OpenMM's end check)
    assert not table_fit_on((40,), [False])                  # 1D / 3D: host
    assert not table_fit_on((10, 9, 8), [False, False, False])
    monkeypatch.setenv("OM_ES_TABLE_FIT", "host")
    assert not table_fit_on((20, 18), [False, False])
    monkeypatch.setenv("OM_ES_TABLE_FIT", "gpu")
    with pytest.raises(ValueError, match="OM_ES_TABLE_FIT"):
        table_fit_on((20, 18), [False, False])


# ---------------------------------------------------------------- 3. create errors
NX, NY = 6, 5
GOOD = {"cv_kind": [0, 0], "cv_atoms": [0, 1, -1, -1, 1, 2, -1, -1], "cv_pbc": [0, 0],
        "table_cv": [0, 1], "table_n": [NX, NY], "table_min": [0.0, 0.5], "table_max": [2.0, 3.0],
        "table_periodic": [0], "table_lo": [0.0, 0.5], "table_hi": [2.0, 3.0],
        "table_fit": [1], "table_seq": [0],
        "table_x": [float(v) for v in np.linspace(0.0, 2.0, NX)] + [float(v) for v in np.linspace(0.5, 3.0, NY)]}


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
    s.addForce(f)
    # Reference platform, as test_molink_pairs._module_context (a failed CUDA create leaks its CUDA context)
    return mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))


@pytest.mark.parametrize("change,reason", [
    ({"table_fit": [2]}, "table_fit must hold one flag"),
    ({"table_periodic": [1]}, "table_fit 1 needs a non-periodic table"),
    ({"table_seq": [1]}, "table_fit 1 needs table_seq"),
    ({"table_seq": []}, "table_fit 1 needs table_seq"),
    ({"table_x": GOOD["table_x"][:-1]}, "table_x: the nodes of both axes"),
    ({"table_x": [0.1] + GOOD["table_x"][1:]}, "table_x must start at table_min"),
    ({"table_x": GOOD["table_x"][:2] + [GOOD["table_x"][1]] + GOOD["table_x"][3:]}, "table_x must increase"),
    ({"table_fit": [0]}, "table_seq / table_x are only used with table_fit 1"),
])
def test_create_errors(change, reason):
    _create(GOOD, NX * NY)
    with pytest.raises(Exception, match=reason):
        _create(dict(GOOD, **change), NX * NY)


def test_create_error_1d():
    cfg = dict(GOOD, table_cv=[0], table_n=[NX], table_min=[0.0], table_max=[2.0], table_lo=[0.0], table_hi=[2.0],
               table_x=GOOD["table_x"][:NX])
    with pytest.raises(Exception, match="table_fit 1 needs a 2D table"):
        _create(cfg, NX)


# ---------------------------------------------------------------- 4. PathBMolink device vs host
def _path_b(monkeypatch, mode):
    from om_sampling.runtime.molink_force import PathAMolink, PathBMolink
    from om_sampling.spec import config_from_dict
    monkeypatch.setenv("OM_ES_TABLE_FIT", mode)
    monkeypatch.setenv("OM_ES_OPES_TABLE", "cpu")   # 0.8.22: this test feeds host tables (plan B off)
    cvs = [{"name": "d01", "kind": "distance", "atoms": [0, 1]}, {"name": "px", "kind": "position", "atoms": [2],
                                                                    "component": "x"}]
    b = {"name": "op", "kind": "opes_metad", "cvs": ["d01", "px"], "sigma": [0.1, 0.1], "pace": 50, "barrier": 20.0,
         "temperature": 300.0, "grid_min": [0.2, -1.0], "grid_max": [2.2, 2.0], "grid_bin": [40, 30]}
    cfg = config_from_dict({"cvs": cvs, "biases": [b]})
    s = mm.System()
    for _ in range(3):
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


def test_path_b_device_equals_host(monkeypatch):
    rng = np.random.default_rng(1127)
    pos = [np.array([[0.0, 0.0, 0.0], [0.6 + 0.1 * k, 0.3, -0.2], [0.4 - 0.2 * k, 1.0, 0.5]]) for k in range(4)]
    n = 41 * 31
    tables = [rng.normal(size=n) * 10, rng.normal(size=n), np.linspace(-5, 5, n)]
    res = {}
    for mode in ("host", "device"):
        pb, ctx = _path_b(monkeypatch, mode)
        assert pb.table_fit == (mode == "device")
        out = []
        for j, t in enumerate(tables):
            if j == 2 and mode == "device":
                # as loadCheckpoint: the version parameter goes back to an older value; the next commit must still
                # move it to a value the module has not fitted at
                ctx.setParameter(pb.table_seq_name, 1.0)
            pb.set_values(ctx, t.tolist())
            out += [_eval(ctx, p) for p in pos]
        res[mode] = out
        del ctx
    for (eh, fh), (ed, fd) in zip(res["host"], res["device"]):
        assert np.float64(eh).view(np.uint64) == np.float64(ed).view(np.uint64)
        assert np.array_equal(fh.view(np.uint64), fd.view(np.uint64))
    assert len({e for e, _ in res["device"][::4]}) == 3      # the three tables really differ
