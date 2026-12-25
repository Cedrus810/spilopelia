"""opes_kernels / kernel_table on the native path (2026-12-22, plan 12-16 tickets T130-T133), ala2 explicit water,
distances between solute heavy atoms: the module against the independent reference (kernel_replay), a 6-D Job straight
from a config, its resume, the frozen table as a static bias, and runtime.check. Needs OM_ES_MOLINK_BUILD and
ost_geom_bias >= 0.8.26 (OM_ES_MOLINK_MODULES)."""
import json
import os
import shutil

import numpy as np
import pytest
import yaml

from conftest import EPS64, OUT

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]
PAIRS = [(1, 8), (1, 14), (4, 14), (4, 16), (8, 16), (10, 18), (5, 15), (6, 18)]
NAMES = [f"r{a}x{b}" for a, b in PAIRS]
CVS = [{"name": n, "kind": "distance", "atoms": [a, b]} for n, (a, b) in zip(NAMES, PAIRS)]


def _table(d, n_in, n, centre, seed=0):
    """n kernels around y(centre); d < n_in: a projection with orthonormal rows / 0.05 nm."""
    from om_sampling.bias.kernel_table import KernelTable
    rng = np.random.default_rng(seed)
    if d < n_in:
        A = np.linalg.qr(rng.normal(size=(n_in, d)))[0].T / 0.05
        b, s = -A @ centre, 1.0
    else:
        A = b = None
        s = 0.05
    y0 = np.zeros(d) if A is not None else centre
    return KernelTable(cvs=tuple(NAMES[:n_in]), units=("nm",) * n_in, centers=y0 + s * rng.normal(0, 0.5, (n, d)),
                       sigma=s * rng.uniform(0.4, 0.9, (n, d)), logw=rng.normal(size=n) - np.log(max(n, 1)), log_z=-1.0,
                       log_eps=-6.0, pref=18.0, A=A, b=b)


@pytest.mark.parametrize("d,n_in", [(6, 6), (8, 8), (7, 8), (3, 8)])
def test_replay_native_vs_reference(tmp_path, d, n_in):
    import ala2_case
    from om_sampling.runtime.kernel_replay import replay
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec import config_from_dict
    case = ala2_case.load()
    cfg = config_from_dict({"cvs": CVS, "biases": [{"name": "kt", "kind": "kernel_table", "cvs": NAMES[:n_in],
                                                    "file": "t.npz", "capacity": 1024}]})
    system = case.make_system()
    pa = PathABias(cfg.cvs, [], system, case.topology, cuda_graphs=False, readout_device="cpu", add_to_system=False)
    r0 = pa.evaluate_cvs(case.frames[0], case.box)[:n_in]
    for n in (0, 20, 1024):                              # empty, small, full
        rows = replay(system, case.topology, cfg.cvs, cfg.biases[0], _table(d, n_in, n, r0), case.frames, case.box)
        de = max(x["energy_diff"] for x in rows)
        fm, df = max(x["force_max"] for x in rows), max(x["force_diff_max"] for x in rows)
        up = [x["above_floor_kJmol"] for x in rows]
        print(f"\n  d {d} of {n_in}, {n} kernels: |dE| max {de:.2e}, |dF| max {df:.2e} of {fm:.3g}, above the floor "
              f"{min(up):.2e} .. {max(up):.3g} kJ/mol")
        assert de <= 1e4 * EPS64 * 18.0 * 6.0            # double on both sides, the same float32 positions
        if n == 0:
            assert fm == 0.0 and df == 0.0
        else:                                            # forces come back in float32; a few operations on them
            assert max(up) > 1.0 and df <= 8 * np.finfo(np.float32).eps * fm


def _raw(biases, sidecar=None, steps=600, **run):
    r = {"system": {"loader": "ala2"}, "cvs": CVS, "biases": biases,
         "run": {"steps": steps, "segment_steps": 20, "checkpoint_every": 10, "platform": "CUDA", "temperature_K": 300.0,
                 "friction_per_ps": 1.0, "timestep_ps": 0.002, "seed": 20261222, "force_backend": "molink", **run}}
    return dict(r, sidecar=sidecar) if sidecar else r


def _opes(n_in, d, **over):
    b = {"name": "k", "kind": "opes_kernels", "cvs": NAMES[:n_in], "sigma": 0.02, "barrier": 15.0, "pace": 20,
         "temperature": 300.0, "capacity": 256}
    if d < n_in:
        b.update(projection=(np.linalg.qr(np.random.default_rng(5).normal(size=(n_in, d)))[0].T / 0.05).tolist(), sigma=0.4)
    return dict(b, **over)


@pytest.mark.parametrize("n_in,d,cap", [(6, 6, 256), (8, 7, 16)])
def test_job_online_resume_freeze(n_in, d, cap):
    from om_sampling.analysis.opes_dg import final_bias, load_method, read_colvar
    from om_sampling.analysis.opes_export import export_kernels
    from om_sampling.bias.kernel_table import KernelTable
    from om_sampling.runtime.api import Job
    from om_sampling.sidecar.methods import make_method
    from om_sampling.spec import config_from_dict
    root = os.path.join(OUT, f"kernel_biases_{n_in}_{d}")
    shutil.rmtree(root, ignore_errors=True)
    run = os.path.join(root, "online")
    raw = _raw([_opes(n_in, d, capacity=cap)], {"method": "opes_kernels"})
    Job.from_config(config_from_dict(raw), outdir=run).run()
    Job.from_config(config_from_dict(raw), outdir=run).run(1000)                      # resume
    (m,), cfg, st = load_method(run)
    names, data = read_colvar(os.path.join(run, "colvar.dat"))
    steps = data[:, names.index("step")] if "step" in names else None
    x = data[:, [names.index(n) for n in NAMES]]
    # one pass over the recorded samples in a fresh method = the state of the interrupted and resumed run
    ref = make_method("opes_kernels", cfg, {})
    for k in range(1, len(x)):
        ref.on_sample({"step": 20 * k, "sim_time_ps": 0.04 * k, "cv": x[k].tolist(), "update": True, "initial": False})
    print(f"\n  {n_in} CVs, d {d}: {len(x)} rows, kernels {len(m.kernels)}, forced merges {m.forced}, "
          f"max |state - replay| {np.abs(m._K - ref._K).max():.2e}, zed {m.zed:.3e} / {ref.zed:.3e}")
    assert st["step"] == 1000 and steps[-1] == 1000 and m.counter == ref.counter == len(x)
    assert np.allclose(m._K, ref._K, rtol=1e-9, atol=0) and m.zed == pytest.approx(ref.zed, rel=1e-9)
    assert (m.forced > 0) == (cap == 16)
    vers = [json.loads(line) for line in open(os.path.join(run, "bias_versions.jsonl"))]
    print("  last version:", json.dumps(vers[-1])[:400])
    # frozen: the same function as a static bias, straight from a config, no Sidecar
    frozen = export_kernels(m, cfg, os.path.join(root, "t.npz"))
    t = KernelTable.load(frozen["file"])
    assert np.allclose(final_bias(m, x[:, :n_in]), t.energy(x[:, :n_in])[0], rtol=0, atol=1e-9)
    stat = os.path.join(root, "frozen")
    raw2 = _raw([frozen], steps=200)
    Job.from_config(config_from_dict(raw2), outdir=stat).run()
    Job.from_config(config_from_dict(raw2), outdir=stat).run(400)
    assert json.load(open(os.path.join(stat, "state.json")))["step"] == 400
    import dataclasses
    dataclasses.replace(t, pref=2 * t.pref).save(frozen["file"])
    with pytest.raises(ValueError, match="pref"):
        Job.from_config(config_from_dict(raw2), outdir=stat).run(600)
    if d < n_in:                                         # another projection on resume: refused by the identity
        raw3 = json.loads(json.dumps(raw))
        raw3["biases"][0]["projection"][0][0] += 1.0
        with pytest.raises(Exception, match="projection|identity"):
            Job.from_config(config_from_dict(raw3), outdir=run).run(1200)


def test_check_reports(tmp_path, monkeypatch):
    from om_sampling.runtime.check import run
    old = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "build", "molink"))

    def chk(raw):
        p = tmp_path / "c.yaml"
        p.write_text(yaml.safe_dump(raw))
        return run(str(p))
    sc = {"method": "opes_kernels"}
    for n_in, d in ((5, 5), (8, 8), (8, 7)):
        r = chk(_raw([_opes(n_in, d)], sc))
        k = r["native_kernels"][0]
        assert r["ok"] and k["selected"] == "PathBKernels" and k["kernel_dimensions"] == d and k["needs_version"] == "0.8.26"
    r = chk(_raw([_opes(5, 5)], sc, force_backend="torch"))
    assert not r["ok"] and "native path" in r["native_kernels"][0]["problems"][0]
    raw = _raw([_opes(5, 5)], sc)
    raw["cvs"] = CVS + [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}]
    raw["biases"][0]["cvs"] = NAMES[:4] + ["phi"]
    r = chk(raw)
    k = r["native_kernels"][0]                              # an angle: module 0.8.27 (T145), never through a projection
    from om_sampling.runtime.molink_force import module_version
    assert k["needs_version"] == "0.8.27" and k["periodic_cvs"] == ["phi"] and r["ok"] == (module_version() >= (0, 8, 27))
    raw["biases"][0].update(projection=[[1.0] * 5, [0.0] * 4 + [1.0]], sigma=0.3)
    r = chk(raw)
    assert not r["ok"] and "cannot go through a projection" in r["native_kernels"][0]["problems"][0]
    raw = _raw([_opes(5, 5)], sc)
    raw["cvs"] = CVS + [{"name": "ninth", "kind": "distance", "atoms": [2, 9]}]
    raw["biases"][0]["cvs"] = NAMES + ["ninth"]
    r = chk(raw)
    assert not r["ok"] and "got 9" in r["problems"][0]
    have = module_version(os.path.join(old, "libost_geom_bias.so"))
    monkeypatch.setenv("OM_ES_MOLINK_MODULES", old)
    r = chk(_raw([_opes(5, 5)], sc))
    print(f"\n  live module {have}: {r['native_kernels'][0]['problems']}")
    if have < (0, 8, 26):
        assert not r["ok"] and "older than 0.8.26" in r["native_kernels"][0]["problems"][0]


def test_angles_native_vs_reference_and_job(tmp_path):
    """T145: phi / psi with 2 and with 6 distances; frames whose phi lies next to +-pi included (module >= 0.8.27)."""
    import ala2_case
    from om_sampling.analysis.opes_dg import load_method, read_colvar
    from om_sampling.bias.kernel_table import KernelTable
    from om_sampling.runtime.api import Job
    from om_sampling.runtime.kernel_replay import replay
    from om_sampling.runtime.molink_force import module_version
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.sidecar.methods import make_method
    from om_sampling.spec import config_from_dict
    if module_version() < (0, 8, 27):
        pytest.skip("ost_geom_bias >= 0.8.27 needed")
    case = ala2_case.load()
    ang = [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}, {"name": "psi", "kind": "torsion", "atoms": "psi:1"}]
    rng = np.random.default_rng(1)
    for nd in (2, 6):
        names = ["phi"] + NAMES[:nd] + ["psi"]
        cfg = config_from_dict({"cvs": CVS + ang, "biases": [{"name": "kt", "kind": "kernel_table", "cvs": names, "file": "t.npz"}]})
        system = case.make_system()
        pa = PathABias(cfg.cvs, [], system, case.topology, cuda_graphs=False, readout_device="cpu", add_to_system=False)
        r = np.array([pa.evaluate_cvs(f, case.box) for f in case.frames])[:, [pa.cv_names.index(n) for n in names]]
        w = np.array([0.5] + [0.05] * nd + [0.5])
        cen = np.repeat(r, 20, axis=0) + w * rng.normal(0, 0.5, (20 * len(r), len(w)))
        cen[:, [0, -1]] += 2 * np.pi * rng.integers(-1, 2, (len(cen), 2))            # centres in other periods: the same function
        t = KernelTable(cvs=tuple(names), units=("rad",) + ("nm",) * nd + ("rad",), centers=cen, sigma=w * rng.uniform(0.5, 1.2, cen.shape),
                        logw=rng.normal(size=len(cen)), log_z=0.0, log_eps=-6.0, pref=18.0, periodic=(True,) + (False,) * nd + (True,))
        rows = replay(system, case.topology, cfg.cvs, cfg.biases[0], t, case.frames, case.box)
        de, df, fm = (max(x[k] for x in rows) for k in ("energy_diff", "force_diff_max", "force_max"))
        print(f"\n  angles, d {nd + 2}: |dE| {de:.2e}, |dF| {df:.2e} of {fm:.3g}; phi within 0.3 of +-pi in {int((np.abs(r[:, 0]) > np.pi - 0.3).sum())} frames, "
              f"psi in {int((np.abs(r[:, -1]) > np.pi - 0.3).sum())}")
        assert de <= 1e5 * EPS64 * 18.0 * 6.0 and df <= 8 * np.finfo(np.float32).eps * fm
    raw = _raw([_opes(6, 6, cvs=["phi", NAMES[0], "psi"], sigma=[0.35, 0.02, 0.35])], {"method": "opes_kernels"})
    raw["cvs"] = CVS + ang
    Job.from_config(config_from_dict(raw), outdir=str(tmp_path / "j")).run()
    Job.from_config(config_from_dict(raw), outdir=str(tmp_path / "j")).run(900)
    (m,), cfg, _ = load_method(str(tmp_path / "j"))
    names, data = read_colvar(str(tmp_path / "j" / "colvar.dat"))
    ref = make_method("opes_kernels", cfg, {})
    for k, row in enumerate(data[1:, [names.index(c.name) for c in cfg.cvs]]):
        ref.on_sample({"step": k, "sim_time_ps": 0.0, "cv": row.tolist(), "update": True, "initial": False})
    assert m.counter == ref.counter == len(data) and np.allclose(m._K, ref._K, rtol=1e-8, atol=1e-12)
