"""api.Job acceptance, CPU parts (v1 tooling acceptance V-T1 tamper matrix, V-T4 provenance contents, and the CPU
share of V-T2 one-entry-three-systems; docs/design_v1_tool.md §6; delivery report
docs/DELIVERY_2026-10-27_v1_tool.md). ala2 smokes and the PLUMED/GPU acceptance (A1/A2) run on the dev host.

System: three particles on the Reference platform (particle 0 anchored), CVs d1 = distance(0, 1) and
d2 = distance(1, 2), harmonic on d1 + upper wall on d2. Reference is deterministic, so the unchanged-resume case is
checked by exact file equality (colvar.dat, bias_versions.jsonl), like tests/restart does bitwise on CUDA. Identity
tampering must refuse with a named diff (T7/T8); run.json / identity.json contents are checked against the live
environment (T9 / V-T4); the multi-walker path runs two walkers through the api launcher with a system_loader
config (T1/T3), and MetaD goes through the api on the analytic double well.
"""
import json
import os
import shutil
import sys

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]

SEED = 20261027
BASE = {"cvs": [{"name": "d1", "kind": "distance", "atoms": [0, 1], "pbc": False},
                {"name": "d2", "kind": "distance", "atoms": [1, 2], "pbc": False}],
        "biases": [{"name": "us", "kind": "harmonic", "cvs": ["d1"], "kappa": 100.0, "at": 0.4},
                   {"name": "uw", "kind": "upper_wall", "cvs": ["d2"], "kappa": 50.0, "at": 0.8}],
        "run": {"steps": 100, "segment_steps": 10, "checkpoint_every": 2, "platform": "Reference",
                "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.001, "seed": SEED}}
HERE = os.path.dirname(__file__)


def _raw(**run_over):
    d = json.loads(json.dumps(BASE))
    d["run"].update(run_over)
    return d


def _cfg(raw=None):
    from om_sampling.spec import config_from_dict
    return config_from_dict(json.loads(json.dumps(raw)) if raw is not None else _raw())


def _system():
    import openmm as mm
    system = mm.System()
    system.addParticle(0.0)          # fixed anchor at the origin
    system.addParticle(1.0)
    system.addParticle(1.0)
    f = mm.CustomExternalForce("20*(x*x+y*y+z*z)")
    f.addParticle(1, [])
    f.addParticle(2, [])
    system.addForce(f)
    return system


POS = [[0, 0, 0], [0.4, 0, 0], [0.0, 0.5, 0]]


def _job(cfg, outdir, **kw):
    from om_sampling.runtime.api import Job
    return Job.from_config(cfg, system=_system(), positions=POS, outdir=str(outdir), **kw)


def _copy(src, dst):
    dst = str(dst)
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)
    return dst


def _step(d):
    return json.load(open(os.path.join(d, "state.json")))["step"]


@pytest.fixture(scope="module")
def base_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("api") / "base"
    _job(_cfg(), d).run()
    assert _step(d) == 100
    return str(d)


# ---- V-T1: an unchanged resume extends the run; the tamper matrix refuses with named diffs
def test_resume_unchanged_extends_and_records(tmp_path, base_run):
    d = _copy(base_run, tmp_path / "resume")
    _job(_cfg(), d).run(200)
    assert _step(d) == 200
    recs = json.load(open(os.path.join(d, "run.json")))["records"]
    assert [r["event"] for r in recs] == ["start", "resume"]


def test_checkpoint_every_is_not_identity(tmp_path, base_run):
    d = _copy(base_run, tmp_path / "ckpt")
    _job(_cfg(_raw(checkpoint_every=3)), d).run(120)
    assert _step(d) == 120


def test_resume_bitwise_file_equality(tmp_path):
    da, db = tmp_path / "straight", tmp_path / "resumed"
    _job(_cfg(), da).run(200)
    _job(_cfg(), db).run(100)
    _job(_cfg(), db).run(200)   # fresh Context, resumes from the checkpoint
    for f in ("colvar.dat", "bias_versions.jsonl"):
        assert open(os.path.join(da, f)).read() == open(os.path.join(db, f)).read(), f
    assert _step(da) == _step(db) == 200
    print("  straight vs resumed: colvar.dat and bias_versions.jsonl exactly equal (Reference)")


def _refused(tmp_path, base_run, mutate, match):
    d = _copy(base_run, tmp_path / "tamper")
    raw = _raw()
    mutate(raw)
    with pytest.raises(ValueError, match=match):
        _job(_cfg(raw), d).run(200)
    assert _step(d) == 100       # fail closed: the refused attempt left the output untouched


def test_tamper_cv_fields(tmp_path, base_run):
    _refused(tmp_path, base_run, lambda r: r["cvs"][1].update(atoms=[0, 2]), r"CV d2\.atoms")          # atoms
    _refused(tmp_path, base_run, lambda r: r["cvs"][0].update(pbc=True), r"CV d1\.pbc")                # pbc
    _refused(tmp_path, base_run, lambda r: r["cvs"][0].update(center="geometric"),
             r"CV d1\.parameters\.center")                                                             # parameters
    _refused(tmp_path, base_run, lambda r: r["cvs"][0].update(units="A"), r"CV d1\.units")             # units
    _refused(tmp_path, base_run,
             lambda r: r["cvs"].append({"name": "d3", "kind": "distance", "atoms": [0, 2], "pbc": False}),
             r"CV d3: not in the recorded identity")                                                   # added
    _refused(tmp_path, base_run, lambda r: (r["cvs"].pop(1), r["biases"].pop(1)),
             r"CV d2.*no longer in this run")                                                           # removed


def test_tamper_bias_fields(tmp_path, base_run):
    _refused(tmp_path, base_run, lambda r: r["biases"][0].update(kind="upper_wall"), r"bias us\.kind")
    _refused(tmp_path, base_run, lambda r: r["biases"][0].update(kappa=120.0), r"bias us\.parameters\.kappa")
    _refused(tmp_path, base_run, lambda r: r["biases"][0].update(at=0.45), r"bias us\.parameters\.at")
    _refused(tmp_path, base_run, lambda r: r["biases"][0].update(cvs=["d2"]), r"bias us\.cvs")
    _refused(tmp_path, base_run,
             lambda r: r["biases"][0].update(update_schedule=[{"step": 0, "at": 0.4}, {"step": 200, "at": 0.6}]),
             r"bias us\.update_schedule")
    _refused(tmp_path, base_run, lambda r: r["biases"].pop(1), r"bias uw.*no longer in this run")
    _refused(tmp_path, base_run,
             lambda r: r["biases"].append({"name": "nw", "kind": "harmonic", "cvs": ["d2"], "kappa": 10.0,
                                           "at": 0.9}),
             r"bias nw: not in the recorded identity")


def test_tamper_run_grid(tmp_path, base_run):
    _refused(tmp_path, base_run, lambda r: r["run"].update(segment_steps=20), r"run\.segment_steps.*10 != 20")


def test_platform_change_gate(tmp_path, base_run):
    # no second TorchForce-capable platform exists on a CPU-only node, so the "started elsewhere" side of the
    # comparison is simulated by editing the stored identity (the gate compares stored vs current either way)
    for field, value, pattern in (("name", "CUDA", r"platform\.name.*'CUDA' != 'Reference'"),
                                  ("precision", "double", r"platform\.precision.*'double' != None")):
        d = _copy(base_run, tmp_path / f"plat_{field}")
        ident = json.load(open(os.path.join(d, "identity.json")))
        ident["platform"] = {"name": "CUDA" if field == "name" else "Reference",
                             "precision": "mixed" if field == "name" else "double"}
        ident["platform"][field] = value
        json.dump(ident, open(os.path.join(d, "identity.json"), "w"))
        with pytest.raises(ValueError, match=pattern):
            _job(_cfg(), d).run(200)
        assert _step(d) == 100
        _job(_cfg(), d, allow_platform_change=True).run(200)   # allowed, warned, no bitwise claim
        assert _step(d) == 200


def test_legacy_output_gate(tmp_path, base_run):
    d = _copy(base_run, tmp_path / "legacy")
    os.remove(os.path.join(d, "identity.json"))
    with pytest.raises(ValueError, match="allow_legacy_resume"):
        _job(_cfg(), d).run(200)
    assert _step(d) == 100
    _job(_cfg(), d, allow_legacy_resume=True).run(200)   # unchecked, as before v1 (logged)
    assert _step(d) == 200


# ---- sidecar runs: mode / walker count / update_stride are identity fields too
@pytest.fixture(scope="module")
def sidecar_base(tmp_path_factory):
    raw = _raw(steps=20)
    raw["sidecar"] = {"method": "schedule", "update_stride": 1}
    d = tmp_path_factory.mktemp("api_sc") / "base"
    _job(_cfg(raw), d).run()
    assert _step(d) == 20
    return raw, str(d)


def test_sidecar_identity_run_fields(tmp_path, sidecar_base):
    raw, base = sidecar_base
    d = _copy(base, tmp_path / "mode")
    async_raw = json.loads(json.dumps(raw))
    async_raw["run"]["mode"] = "async"
    with pytest.raises(ValueError, match=r"run\.mode.*'strict' != 'async'"):
        _job(_cfg(async_raw), d).run(40)
    assert _step(d) == 20
    d = _copy(base, tmp_path / "stride")
    stride_raw = json.loads(json.dumps(raw))
    stride_raw["sidecar"]["update_stride"] = 2
    with pytest.raises(ValueError, match=r"run\.update_stride"):
        _job(_cfg(stride_raw), d).run(40)
    assert _step(d) == 20


def test_sidecar_identity_walker_count(tmp_path, metad_raw):
    # walker-mode Jobs (walkers > 1, walker_id given) run in <outdir>/w<k> — the launcher's layout — so the base
    # run lives in w0 and the walker-mode attempt resumes it from there
    top = tmp_path / "walkers"
    d = str(top / "w0")
    _job(_cfg(metad_raw), d).run()      # fresh metad run, one walker
    assert _step(d) == 30
    with pytest.raises(ValueError, match=r"run\.walkers.*1 != 2"):
        _job(_cfg(metad_raw), top, walkers=2, walker_id=0,
             endpoint="ipc://@om_es/test_api/walkers").run(60)
    assert _step(d) == 30


# ---- V-T2 (CPU share) / T3: system_loader config, multi-walker launcher, readout-only, ala2 loader
def test_readout_only(tmp_path):
    raw = _raw(steps=30)
    raw["cvs"] = [raw["cvs"][0]]
    raw["biases"] = []
    d = tmp_path / "readout"
    _job(_cfg(raw), d).run()
    assert _step(d) == 30
    header = open(os.path.join(d, "colvar.dat")).readline()
    assert header.split()[-1] == "d1"


def test_multiwalker_via_system_loader(tmp_path, monkeypatch):
    # multiple-walker MetaD (D2) on the analytic distance CV: the validated multi-walker combination; the walkers
    # rebuild the System in their own processes through system_loader (T3), launched by the api itself (T1)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        [os.path.abspath(os.path.join(HERE, "..", "..", "src")), HERE, os.environ.get("PYTHONPATH", "")]))
    raw = {"system_loader": "walker_case:make_system",
           "cvs": [{"name": "d", "kind": "distance", "atoms": [0, 1], "pbc": False}],
           "biases": [{"name": "m", "kind": "metad", "cvs": ["d"], "sigma": 0.05, "height": 1.0, "pace": 10,
                       "grid_min": 0.0, "grid_max": 1.2, "grid_bin": 60}],
           "sidecar": {"method": "metad", "update_stride": 1, "walkers": 2},
           "run": {"steps": 40, "segment_steps": 10, "checkpoint_every": 1, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.001, "seed": SEED}}
    d = tmp_path / "mw"
    from om_sampling.runtime.api import Job
    rc = Job.from_config(_cfg(raw), outdir=str(d)).run()
    assert rc == 0
    for k in (0, 1):
        wd = os.path.join(str(d), f"w{k}")
        assert _step(wd) == 40
        assert json.load(open(os.path.join(wd, "identity.json")))["run"]["walkers"] == 2
        rec = json.load(open(os.path.join(wd, "run.json")))["records"][0]
        assert rec["event"] == "start"
        assert rec["seeds"]["walkers"][str(k)]["integrator"] == SEED + k
        assert rec["seeds"]["walkers"][str(k)]["velocity"] == SEED + 1_000_000 + k



def test_multiwalker_composite_via_system_loader(tmp_path, monkeypatch):
    # several walkers on sidecar method composite (docs/design_multibias.md §3a): OPES + MetaD components on the
    # analytic distance CV, through the api launcher (TorchForce leg, Reference); both components deposit for both
    # walkers at their own paces (the method-level evidence: tests/opes/test_composite_multiwalker_runner.py)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        [os.path.abspath(os.path.join(HERE, "..", "..", "src")), HERE, os.environ.get("PYTHONPATH", "")]))
    raw = {"system_loader": "walker_case:make_system",
           "cvs": [{"name": "d", "kind": "distance", "atoms": [0, 1], "pbc": False}],
           "biases": [{"name": "o", "kind": "opes_metad", "cvs": ["d"], "sigma": [0.05], "barrier": 10.0, "pace": 10,
                       "temperature": 300.0, "grid_min": [0.0], "grid_max": [1.2], "grid_bin": [60]},
                      {"name": "m", "kind": "metad", "cvs": ["d"], "sigma": 0.05, "height": 1.0, "pace": 20,
                       "grid_min": 0.0, "grid_max": 1.2, "grid_bin": 60}],
           "sidecar": {"method": "composite", "update_stride": 1, "walkers": 2},
           "run": {"steps": 40, "segment_steps": 10, "checkpoint_every": 1, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.001, "seed": SEED}}
    d = tmp_path / "mwc"
    from om_sampling.runtime.api import Job
    rc = Job.from_config(_cfg(raw), outdir=str(d)).run()
    assert rc == 0
    hills = {b: [json.loads(l) for l in open(os.path.join(str(d), "sidecar", f"hills_{b}.jsonl"))] for b in ("o", "m")}
    print(f"\n  api composite, 2 walkers: o kernels at {[(h['step'], h['walker']) for h in hills['o']]}, "
          f"m hills at {[(h['step'], h['walker']) for h in hills['m']]}")
    assert [(h["step"], h["walker"]) for h in hills["o"]] == [(s, k) for s in (10, 20, 30, 40) for k in (0, 1)]
    assert [(h["step"], h["walker"]) for h in hills["m"]] == [(s, k) for s in (20, 40) for k in (0, 1)]
    for k in (0, 1):
        wd = os.path.join(str(d), f"w{k}")
        assert _step(wd) == 40
        assert sorted(json.load(open(os.path.join(wd, "identity.json")))["biases"]) == ["m", "o"]

def test_ala2_loader_smoke(tmp_path):
    raw = {"system": {"loader": "ala2"},
           "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}],
           "biases": [{"name": "us", "kind": "harmonic", "cvs": ["phi"], "kappa": 60.0, "at": 0.0}],
           "run": {"steps": 6, "segment_steps": 2, "checkpoint_every": 1, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.001, "seed": SEED,
                   "minimize": {"tolerance": 10.0, "max_steps": 50}}}
    d = tmp_path / "ala2"
    from om_sampling.runtime.api import Job
    Job.from_config(_cfg(raw), outdir=str(d)).run()      # no system=: the ala2 loader builds System + Topology
    assert _step(d) == 6
    ident = json.load(open(os.path.join(d, "identity.json")))
    atoms = ident["cvs"]["phi"]["atoms"]
    assert all(isinstance(a, int) for a in atoms), atoms    # "phi:1" resolved against the Amber topology
    rec = json.load(open(os.path.join(d, "run.json")))["records"][0]
    assert rec["platform"]["name"] == "Reference" and rec["seeds"]["integrator"] == SEED


# ---- MetaD through the api (T1 wiring of path B on CPU)
@pytest.fixture(scope="module")
def metad_raw():
    return {"system": {"loader": "analytic", "model": "doublewell"},
            "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x"}],
            "biases": [{"name": "m", "kind": "metad", "cvs": ["x"], "sigma": 0.1, "height": 1.0, "pace": 10,
                        "grid_min": -1.0, "grid_max": 1.0, "grid_bin": 50}],
            "sidecar": {"method": "metad", "update_stride": 1},
            "run": {"steps": 30, "segment_steps": 10, "checkpoint_every": 1, "platform": "Reference",
                    "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.001, "seed": SEED}}


def test_metad_via_api(tmp_path, metad_raw):
    d = tmp_path / "metad"
    _job(_cfg(metad_raw), d).run()
    assert _step(d) == 30
    ident = json.load(open(os.path.join(d, "identity.json")))
    assert ident["biases"]["m"]["kind"] == "metad" and ident["biases"]["m"]["parameters"]["sigma"] == [0.1]
    assert ident["run"]["runner"] == "sidecar" and ident["run"]["mode"] == "strict"
    d = _copy(d, tmp_path / "metad_tamper")
    tampered = json.loads(json.dumps(metad_raw))
    tampered["biases"][0]["sigma"] = 0.15
    with pytest.raises(ValueError, match=r"bias m\.parameters\.sigma"):
        _job(_cfg(tampered), d).run(60)


# ---- fail-closed wiring (no run started)
def test_wiring_fail_closed(tmp_path):
    from om_sampling.runtime.api import Job
    sys3 = _system()
    with pytest.raises(ValueError, match="unknown run: keys"):
        Job.from_config(_cfg(_raw(wat=1)), system=sys3, positions=POS, outdir=str(tmp_path / "x1"))
    raw = _raw()
    raw["biases"] = [{"name": "m", "kind": "metad", "cvs": ["d1"], "sigma": 0.1, "height": 1.0, "pace": 10,
                      "grid_min": -1.0, "grid_max": 1.0, "grid_bin": 50}]
    with pytest.raises(ValueError, match="needs a sidecar: block"):
        Job.from_config(_cfg(raw), system=sys3, positions=POS, outdir=str(tmp_path / "x2"))
    raw["sidecar"] = {"method": "metad"}
    raw["biases"] = raw["biases"] + [
        {"name": "e", "kind": "eabf", "cvs": ["d1"], "grid_min": -1.0, "grid_max": 1.0, "grid_bin": 20,
         "temperature": 300.0, "pace": 10}]
    with pytest.raises(ValueError, match="at most one table/extended bias"):
        Job.from_config(_cfg(raw), system=sys3, positions=POS, outdir=str(tmp_path / "x3"))
    with pytest.raises(ValueError, match="readout-only"):
        Job.from_config(_cfg({**_raw(), "biases": [], "sidecar": {"method": "schedule"}}), system=sys3,
                        positions=POS, outdir=str(tmp_path / "x4"))
    with pytest.raises(ValueError, match="system:/system_loader"):
        Job.from_config(_cfg(_raw()), system=sys3, positions=POS, outdir=str(tmp_path / "x5"), walkers=2)
    with pytest.raises(ValueError, match="only sidecar methods 'metad', 'opes' and 'composite' run"):
        Job.from_config(_cfg({**_raw(), "system_loader": "walker_case:make_system",
                              "sidecar": {"method": "schedule", "walkers": 2}}), outdir=str(tmp_path / "x5b"))
    with pytest.raises(ValueError, match="unknown system loader"):
        Job.from_config(_cfg({**_raw(), "system": {"loader": "nope"}}), outdir=str(tmp_path / "x6"))
    with pytest.raises(ValueError, match="no System"):
        Job.from_config(_cfg(_raw()), outdir=str(tmp_path / "x7"))
    with pytest.raises(ValueError, match="run.minimize"):
        Job.from_config(_cfg(_raw(minimize={"wat": 1})), system=sys3, positions=POS, outdir=str(tmp_path / "x8"))


def test_neighbor_list_keys_fail_closed(tmp_path):
    """docs/design_api_neighbor_list.md N-a / N-b: the two run: keys exist, take booleans only, and are refused on the
    TorchForce leg (no neighbor lists there)."""
    from om_sampling.runtime.api import Job
    for k in ("hydration_neighbor_list", "steinhardt_neighbor_list"):
        with pytest.raises(ValueError, match="neighbor lists exist only on the MOLINK leg"):
            Job.from_config(_cfg(_raw(**{k: True})), system=_system(), positions=POS, outdir=str(tmp_path / k))
        with pytest.raises(ValueError, match=f"run.{k} must be true or false"):
            Job.from_config(_cfg(_raw(**{k: 1})), system=_system(), positions=POS, outdir=str(tmp_path / (k + "1")))
    Job.from_config(_cfg(_raw(hydration_neighbor_list=False, steinhardt_neighbor_list=False)), system=_system(),
                    positions=POS, outdir=str(tmp_path / "off"))        # false is accepted on the TorchForce leg


# ---- V-T4: provenance contents against the live environment
def test_run_json_and_identity_contents(base_run):
    import openmm as mm
    import torch
    from importlib.metadata import version as pkg_version

    import om_sampling
    rec = json.load(open(os.path.join(base_run, "run.json")))["records"][0]
    assert rec["event"] == "start" and rec["steps"] == 100
    assert rec["versions"]["python"] == sys.version.split()[0]
    assert rec["versions"]["openmm"] == mm.__version__
    assert rec["versions"]["torch"] == torch.__version__
    assert rec["versions"]["numpy"] == np.__version__
    # openmm-torch may carry no package metadata (conda): the recorded value is the api's "unknown" fallback then
    try:
        expected_torch_plugin = pkg_version("openmm-torch")
    except Exception:
        expected_torch_plugin = "unknown"
    assert rec["versions"]["openmm_torch"] == expected_torch_plugin
    assert rec["code"] == {"om_sampling": om_sampling.__version__, "OM_ES_CODE_VERSION": None}
    assert rec["platform"] == {"name": "Reference", "properties": {}}
    assert rec["seeds"] == {"base": SEED, "integrator": SEED, "velocity": SEED + 1_000_000}
    # docs/design_api_neighbor_list.md: recorded in run.json (default false), not part of the identity (N1 = (a))
    assert rec["run"]["hydration_neighbor_list"] is False and rec["run"]["steinhardt_neighbor_list"] is False
    ident = json.load(open(os.path.join(base_run, "identity.json")))
    assert set(ident) == {"cvs", "biases", "run", "platform"}
    assert ident["cvs"]["d1"] == {"kind": "distance", "atoms": [0, 1], "pbc": False, "parameters": {},
                                  "units": "nm"}
    assert ident["biases"]["us"] == {"kind": "harmonic", "cvs": ["d1"],
                                     "parameters": {"kappa": [100.0], "at": [0.4]}, "update_schedule": []}
    assert ident["run"] == {"segment_steps": 10, "update_stride": 1, "walkers": 1, "runner": "segment",
                            "mode": None}
    assert ident["platform"] == {"name": "Reference", "precision": None}


def test_run_json_records_code_version_env(tmp_path, monkeypatch):
    monkeypatch.setenv("OM_ES_CODE_VERSION", "test-tag")
    d = tmp_path / "tagged"
    _job(_cfg(_raw(steps=10)), d).run()
    rec = json.load(open(os.path.join(d, "run.json")))["records"][0]
    assert rec["code"]["OM_ES_CODE_VERSION"] == "test-tag"


# ---- per-walker systems and GPUs (docs/design_walker_systems.md, user "可以" 2026-11-25; PTP1B P1: closed / open starts)
def _mw_raw(system, **run_over):
    raw = {"system": system,
           "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x"}],
           "biases": [{"name": "m", "kind": "metad", "cvs": ["x"], "sigma": 0.1, "height": 1.0, "pace": 10,
                       "grid_min": -1.5, "grid_max": 1.5, "grid_bin": 60}],
           "sidecar": {"method": "metad", "update_stride": 1, "walkers": 2},
           "run": {"steps": 20, "segment_steps": 10, "checkpoint_every": 1, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.001, "seed": SEED}}
    raw["run"].update(run_over)
    return raw


def test_walker_systems_start_positions(tmp_path, monkeypatch):
    # walker 1 gets its own start through system.walkers; walker 0 keeps the block's parameters. The step-0 readout
    # row of each walker's colvar is its own start; run.json records the loader parameters each walker used.
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        [os.path.abspath(os.path.join(HERE, "..", "..", "src")), HERE, os.environ.get("PYTHONPATH", "")]))
    raw = _mw_raw({"loader": "analytic", "model": "doublewell", "positions": [[-0.5, 0, 0]],
                   "walkers": {1: {"positions": [[0.5, 0, 0]]}}})
    d = tmp_path / "mws"
    from om_sampling.runtime.api import Job
    assert Job.from_config(_cfg(raw), outdir=str(d)).run() == 0
    for k, x0 in ((0, -0.5), (1, 0.5)):
        wd = os.path.join(str(d), f"w{k}")
        assert _step(wd) == 20
        rows = [l.split() for l in open(os.path.join(wd, "colvar.dat")) if not l.startswith("#")]
        assert int(rows[0][0]) == 0 and float(rows[0][-1]) == x0, rows[0]
        rec = json.load(open(os.path.join(wd, "run.json")))["records"][0]
        assert rec["system"]["positions"] == [[x0, 0, 0]] and "walkers" not in rec["system"]
    sc = os.path.join(str(d), "sidecar")
    files = [f for f in os.listdir(sc) if f.startswith("hills") and f.endswith(".jsonl")]
    assert len(files) == 1, os.listdir(sc)
    hills = [json.loads(l) for l in open(os.path.join(sc, files[0]))]
    assert sorted({h["walker"] for h in hills}) == [0, 1]


def _two_res_loader(params, config):
    """Two residues (atoms N, CA each) on four free particles; swap: true lists CA before N in each residue."""
    import openmm as mm
    import openmm.app as app
    top = app.Topology()
    chain = top.addChain()
    for r in (0, 1):
        res = top.addResidue("ALA", chain, id=str(r))
        for name in (("CA", "N") if params.get("swap") else ("N", "CA")):
            top.addAtom(name, app.Element.getBySymbol("C"), res)
    system = mm.System()
    for _ in range(4):
        system.addParticle(12.0)
    return {"system": system, "topology": top, "positions": [[0, 0, 0], [0.1, 0, 0], [0.3, 0, 0], [0.4, 0, 0]],
            "box": None}


def test_walker_systems_cv_atoms_must_match(tmp_path):
    # W1: walker 1's System resolves 0:CA / 1:CA to other particles -> refused in the launcher, before any process
    from om_sampling.runtime import api
    api.register_loader("two_res_test")(_two_res_loader)
    raw = _mw_raw({"loader": "two_res_test", "walkers": {1: {"swap": True}}})
    raw["cvs"] = [{"name": "x", "kind": "distance", "atoms": ["0:CA", "1:CA"], "pbc": False}]
    raw["biases"][0].update(grid_min=0.0, grid_max=1.0)
    d = tmp_path / "w1"
    with pytest.raises(ValueError, match=r"walker 1 resolves CV x to \[0, 2\], walker 0 to \[1, 3\]"):
        api.Job.from_config(_cfg(raw), outdir=str(d)).run()
    assert not os.path.exists(os.path.join(str(d), "sidecar")) and not os.path.exists(os.path.join(str(d), "w0"))
    raw["system"]["walkers"] = {1: {"swap": False}}     # same atoms: passes the check (stopped before the launch)
    job = api.Job.from_config(_cfg(raw), outdir=str(tmp_path / "w1ok"))
    job._check_walker_cvs()


def test_walker_systems_and_gpus_refused(tmp_path):
    from om_sampling.runtime.api import Job
    sysblk = {"loader": "analytic", "model": "doublewell"}
    cases = [
        (dict(sysblk, walkers={2: {"positions": [[0.5, 0, 0]]}}), {}, r"key '2' is not a walker id in 0\.\.1"),
        (dict(sysblk, walkers={1: {"loader": "ala2"}}), {}, r"system\.walkers\.1: \['loader'\] cannot be set"),
        (dict(sysblk, walkers={1: [0.5]}), {}, r"system\.walkers\.1 must be a mapping"),
        (sysblk, {"walker_gpus": [0]}, r"run\.walker_gpus must list one GPU index >= 0 per walker \(2\)"),
        (sysblk, {"walker_gpus": [0, -1]}, r"run\.walker_gpus must list"),
    ]
    for i, (s, ro, msg) in enumerate(cases):
        with pytest.raises(ValueError, match=msg):
            Job.from_config(_cfg(_mw_raw(s, **ro)), outdir=str(tmp_path / f"r{i}"))
    one = _mw_raw(dict(sysblk, walkers={0: {"positions": [[0.5, 0, 0]]}}))
    one["sidecar"]["walkers"] = 1
    with pytest.raises(ValueError, match=r"system\.walkers .*needs sidecar\.walkers > 1"):
        Job.from_config(_cfg(one), outdir=str(tmp_path / "one"))
    one = _mw_raw(sysblk, walker_gpus=[0])
    one["sidecar"]["walkers"] = 1
    with pytest.raises(ValueError, match=r"run\.walker_gpus needs sidecar\.walkers > 1"):
        Job.from_config(_cfg(one), outdir=str(tmp_path / "one_g"))


def test_walker_gpus_argv(tmp_path, monkeypatch):
    # W2: each walker process starts as `env CUDA_VISIBLE_DEVICES=<dev> python -m om_sampling.runtime.api ...`, dev
    # taken from the launcher's own CUDA_VISIBLE_DEVICES list; without walker_gpus the argv is unchanged
    from om_sampling.runtime import multiwalker
    from om_sampling.runtime.api import Job
    seen = {}

    def fake_run_walkers(config, n, outdir, argv, **kw):
        seen["argv"] = [argv(k, "ipc://@x", None) for k in range(n)]
        return 0
    monkeypatch.setattr(multiwalker, "run_walkers", fake_run_walkers)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
    sysblk = {"loader": "analytic", "model": "doublewell"}
    Job.from_config(_cfg(_mw_raw(sysblk, walker_gpus=[1, 0])), outdir=str(tmp_path / "g")).run()
    assert [a[:2] for a in seen["argv"]] == [["env", "CUDA_VISIBLE_DEVICES=5"], ["env", "CUDA_VISIBLE_DEVICES=4"]]
    assert seen["argv"][0][2] == sys.executable
    Job.from_config(_cfg(_mw_raw(sysblk)), outdir=str(tmp_path / "n")).run()
    assert all(a[0] == sys.executable for a in seen["argv"])
    with pytest.raises(ValueError, match=r"index 2 but CUDA_VISIBLE_DEVICES='4,5' has 2"):
        Job.from_config(_cfg(_mw_raw(sysblk, walker_gpus=[2, 0])), outdir=str(tmp_path / "b")).run()
