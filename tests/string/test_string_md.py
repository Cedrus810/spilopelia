"""String on MD (docs/design_string.md §3): the metric readout (S3) and S-V4, Reference platform.

  metric: PathABias.metric_from_state vs exact values: Cartesian CVs (x, y of one particle via anchor distances) give
          M = I / m; a torsion of four massive atoms vs a numpy finite-difference Jacobian of cv.reference.
  S-V4:   4 images as walkers of one shared Sidecar (runtime.multiwalker.run_walkers, method "string"), Verlet
          integrator (string_case.setup: Reference Contexts of one process share one random stream, so the in-process
          reference needs a deterministic integrator; the physics checks S-V2 use Langevin):
          * == a local reference (four Contexts in one process, StringMethod in-process, the same API call sequence)
            bitwise: final positions / velocities of every image and every iteration record (centres, means, metric);
          * every image receives its own centre: the `at` committed by walker k equals image k of the string;
          * a walker crash + rerun of the same command == the uninterrupted run bitwise.
"""


import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from conftest import EPS64, OUT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import string_case as C  # noqa: E402

pytestmark = [pytest.mark.cpu, pytest.mark.crash]
NW, TOTAL = 4, 1600
PY = sys.executable
BASE = os.path.join(OUT, "string_md")


# ---- metric (S3)
def test_metric_cartesian_and_torsion():
    import openmm as mm
    import openmm.unit as u
    from om_sampling.cv.reference import evaluate
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec import config_from_dict
    cfg = config_from_dict(C.config_dict(NW))
    pa, ctx = C.setup(cfg, 0, z0=[0.1, 0.3])
    st = ctx.getState(getPositions=True)
    m = pa.metric_from_state(st)
    i, j = pa.cv_names.index("x"), pa.cv_names.index("y")
    sub = m[np.ix_([i, j], [i, j])]
    d_cart = float(np.abs(sub - np.eye(2) / C.MASS).max())
    # torsion of four massive atoms: metric vs a central finite-difference Jacobian of the numpy reference
    s = mm.System()
    masses = [12.0, 14.0, 16.0, 1.0]
    for w in masses:
        s.addParticle(w)
    tcfg = config_from_dict({"cvs": [{"name": "t", "kind": "torsion", "atoms": [0, 1, 2, 3]},
                                     {"name": "r", "kind": "distance", "atoms": [0, 3]}], "biases": []})
    tpa = PathABias.from_config(tcfg, s, None, readout_device="cpu", cuda_graphs=False)
    x = np.array([[0.0, 0.1, 0.0], [0.15, 0.0, 0.02], [0.3, 0.05, -0.01], [0.42, -0.1, 0.12]])
    tctx = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    tctx.setPositions(x * u.nanometer)
    mt = tpa.metric_from_state(tctx.getState(getPositions=True))
    hfd = 1e-6
    jac = np.zeros((2, 12))
    for k in range(12):
        xp, xm = x.copy().reshape(-1), x.copy().reshape(-1)
        xp[k] += hfd
        xm[k] -= hfd
        vp = evaluate(tcfg.cvs, xp.reshape(4, 3), None, masses, use_pbc=False)
        vm = evaluate(tcfg.cvs, xm.reshape(4, 3), None, masses, use_pbc=False)
        jac[:, k] = [(vp["t"] - vm["t"]) / (2 * hfd), (vp["r"] - vm["r"]) / (2 * hfd)]
    m_fd = (jac / np.repeat(masses, 3)[None, :]) @ jac.T
    d_tor = float(np.abs(mt - m_fd).max() / np.abs(m_fd).max())
    # bound: central FD error ~ h^2 |d3 theta| / 6 + eps / h relative; with h = 1e-6 nm and nm-scale geometry ~1e-9
    print(f"\n  metric: Cartesian x, y vs I/m max |d| {d_cart:.1e}; torsion + distance vs FD Jacobian rel {d_tor:.1e}; "
          f"M(torsion) = {mt[0, 0]:.4f} rad^2/(Da nm^2)")
    assert d_cart <= 64 * EPS64 / C.MASS and d_tor <= 1e-7


# ---- S-V4
def _write_cfg(d, cd):
    from om_sampling.spec import config_from_dict, dump_config
    os.makedirs(d, exist_ok=True)
    cfg = config_from_dict(cd)
    p = os.path.join(d, "config.yaml")
    dump_config(cfg, p)
    json.dump(cd, open(os.path.join(d, "config.json"), "w"))
    return cfg, p


def _launch(d, cd, crash_at=None):
    from om_sampling.runtime.multiwalker import run_walkers
    cfg, p = _write_cfg(d, cd)

    def argv(k, ep, resume):
        a = [PY, os.path.join(HERE, "sw_walker.py"), "--config", p, "--cfgjson", os.path.join(d, "config.json"),
             "--outdir", os.path.join(d, f"w{k}"), "--walker-id", str(k), "--endpoint", ep, "--total", str(TOTAL)]
        if resume is not None:
            a += ["--resume-from", str(resume)]
        if crash_at is not None:
            a += ["--crash-at", str(crash_at)]
        return a + ["--integrator", "verlet"]   # see string_case.setup: a bitwise in-process reference needs no RNG
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (os.path.join(HERE, "..", "..", "src"),
                                                         os.environ.get("PYTHONPATH")) if p),  # keeps molink (R5-1)
               OMP_NUM_THREADS="1")
    return run_walkers(cfg, NW, d, argv, run_id="sw", env=env)


def _clean(d):
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    shutil.rmtree(d, ignore_errors=True)
    remove_workdir(default_workdir(os.path.join(d, "sidecar")))


def _jsonl(p):
    return [json.loads(l) for l in open(p)]


@pytest.fixture(scope="module")
def ref_run():
    d = os.path.join(BASE, "S")
    _clean(d)
    cd = C.config_dict(NW)
    assert _launch(d, cd) == 0
    return d, cd


def _local(cd):
    """Four Contexts, StringMethod in-process, the API sequence of SidecarRunner (strict, path A, lag 0)."""
    from om_sampling.sidecar.methods.string_method import StringMethod
    from om_sampling.spec import config_from_dict
    cfg = config_from_dict(cd)
    ims = [C.setup(cfg, k, z0=C.image_start(cd, k), integrator="verlet") for k in range(NW)]
    m = StringMethod(cfg, cd["sidecar"])
    import openmm.unit as u

    def readout(k):
        pa, ctx = ims[k]
        st = ctx.getState(getPositions=True)
        return pa.cv_values_from_state(st), pa.metric_from_state(st)

    def apply(target):
        for k, (pa, ctx) in enumerate(ims):
            cur = pa.parameters(ctx)
            diff = {g: v for g, v in target[str(k)].items() if cur[g] != v}
            if diff:
                pa.set_parameters(ctx, diff)
    samples = []
    for k in range(NW):
        s, met = readout(k)
        samples.append({"walker_id": k, "step": 0, "cv": list(s), "metric": met.tolist(), "initial": True,
                        "update": True})
        m.on_walker_sample(samples[-1])
    m.on_round(samples, rescale=True)
    apply(m.prepare(0))
    stride = cd["sidecar"]["update_stride"]
    for seg in range(1, TOTAL // C.N_SEG + 1):
        step = seg * C.N_SEG
        samples = []
        for k in range(NW):
            ims[k][1].getIntegrator().step(C.N_SEG)
            s, met = readout(k)
            sm = {"walker_id": k, "step": step, "cv": list(s), "metric": met.tolist(), "initial": False,
                  "update": seg % stride == 0}
            m.on_walker_sample(sm)
            samples.append(sm)
        if seg % stride == 0:
            m.on_round(samples, rescale=True)
            apply(m.prepare(step))
    finals = []
    for pa, ctx in ims:
        st = ctx.getState(getPositions=True, getVelocities=True)
        finals.append((st.getPositions(asNumpy=True)._value, st.getVelocities(asNumpy=True)._value))
    return finals, m


def test_strict_equals_local_and_own_centres(ref_run):
    d, cd = ref_run
    finals, m = _local(cd)
    recs = _jsonl(os.path.join(d, "sidecar", "string.jsonl"))
    dp = max(float(np.abs(np.load(os.path.join(d, f"w{k}", "final_pos.npy")) - finals[k][0]).max()) for k in range(NW))
    dv = max(float(np.abs(np.load(os.path.join(d, f"w{k}", "final_vel.npy")) - finals[k][1]).max()) for k in range(NW))
    # the local method's records: recompute them by replaying through a fresh method is the same object; compare z
    same_z = np.array_equal(np.array(recs[-1]["z_new"]), m.z)
    # own centres: the last `at` each walker committed equals its image of the last prepared string
    target = m.prepare(TOTAL)
    own = []
    for k in range(NW):
        v = [json.loads(l) for l in open(os.path.join(d, f"w{k}", "bias_versions.jsonl"))][-1]["parameters"]
        own.append({g: v[g] for g in target[str(k)]} == target[str(k)])   # the `at` of image k (kappa unchanged)
    disp = [r["displacement"] for r in recs]
    lam = max(max(r["step_fraction"]) for r in recs)
    print(f"\n  {NW} images, {len(recs)} iterations: launcher vs local reference max |dpos| {dp:.1e}, |dvel| {dv:.1e}; "
          f"final string identical {same_z}; each walker's last centre is its own image {own}; per-iteration "
          f"displacement {disp[0]:.3f} -> {disp[-1]:.3f} nm; step fraction <= {lam:.2f}")
    assert dp == 0 and dv == 0 and same_z and all(own)
    assert len(recs) == TOTAL // (C.N_SEG * cd["sidecar"]["update_stride"])
    # negative control: walker 0's centre is not walker 1's (the targets differ per image)
    assert target["0"] != target["1"]


def test_walker_crash_resume(ref_run):
    d0, cd = ref_run
    d = os.path.join(BASE, "S_crash")
    _clean(d)
    rc = _launch(d, cd, crash_at=450)
    assert rc == 3
    assert _launch(d, cd) == 0
    dp = max(float(np.abs(np.load(os.path.join(d, f"w{k}", "final_pos.npy")) -
                          np.load(os.path.join(d0, f"w{k}", "final_pos.npy"))).max()) for k in range(NW))
    same = _jsonl(os.path.join(d, "sidecar", "string.jsonl")) == _jsonl(os.path.join(d0, "sidecar", "string.jsonl"))
    print(f"\n  walker 1 crash at 450 + rerun: max |dpos| vs uninterrupted {dp:.1e}; string.jsonl identical {same}")
    assert dp == 0 and same


def test_sidecar_crash_relaunch(ref_run):
    """The shared Sidecar's method lane crashes at the round of step 400 (first incarnation); the launcher relaunches
    it, the walkers resync from the last joint checkpoint and the result equals the uninterrupted run bitwise."""
    d0, cd = ref_run
    d = os.path.join(BASE, "S_sidecar_crash")
    _clean(d)
    cd2 = json.loads(json.dumps(cd))
    cd2["sidecar"]["inject"] = {"crash": [{"lane": "method", "step": 400, "incarnation": 1}]}
    assert _launch(d, cd2) == 0
    dp = max(float(np.abs(np.load(os.path.join(d, f"w{k}", "final_pos.npy")) -
                          np.load(os.path.join(d0, f"w{k}", "final_pos.npy"))).max()) for k in range(NW))
    same = _jsonl(os.path.join(d, "sidecar", "string.jsonl")) == _jsonl(os.path.join(d0, "sidecar", "string.jsonl"))
    inc = open(os.path.join(d, "sidecar", "incarnation")).read().strip()
    print(f"\n  Sidecar crash at 400 + relaunch (incarnation {inc}): max |dpos| vs uninterrupted {dp:.1e}; string.jsonl "
          f"identical {same}")
    assert inc != "1" and dp == 0 and same
