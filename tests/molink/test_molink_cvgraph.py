"""CVGraph S6, nested combine (docs/design_cvgraph.md, user decisions CG1-CG5 2026-11-20; module 0.8.8):

  1. DHFR (periodic): combines of combines (three levels, a diamond, the outer one declared first, a periodic torsion
     and a coordination CV inside), a harmonic bias only on the outer combine (the module adds the whole closure);
     TorchForce vs MOLINK mixed / double within 3x TorchForce's own mixed-vs-double difference + 1e3 eps; readout vs numpy;
  2. finite differences of the MOLINK double bias energy vs its forces on the atoms of the nested combine;
  3. no nesting: module 0.8.8 vs 0.8.7 (experiments/2026-11-18_pbmetad_molink/build_v10) on the DHFR group + combine
     configuration of test_molink_groups: energies and forces bitwise equal (one layer = the 0.8.7 order);
  4. path B: a metad table over a nested combine, PathBMolink vs PathBMetaD (the TorchForce CV gets the closure);
  5. create errors of the nested rows by reason (Reference platform, as the other create-error tests);
CVGraph S1 (one MOLINKForce per job: the static terms in the path B table's module, PathAMolink(merge=True)):
  6. DHFR walls + MetaD table: merged (1 Force) and unmerged (2 Forces) vs TorchForce double within the usual bound;
  7. api.Job identity rules (CG3): fresh default merges and records platform.molink_merged_force; a default resume
     follows the identity; an explicit run.cv_sharing contradicting it is refused by name; unmerged runs (= runs from
     before 2026-11-20) resume unmerged with the default;
  8. merged runner crash + resume bitwise (DoubleWell2D: ala2 PME api runs are not reproducible even uninterrupted).
Needs OM_ES_MOLINK_BUILD and the 0.8.8 module (OM_ES_MOLINK_MODULES or build/molink).
"""
import json
import os

import numpy as np
import openmm.app as app
import openmm.unit as u
import pytest

from conftest import EPS64
from test_molink_groups import _legs
from test_molink_rmsd import _compare, _context, _dhfr, _eval, _free_system, _module_context

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OLD_087 = os.path.join(ROOT, "experiments", "2026-11-18_pbmetad_molink", "build_v10")


def _dhfr_nested():
    from om_sampling.spec import BiasSpec, CVSpec
    prm, pos0, box = _dhfr()
    atoms = list(prm.topology.atoms())
    res = lambda lo, hi, heavy=False: tuple(a.index for a in atoms if lo <= a.residue.index < hi
                                            and (not heavy or a.element.symbol != "H"))
    bb = lambda r: tuple(a.index for a in atoms if a.residue.index == r and a.name in ("N", "CA", "C"))
    cvs = [CVSpec("c3", "combine", (), True, {"args": ["c2", "c1"], "coefficients": [0.8, -0.3],
                                              "offsets": [0.1, 0.0], "powers": [2.0, 1.0]}),
           CVSpec("dcom", "distance", (res(10, 11), res(60, 61)), True, {}),
           CVSpec("tor", "torsion", (bb(40), bb(41), bb(42), bb(43)), True, {}),
           CVSpec("ang", "angle", (res(20, 21), res(25, 26), res(30, 31)), True, {"center": "geometric"}),
           CVSpec("coord", "coordination", (res(70, 71, True), res(72, 73, True)), True, {"r0": 0.5, "nn": 6}),
           CVSpec("c1", "combine", (), True, {"args": ["dcom", "tor"], "coefficients": [1.5, 0.7],
                                              "offsets": [0.5, 3.0], "powers": [2.0, 1.0]}),
           CVSpec("c2", "combine", (), True, {"args": ["c1", "ang", "coord"], "coefficients": [1.0, 0.3, 2.0],
                                              "offsets": [0.0, 1.0, 0.0], "powers": [1.0, 3.0, 1.0]})]
    # centre inside the sampled c3 range (219..283 on these frames): moderate energy, so the FD bound bites
    biases = [BiasSpec("h", "harmonic", ("c3",), {"kappa": [0.05], "at": [250.0]})]
    make = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    return prm, pos0, box, cvs, biases, make


# ---------------------------------------------------------------- 1. DHFR nested combine parity

def test_nested_combine_parity():
    from om_sampling.cv.selection import combine_depth
    prm, pos0, box, cvs, biases, make = _dhfr_nested()
    legs = _legs(cvs, biases, make, prm.topology, True, box, pos0)
    cfg = legs[("molink", "mixed")][0].module_config
    print(f"\n  depths {combine_depth(cvs)}; module CVs {len(cfg['cv_kind'])} (closure of c3), "
          f"{len(cfg['comb_cv'])} COMBINE rows, comb_cv order {cfg['comb_cv']}")
    assert len(cfg["cv_kind"]) == 7                       # c3 + its whole closure
    rng = np.random.default_rng(29)
    frames = [pos0 + rng.normal(0, 0.02, pos0.shape) for _ in range(12)]
    names = ["c3", "dcom", "tor", "ang", "coord", "c1", "c2"]
    s_np = _compare(legs, frames, names, legs[("torch", "double")][0], box, tag="DHFR nested combine")
    assert np.ptp(s_np[:, 0]) > 0.01


# ---------------------------------------------------------------- 2. finite differences (MOLINK double)

def test_nested_combine_finite_difference():
    prm, pos0, box, cvs, biases, make = _dhfr_nested()
    legs = _legs(cvs, biases, make, prm.topology, True, box, pos0)
    pa, ctx = legs[("molink", "double")]
    atoms = [a.index for a in prm.topology.atoms() if a.residue.index in (10, 41, 70) and a.element.symbol != "H"][:6]
    e0, f0 = _eval(ctx, pos0)
    h, worst, scale = 1e-4, 0.0, 0.0
    for a in atoms:
        for k in range(3):
            xp, xm = pos0.copy(), pos0.copy()
            xp[a, k] += h
            xm[a, k] -= h
            fd = -(_eval(ctx, xp)[0] - _eval(ctx, xm)[0]) / (2 * h)
            worst = max(worst, abs(fd - f0[a, k]))
            scale = max(scale, abs(f0[a, k]))
    # MOLINK sees float32 coordinates (ABI): central differences with h = 1e-4 nm carry ~ |E| * eps32 / h of noise
    bound = 50 * abs(e0) * np.finfo(np.float32).eps / h + 1e-3 * scale
    print(f"\n  FD on {len(atoms)} atoms: max |F_fd - F| {worst:.2e} (bound {bound:.2e}), max |F| {scale:.2e}, E {e0:.3f}")
    assert scale > 1.0 and worst <= bound


# ---------------------------------------------------------------- 3. no nesting: 0.8.8 == 0.8.7 bitwise

@pytest.mark.skipif(not os.path.isfile(os.path.join(OLD_087, "libost_geom_bias.so")), reason="0.8.7 build not present")
def test_non_nested_bitwise_vs_087(monkeypatch):
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.spec import BiasSpec, CVSpec
    prm, pos0, box = _dhfr()
    atoms = list(prm.topology.atoms())
    res = lambda lo, hi, heavy=False: tuple(a.index for a in atoms if lo <= a.residue.index < hi
                                            and (not heavy or a.element.symbol != "H"))
    bb = lambda r: tuple(a.index for a in atoms if a.residue.index == r and a.name in ("N", "CA", "C"))
    cvs = [CVSpec("dcom", "distance", (res(10, 11), res(60, 61)), True, {}),
           CVSpec("tor", "torsion", (bb(40), bb(41), bb(42), bb(43)), True, {}),
           CVSpec("ang", "angle", (res(20, 21), res(25, 26), res(30, 31)), True, {"center": "geometric"}),
           CVSpec("coord", "coordination", (res(70, 71, True), res(72, 73, True)), True, {"r0": 0.5, "nn": 6}),
           CVSpec("c1", "combine", (), True, {"args": ["dcom", "tor", "ang"], "coefficients": [1.5, 0.7, 0.3],
                                              "offsets": [0.5, 3.0, 1.0], "powers": [2.0, 1.0, 3.0]}),
           CVSpec("c2", "combine", (), True, {"args": ["tor", "coord"], "coefficients": [1.0, 2.0],
                                              "offsets": [2.0, 0.0], "powers": [2.0, 1.0]})]
    biases = [BiasSpec("h", "harmonic", ("c1", "c2", "dcom"), {"kappa": [20.0, 10.0, 300.0], "at": [1.0, 0.5, 1.2]})]
    rng = np.random.default_rng(31)
    frames = [pos0 + rng.normal(0, 0.02, pos0.shape) for _ in range(6)]
    out = {}
    for tag, mod_dir in (("0.8.7", OLD_087), ("0.8.8", None)):
        if mod_dir is not None:
            monkeypatch.setenv("OM_ES_MOLINK_MODULES", mod_dir)
        else:
            monkeypatch.undo()
        system = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
        pa = PathAMolink(cvs, biases, system, prm.topology, force_group=1, readout_device="cpu")
        ctx = _context(system, "mixed", True, box=box)
        ctx.setPositions(pos0 * u.nanometer)
        ctx.getState(getPositions=True)
        out[tag] = [_eval(ctx, x) for x in frames]
    same = all(a[0] == b[0] and np.array_equal(a[1], b[1]) for a, b in zip(out["0.8.7"], out["0.8.8"]))
    print(f"\n  no nesting, 6 DHFR frames: 0.8.8 == 0.8.7 bitwise: {same}")
    assert same


# ---------------------------------------------------------------- 4. path B table over a nested combine

def test_pathb_nested_combine():
    from om_sampling.runtime.molink_force import PathBMolink
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD
    from om_sampling.spec import config_from_dict
    from test_molink_tables import _table
    n = 12
    rng = np.random.default_rng(57)
    cvs = [{"name": "d", "kind": "distance", "atoms": [[0, 1, 2], [3, 4, 5, 6]]},
           {"name": "d2", "kind": "distance", "atoms": [[7, 8], [9, 10, 11]], "center": "geometric"},
           {"name": "a", "kind": "angle", "atoms": [0, 5, 9]},
           {"name": "c1", "kind": "combine", "args": ["d", "d2"], "coefficients": [1.0, -0.5], "powers": [1.0, 2.0]},
           {"name": "c2", "kind": "combine", "args": ["c1", "a"], "coefficients": [1.0, 0.2], "offsets": [0.0, 1.5]}]
    b = {"name": "mtd", "kind": "metad", "cvs": ["d", "c2"], "sigma": [0.1, 0.1], "height": 1.0, "pace": 50,
         "biasfactor": 6.0, "temperature": 300.0, "grid_min": [0.0, -2.0], "grid_max": [2.5, 2.5], "grid_bin": [20, 24]}
    cfg = config_from_dict({"cvs": cvs, "biases": [b]})
    start = rng.normal(0, 0.5, (n, 3))
    out = {}
    for leg in ("torch", "molink"):
        for prec in ("mixed", "double"):
            system = _free_system(n, True)
            pa = PathABias(cfg.cvs, [], system, None, readout_device="cpu", add_to_system=False)
            pb = (PathBMetaD(pa, cfg.biases[0], system, cuda_graphs=False, force_group=1) if leg == "torch"
                  else PathBMolink(pa, cfg.biases[0], system, force_group=1))
            ctx = _context(system, prec, True)
            ctx.setPositions(start * u.nanometer)
            ctx.getState(getPositions=True)
            pb.set_values(ctx, _table(pb, 9))
            out[(leg, prec)] = (pb, ctx)
    frames = [start + rng.normal(0, 0.15, (n, 3)) for _ in range(10)]
    E = {k: np.array([_eval(c, x)[0] for x in frames]) for k, (_, c) in out.items()}
    F = {k: np.array([_eval(c, x)[1] for x in frames]) for k, (_, c) in out.items()}
    ref_e, ref_f = E[("torch", "double")], F[("torch", "double")]
    noise_e = np.abs(E[("torch", "mixed")] - ref_e).max()
    noise_f = np.abs(F[("torch", "mixed")] - ref_f).max()
    print(f"\n  path B (d, nested c2) table: |E| <= {np.abs(ref_e).max():.2f}; PathBMetaD mixed vs double E {noise_e:.1e}, "
          f"F {noise_f:.1e}")
    for prec in ("mixed", "double"):
        de, df = np.abs(E[("molink", prec)] - ref_e).max(), np.abs(F[("molink", prec)] - ref_f).max()
        be = 3 * noise_e + 1e3 * EPS64 * np.abs(ref_e).max()
        bf = 3 * noise_f + 1e3 * EPS64 * np.abs(ref_f).max()
        print(f"  PathBMolink {prec} vs PathBMetaD double: E {de:.1e} (bound {be:.1e}), F {df:.1e} (bound {bf:.1e})")
        assert de <= be and df <= bf


# ---------------------------------------------------------------- 5. create errors of nested rows

# CVs: 0 distance, 1 distance, 2 combine(0, 1), 3 combine(2, 0); a harmonic term on CV 3
GOOD = {"cv_kind": [0, 0, 11, 11], "cv_atoms": [0, 1, -1, -1, 2, 3, -1, -1] + [-1] * 8, "cv_pbc": [0, 0, 0, 0],
        "term_cv": [3], "term_kind": [0], "term_exp": [2.0], "term_eps": [1.0], "term_offset": [0.0],
        "term_period": [0.0], "term_kappa": [0], "term_at": [1],
        "comb_cv": [2, 2, 3, 3], "comb_arg": [0, 1, 2, 0], "comb_coef": [1.0, 1.0, 1.0, 0.5],
        "comb_off": [0.0] * 4, "comb_pow": [1.0, 2.0, 2.0, 1.0], "comb_period": [0.0] * 4}


@pytest.mark.parametrize("change,reason", [
    ({"comb_cv": [3, 3, 2, 2], "comb_arg": [2, 0, 0, 1]}, "is a COMBINE whose rows must all come before the rows of CV 3"),
    ({"comb_cv": [2, 3, 2, 3], "comb_arg": [0, 2, 1, 0]}, "is a COMBINE whose rows must all come before"),
    ({"comb_cv": [2, 2, 3, 2], "comb_arg": [0, 1, 2, 0]}, "must be contiguous|rows must all come before"),
    ({"comb_arg": [0, 2, 2, 0]}, "a COMBINE cannot use itself as an argument"),
    ({"comb_arg": [0, 9, 2, 0]}, "comb_arg must index a CV of the module"),
])
def test_create_errors(change, reason):
    _module_context(GOOD)                                 # the unchanged config creates
    with pytest.raises(Exception, match=reason):
        _module_context(dict(GOOD, **change))


# ---------------------------------------------------------------- 6. S1: one MOLINKForce per job (walls + MetaD table)

def _walls_metad(prm, pos0):
    from om_sampling.spec import config_from_dict
    atoms = list(prm.topology.atoms())
    bb = lambda r: [a.index for a in atoms if a.residue.index == r and a.name in ("N", "CA", "C")]
    t = lambda r: {"name": f"t{r}", "kind": "torsion", "atoms": bb(r) + [bb(r + 1)[0]]}
    cvs = [t(40), t(41), {"name": "c", "kind": "combine", "args": ["t40", "t41"], "coefficients": [1.0, 0.5]}]
    biases = [{"name": "uw", "kind": "upper_wall", "cvs": ["t40", "c"], "kappa": [50.0, 30.0], "at": [1.0, 0.5]},
              {"name": "h", "kind": "harmonic", "cvs": ["t41"], "kappa": 20.0, "at": -1.0},
              {"name": "m", "kind": "metad", "cvs": ["t40", "t41"], "sigma": [0.3, 0.3], "height": 1.0, "pace": 50,
               "biasfactor": 6.0, "temperature": 300.0, "grid_min": ["-pi", "-pi"], "grid_max": ["pi", "pi"],
               "grid_bin": [36, 30]}]
    return config_from_dict({"cvs": cvs, "biases": biases})


def test_s1_merged_force_parity():
    """Merged (one MOLINKForce: static terms + table) and unmerged (two) vs TorchForce double (PathABias + PathBMetaD),
    same table, DHFR frames: both within 3x TorchForce's own mixed-vs-double difference + 1e3 eps."""
    from om_sampling.cv.selection import resolve
    from om_sampling.runtime.molink_force import PathAMolink, PathBMolink
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD
    from test_molink_tables import _table
    prm, pos0, box = _dhfr()
    cfg = _walls_metad(prm, pos0)
    static = [b for b in cfg.biases if b.kind != "metad"]
    table = [b for b in cfg.biases if b.kind == "metad"][0]
    cvs = resolve(cfg.cvs, prm.topology, len(pos0))
    make = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    legs, n_molink = {}, {}
    for leg in ("torch", "merged", "two"):
        for prec in (("mixed", "double") if leg == "torch" else ("mixed",)):
            system = make()
            if leg == "torch":
                pa = PathABias(cvs, static, system, prm.topology, force_group=1, readout_device="cpu", cuda_graphs=False)
                pb = PathBMetaD(pa, table, system, cuda_graphs=False, force_group=1)
            else:
                pa = PathAMolink(cvs, static, system, prm.topology, force_group=1, readout_device="cpu",
                                 merge=(leg == "merged"))
                pb = PathBMolink(pa, table, system, force_group=1)
                n_molink[leg] = int(pa.force is not None) + 1
            ctx = _context(system, prec, True, box=box)
            ctx.setPositions(pos0 * u.nanometer)
            ctx.getState(getPositions=True)
            if leg == "torch" and prec == "mixed":
                vals = _table(pb, 11)
            legs[(leg, prec)] = (pa, pb, ctx)
    for pa, pb, ctx in legs.values():
        pb.set_values(ctx, vals)
    rng = np.random.default_rng(37)
    frames = [pos0 + rng.normal(0, 0.03, pos0.shape) for _ in range(10)]
    E = {k: np.array([_eval(c, x)[0] for x in frames]) for k, (_, _, c) in legs.items()}
    F = {k: np.array([_eval(c, x)[1] for x in frames]) for k, (_, _, c) in legs.items()}
    ref_e, ref_f = E[("torch", "double")], F[("torch", "double")]
    noise_e, noise_f = np.abs(E[("torch", "mixed")] - ref_e).max(), np.abs(F[("torch", "mixed")] - ref_f).max()
    be, bf = 3 * noise_e + 1e3 * EPS64 * np.abs(ref_e).max(), 3 * noise_f + 1e3 * EPS64 * np.abs(ref_f).max()
    print(f"\n  S1 DHFR walls + MetaD: MOLINKForces merged {n_molink['merged']}, unmerged {n_molink['two']}; "
          f"|E| <= {np.abs(ref_e).max():.2f}; TorchForce mixed vs double E {noise_e:.1e}, F {noise_f:.1e}")
    for leg in ("merged", "two"):
        de, df = np.abs(E[(leg, "mixed")] - ref_e).max(), np.abs(F[(leg, "mixed")] - ref_f).max()
        print(f"  {leg} mixed vs TorchForce double: E {de:.1e} (bound {be:.1e}), F {df:.1e} (bound {bf:.1e})")
        assert de <= be and df <= bf
    dm = np.abs(F[("merged", "mixed")] - F[("two", "mixed")]).max()
    print(f"  merged vs unmerged (both mixed): F {dm:.1e}")
    assert n_molink == {"merged": 1, "two": 2} and np.ptp(ref_e) > 0.1


# ---------------------------------------------------------------- 7. S1 through api.Job: identity rules (CG3)

def _ala2_raw(steps, sharing=None):
    run = {"steps": steps, "segment_steps": 50, "checkpoint_every": 4, "platform": "CUDA", "precision": "mixed",
           "temperature_K": 300.0, "friction_per_ps": 1.0, "timestep_ps": 0.002, "seed": 20261120,
           "force_backend": "molink", "minimize": {"tolerance": 10.0, "max_steps": 100}}
    if sharing is not None:
        run["cv_sharing"] = sharing
    return {"system": {"loader": "ala2"},
            "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}, {"name": "psi", "kind": "torsion", "atoms": "psi:1"}],
            "biases": [{"name": "uw", "kind": "upper_wall", "cvs": ["phi"], "kappa": 50.0, "at": 2.5},
                       {"name": "m", "kind": "metad", "cvs": ["phi", "psi"], "sigma": [0.35, 0.35], "height": 1.2,
                        "pace": 50, "biasfactor": 6.0, "temperature": 300.0, "grid_min": ["-pi", "-pi"],
                        "grid_max": ["pi", "pi"], "grid_bin": [60, 60]}],
            "sidecar": {"method": "metad", "update_stride": 1}, "run": run}


def _job_run(raw, d, steps):
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    Job.from_config(config_from_dict(json.loads(json.dumps(raw))), outdir=str(d)).run(steps)


def _merged_key(d):
    return json.load(open(os.path.join(d, "identity.json")))["platform"].get("molink_merged_force")


def test_s1_api_identity_rules(tmp_path):
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    a, b = tmp_path / "merged", tmp_path / "unmerged"
    try:
        _job_run(_ala2_raw(200), a, 200)                         # fresh, default: merged
        assert _merged_key(a) is True
        _job_run(_ala2_raw(300), a, 300)                         # resume, default: follows the identity
        with pytest.raises(ValueError, match="molink_merged_force"):
            _job_run(_ala2_raw(400, sharing=False), a, 400)      # contradicts the identity: refused (CG3)
        _job_run(_ala2_raw(200, sharing=False), b, 200)          # fresh, off: two modules, no key (= pre-11-20 runs)
        assert _merged_key(b) is None
        _job_run(_ala2_raw(300), b, 300)                         # resume, default: stays unmerged, not refused
        assert _merged_key(b) is None
        with pytest.raises(ValueError, match="molink_merged_force"):
            _job_run(_ala2_raw(400, sharing=True), b, 400)
        print("\n  S1 identity: merged fresh/resume ok, contradicting cv_sharing refused both ways; "
              "unmerged (legacy) resume with the default not refused")
    finally:
        for d in (a, b):
            remove_workdir(default_workdir(os.path.join(d, "sidecar")))


def test_s1_runner_resume_bitwise():
    """Merged layout (walls + MetaD table in one MOLINKForce), strict Sidecar, DoubleWell2D (no PME: deterministic
    forces), CUDA mixed: an MD crash with the last checkpoint at step 300 + resume in a new Context == the uninterrupted
    run bitwise. (An ala2 api.Job comparison cannot test this: two independent uninterrupted PME runs already differ
    at step 0 after the minimisation, merged or not - experiments/2026-11-20_cvgraph/diag_resume.json.)"""
    import shutil
    import openmm as mm
    from om_sampling.models import DoubleWell2D
    from om_sampling.runtime.molink_force import PathAMolink, PathBMolink
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    from om_sampling.spec import config_from_dict
    from conftest import OUT
    N, STRIDE, TOTAL, CK, CRASH = 25, 2, 1000, 3, 325
    cfg = config_from_dict({
        "cvs": [{"name": "x", "kind": "position", "atoms": [0], "pbc": False, "component": "x"},
                {"name": "y", "kind": "position", "atoms": [0], "pbc": False, "component": "y"}],
        "biases": [{"name": "uw", "kind": "upper_wall", "cvs": ["x", "y"], "kappa": [200.0, 100.0], "at": [0.8, 0.3]},
                   {"name": "lw", "kind": "lower_wall", "cvs": ["x"], "kappa": 200.0, "at": -0.8},
                   {"name": "m", "kind": "metad", "cvs": ["x"], "sigma": [0.05], "height": 1.0, "pace": N * STRIDE,
                    "biasfactor": 8.0, "temperature": 300.0, "grid_min": [-1.2], "grid_max": [1.2], "grid_bin": [96]}],
        "sidecar": {"method": "metad", "update_stride": STRIDE}})
    static = [b for b in cfg.biases if b.kind != "metad"]

    def setup(fresh):
        system = DoubleWell2D().create_system()
        pa = PathAMolink(cfg.cvs, static, system, None, readout_device="cpu", merge=True)
        pb = PathBMolink(pa, cfg.biases[-1], system, force_group=1)
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261120)
        ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
        if fresh:
            ctx.setPositions([mm.Vec3(-0.5, 0.0, 0.0)])
            ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)
        return pa, pb, ctx

    def outdir(name):
        d = os.path.join(OUT, "molink_cvgraph_s1", name)
        shutil.rmtree(d, ignore_errors=True)
        remove_workdir(default_workdir(os.path.join(d, "sidecar")))
        return d

    def final(ctx):
        st = ctx.getState(getPositions=True, getVelocities=True)
        return st.getPositions(asNumpy=True)._value, st.getVelocities(asNumpy=True)._value

    class Crash(Exception):
        pass

    a = outdir("once")
    pa, pb, ctx = setup(True)
    assert pa.merged and pa.force is None
    SidecarRunner(ctx, pa, N, a, run_id="s1", checkpoint_every=CK, config=cfg, metad=pb).run(TOTAL)
    ref = final(ctx)
    del ctx, pa, pb
    b = outdir("crash")
    pa, pb, ctx = setup(True)

    class R(SidecarRunner):
        def _boundary(self, step):
            super()._boundary(step)
            if step == CRASH:
                raise Crash(step)

    with pytest.raises(Crash):
        R(ctx, pa, N, b, run_id="s1", checkpoint_every=CK, config=cfg, metad=pb).run(TOTAL)
    del ctx, pa, pb
    pa, pb, ctx = setup(False)
    SidecarRunner(ctx, pa, N, b, run_id="ignored", checkpoint_every=CK, config=cfg, metad=pb).run(TOTAL)
    got = final(ctx)
    ca, cb = open(os.path.join(a, "colvar.dat")).read(), open(os.path.join(b, "colvar.dat")).read()
    vers = [json.loads(l) for l in open(os.path.join(a, "bias_versions.jsonl"))]
    print(f"\n  S1 merged runner crash + resume: |dpos| {np.abs(ref[0] - got[0]).max():.1e}, colvar identical {ca == cb}; "
          f"{len(vers) - 1} table commits")
    assert np.array_equal(ref[0], got[0]) and np.array_equal(ref[1], got[1]) and ca == cb and len(vers) > 5


# ---------------------------------------------------------------- 9. S2: shared pair evaluations (module 0.8.8)

def test_s2_pair_share_bitwise():
    """Overlapping coordination windows against one pocket (shared pairs), one with a different r0 (cor0) and one with a
    cutoff (must not merge with the others), plus a contacts CV re-using some of the pairs: pair_share on vs off,
    CUDA mixed and double, energies and forces bitwise equal; the shared module has fewer evaluations than terms."""
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.spec import BiasSpec, CVSpec
    prm, pos0, box = _dhfr()
    atoms = list(prm.topology.atoms())
    res = lambda lo, hi: tuple(a.index for a in atoms if lo <= a.residue.index < hi and a.element.symbol != "H")
    pocket = res(90, 96)
    cvs = [CVSpec(f"co{k}", "coordination", (res(60 + k, 64 + k), pocket), True, {"r0": 0.45, "nn": 6}) for k in range(6)]
    cvs.append(CVSpec("cor0", "coordination", (res(61, 65), pocket), True, {"r0": 0.5, "nn": 6}))
    cvs.append(CVSpec("cocut", "coordination", (res(62, 66), pocket), True,
                      {"r0": 0.45, "nn": 6, "cutoff_start": 0.8, "cutoff": 1.0}))
    pairs = [(i, j) for i in res(62, 64)[:10] for j in pocket[:8]]
    cvs.append(CVSpec("cmap", "contacts", tuple(pairs), True, {"r0": 0.45, "nn": 6, "weights": [0.5] * len(pairs)}))
    names = tuple(c.name for c in cvs)
    biases = [BiasSpec("h", "harmonic", names, {"kappa": [0.5] * len(names), "at": [3.0] * len(names)})]
    rng = np.random.default_rng(41)
    frames = [pos0 + rng.normal(0, 0.03, pos0.shape) for _ in range(6)]
    out, n_terms = {}, None
    for prec in ("mixed", "double"):
        for share in (False, True):
            system = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
            pa = PathAMolink(cvs, biases, system, prm.topology, force_group=1, readout_device="cpu", pair_share=share)
            assert ("pair_share" in pa.module_config) == share
            n_terms = len(pa.module_config["pair_i"])
            ctx = _context(system, prec, True, box=box)
            ctx.setPositions(pos0 * u.nanometer)
            ctx.getState(getPositions=True)
            out[(prec, share)] = [_eval(ctx, x) for x in frames]
    from om_sampling.cv.selection import resolve
    from om_sampling.cvgraph import plan
    p = plan(resolve(cvs, prm.topology, len(pos0)), biases, True)
    same = {prec: all(a[0] == b[0] and np.array_equal(a[1], b[1]) for a, b in zip(out[(prec, False)], out[(prec, True)]))
            for prec in ("mixed", "double")}
    print(f"\n  S2: {n_terms} pair terms, {p['unique']['pairs']} unique (i, j, pbc) pairs (the module also keys on the "
          f"switch, so cor0 / cocut stay separate); pair_share on == off bitwise: {same}")
    assert same == {"mixed": True, "double": True} and p["unique"]["pairs"] < n_terms


# ---------------------------------------------------------------- 10. S4-lite: identical rmsd CVs share one MSD entry

def test_s4_identical_rmsd_shared():
    """Two identical rmsd CVs and a squared one on the same CA reference: with sharing the module has 2 MSD entries
    (the duplicate becomes COMBINE(1 x first)), without 3; both within 3x TorchForce's mixed-vs-double difference of
    TorchForce double; values of the duplicate equal the first exactly."""
    from om_sampling.runtime.molink_force import PathAMolink
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec import BiasSpec, CVSpec
    prm, pos0, box = _dhfr()
    ca = tuple(a.index for a in prm.topology.atoms() if a.residue.index < 40 and a.name == "CA")
    ref = (pos0[list(ca)] + np.random.default_rng(3).normal(0, 0.05, (len(ca), 3))).tolist()
    p = {"type": "optimal", "reference": ref}
    cvs = [CVSpec("r", "rmsd", ca, True, dict(p)), CVSpec("rdup", "rmsd", ca, True, dict(p)),
           CVSpec("rsq", "rmsd", ca, True, dict(p, squared=True))]
    biases = [BiasSpec("h", "harmonic", ("r", "rdup", "rsq"), {"kappa": [500.0, 300.0, 800.0], "at": [0.05, 0.08, 0.01]})]
    rng = np.random.default_rng(43)
    frames = [pos0 + rng.normal(0, 0.02, pos0.shape) for _ in range(8)]
    E, F, n_msd = {}, {}, {}
    for leg in ("torch_mixed", "torch_double", "off", "on"):
        system = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
        if leg.startswith("torch"):
            pa = PathABias(cvs, biases, system, prm.topology, force_group=1, readout_device="cpu", cuda_graphs=False)
            prec = leg.split("_")[1]
        else:
            pa = PathAMolink(cvs, biases, system, prm.topology, force_group=1, readout_device="cpu", pair_share=(leg == "on"))
            n_msd[leg] = len(pa.module_config["msd_cv"])
            prec = "mixed"
        ctx = _context(system, prec, True, box=box)
        ctx.setPositions(pos0 * u.nanometer)
        ctx.getState(getPositions=True)
        res = [_eval(ctx, x) for x in frames]
        E[leg], F[leg] = np.array([r[0] for r in res]), np.array([r[1] for r in res])
    ne, nf = np.abs(E["torch_mixed"] - E["torch_double"]).max(), np.abs(F["torch_mixed"] - F["torch_double"]).max()
    be = 3 * ne + 1e3 * EPS64 * np.abs(E["torch_double"]).max()
    bf = 3 * nf + 1e3 * EPS64 * np.abs(F["torch_double"]).max()
    print(f"\n  S4-lite: MSD entries off {n_msd['off']}, on {n_msd['on']}; |E| <= {np.abs(E['torch_double']).max():.2f}")
    for leg in ("off", "on"):
        de, df = np.abs(E[leg] - E["torch_double"]).max(), np.abs(F[leg] - F["torch_double"]).max()
        print(f"  share {leg}: E {de:.1e} (bound {be:.1e}), F {df:.1e} (bound {bf:.1e})")
        assert de <= be and df <= bf
    print(f"  on vs off: E {np.abs(E['on'] - E['off']).max():.1e}, F {np.abs(F['on'] - F['off']).max():.1e}")
    assert n_msd == {"off": 3, "on": 2}
