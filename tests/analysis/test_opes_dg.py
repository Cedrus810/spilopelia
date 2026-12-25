"""om_sampling.analysis.opes_dg (docs/design_ptp1b_base.md §4 / §6 T-V4). numpy only (no OpenMM, no torch).

  * final_bias (vectorised) == OPESMethod.bias_and_derivatives per frame, non-periodic and periodic CVs, opes and
    opes_explore: only the summation order differs, so |dV| <= 64 eps |V|max + 64 eps kT (tens of kernels, each term
    <= max height; float64 rounding of a reordered sum is ~ n_terms eps of the largest term).
  * analytic check: frames drawn iid from the biased distribution p_b(x) ~ exp(-(F(x) + V(x))/kT) on a fine grid of a
    known double well F and an OPES bias V; the reweighted ΔG must match the exact grid ΔG within 4 block standard errors
    (iid frames, so the block error is a fair error bar; fixed seed, so the check is deterministic).
  * swapping the two states negates ΔG exactly; blocks / n_eff / visits == a direct numpy computation.
"""
import json
import math
import os
import shutil

import numpy as np
import pytest

from conftest import EPS64, OUT

pytestmark = [pytest.mark.cpu]
BASE = os.path.join(OUT, "analysis_opes_dg")
L = 1.0


def _cfg(kind="opes_metad", periodic=False):
    from om_sampling.spec import config_from_dict
    if periodic:
        cvs = [{"name": "phi", "kind": "torsion", "atoms": [0, 1, 2, 3]},
               {"name": "dA", "kind": "distance", "atoms": [0, 1]}]
        b = {"name": "op", "kind": kind, "cvs": ["phi", "dA"], "sigma": [0.3, 0.05], "barrier": 30.0, "pace": 50,
             "temperature": 300.0, "grid_min": [-math.pi, 0.0], "grid_max": [math.pi, 2.0], "grid_bin": [60, 40]}
    else:
        c = 1.0 / (4 * L)
        cvs = [{"name": "dA", "kind": "distance", "atoms": [1, 0]}, {"name": "dB", "kind": "distance", "atoms": [2, 0]},
               {"name": "x", "kind": "combine", "args": ["dA", "dB"], "coefficients": [c, -c], "powers": [2, 2]}]
        b = {"name": "op", "kind": kind, "cvs": ["x"], "sigma": [0.05], "barrier": 20.0, "pace": 50,
             "temperature": 300.0, "grid_min": [-1.0], "grid_max": [1.0], "grid_bin": [80]}
    method = {"opes_metad": "opes", "opes_explore": "opes_explore"}[kind]
    return config_from_dict({"cvs": cvs, "biases": [b], "sidecar": {"method": method, "update_stride": 2}}), method


def _method(kind="opes_metad", periodic=False, n_dep=40, seed=1):
    """A method with a real deposition history: n_dep update samples through on_sample (its own merging, Zed)."""
    from om_sampling.sidecar.methods import make_method
    cfg, name = _cfg(kind, periodic)
    m = make_method(name, cfg, {})
    rng = np.random.default_rng(seed)
    ncv = len(cfg.cvs)
    for k in range(n_dep + 1):
        if periodic:
            cv = [float(rng.uniform(-math.pi, math.pi)), float(rng.uniform(0.3, 1.7))]
        else:
            x = float(np.clip(rng.normal(-0.5 if k < n_dep // 2 else 0.4, 0.15), -0.95, 0.95))
            cv = [0.0, 0.0, x]
        m.on_sample({"step": 50 * k, "sim_time_ps": 0.1 * k, "cv": cv[:ncv], "initial": k == 0, "update": True,
                     "walker": 0, "seq": k})
    return cfg, name, m


@pytest.mark.parametrize("kind,periodic", [("opes_metad", False), ("opes_metad", True), ("opes_explore", False),
                                           ("opes_explore", True)])
def test_final_bias_matches_method(kind, periodic):
    from om_sampling.analysis.opes_dg import final_bias
    cfg, name, m = _method(kind, periodic)
    assert len(m.kernels) > 3
    rng = np.random.default_rng(7)
    if periodic:   # include values beyond +-pi (the periodic difference must wrap them)
        x = np.column_stack([rng.uniform(-4.0, 4.0, 500), rng.uniform(0.0, 2.0, 500)])
    else:
        x = rng.uniform(-1.2, 1.2, (500, 1))
    v = final_bias(m, x)
    ref = np.array([m.bias_and_derivatives(list(r))[0] for r in x])
    tol = 64 * EPS64 * (np.abs(ref).max() + m.kbt)
    err = np.abs(v - ref).max()
    print(f"{kind} periodic={periodic}: kernels {len(m.kernels)}, max|dV| {err:.3e} kJ/mol, tol {tol:.3e}")
    assert err <= tol


def _write_run(d, cfg, name, m, x, cv_cols, step_every=50, dt_ps=0.002):
    from om_sampling.spec.config import dump_config
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    dump_config(cfg, os.path.join(d, "config.resolved.yaml"))
    n = len(x)
    st = {"run_id": "synthetic", "step": (n - 1) * step_every, "start_step": 0, "written": "2026-11-22 12:00:00",
          "sidecar": {"ckpt_step": (n - 1) * step_every,
                      "state": {"method_name": name, "lanes": {"method": {"method": m.state()}}}}}
    # 2026-11-27 C3: state() gives the kernels as an ndarray; this hand-written state.json keeps the list form
    json.dump(st, open(os.path.join(d, "state.json"), "w"), default=lambda o: o.tolist())
    json.dump({"records": [{"event": "start", "time": "2026-11-22 11:00:00"}]}, open(os.path.join(d, "run.json"), "w"))
    steps = np.arange(n) * step_every
    with open(os.path.join(d, "colvar.dat"), "w") as fh:
        fh.write("#! FIELDS step time_ps bias_version " + " ".join(cv_cols) + "\n")
        for i in range(n):
            fh.write(f"{steps[i]} {steps[i] * dt_ps:.6f} 0 " + " ".join(f"{v:.15e}" for v in x[i]) + "\n")


def test_analytic_double_well_and_bookkeeping():
    from om_sampling.analysis.opes_dg import final_bias, run
    cfg, name, m = _method("opes_metad", False, n_dep=60)
    kt = m.kbt
    grid = np.linspace(-1.0, 1.0, 4001)
    F = kt * 4.0 * (grid ** 2 - 0.25) ** 2 / 0.0625 + kt * 1.0 * grid     # wells near +-0.5, barrier 4 kT, tilt
    V = final_bias(m, grid[:, None])
    logp = -(F + V) / kt
    p = np.exp(logp - logp.max())
    p /= p.sum()
    rng = np.random.default_rng(20261122)
    n = 200_000
    x = grid[rng.choice(len(grid), size=n, p=p)]
    A, B = (-1.0, -0.1), (0.1, 1.0)
    inA, inB = (grid >= A[0]) & (grid <= A[1]), (grid >= B[0]) & (grid <= B[1])
    exact = -kt * (math.log(np.exp(-F[inB] / kt).sum()) - math.log(np.exp(-F[inA] / kt).sum()))
    d = os.path.join(BASE, "dw")
    cols = ["dA", "dB", "x"]
    _write_run(d, cfg, name, m, np.column_stack([np.zeros(n), np.zeros(n), x]), cols)
    sA, sB = ("A", [("x", *A)]), ("B", [("x", *B)])
    out = run([d], [sA, sB], discard=0.0, blocks=8, points=4)
    r = out["runs"][0]
    print(f"exact dG {exact:.4f}, reweighted {r['dG']:.4f} +- {r['block_se']:.4f} kJ/mol; n_eff {r['n_eff']:.0f}/{n}, "
          f"visits {r['visits']}")
    assert abs(r["dG"] - exact) <= 4 * r["block_se"]

    # swap: exact negation
    sw = run([d], [sB, sA], discard=0.0, blocks=8, points=4)["runs"][0]
    assert sw["dG"] == -r["dG"]

    # bookkeeping vs numpy, with a discard
    out2 = run([d, d], [sA, sB], discard=0.2, blocks=4, points=5)
    r2 = out2["runs"][0]
    k0 = int(math.floor(0.2 * n))
    lw = final_bias(m, x[k0:, None]) / kt
    a, b = (x[k0:] >= A[0]) & (x[k0:] <= A[1]), (x[k0:] >= B[0]) & (x[k0:] <= B[1])
    w = np.exp(lw - lw.max())
    dg = -kt * math.log(w[b].sum() / w[a].sum())
    edges = np.linspace(0, len(lw), 5).astype(int)
    blk = [-kt * math.log(w[s:e][b[s:e]].sum() / w[s:e][a[s:e]].sum()) for s, e in zip(edges[:-1], edges[1:])]
    se = np.std(blk, ddof=1) / 2.0
    neff = w.sum() ** 2 / (w * w).sum()
    print(f"dG {r2['dG']:.10f} vs numpy {dg:.10f}; block se {r2['block_se']:.6f} vs {se:.6f}; n_eff {r2['n_eff']:.3f} "
          f"vs {neff:.3f}")
    assert r2["kept"] == n - k0 and r2["visits"] == [int(a.sum()), int(b.sum())]
    assert abs(r2["dG"] - dg) <= 1e-9 * max(1.0, abs(dg))
    assert np.allclose(r2["blocks"], blk, rtol=1e-9, atol=1e-9) and abs(r2["block_se"] - se) <= 1e-9
    assert abs(r2["n_eff"] - neff) <= 1e-9 * neff
    # two identical runs: mean = that run, spread 0; GPU-hours from the single session (1 h wall for the whole run)
    s = out2["summary"]
    assert s["runs"] == 2 and s["dG_mean"] == r2["dG"] and s["dG_std_runs"] == 0.0
    last = out2["curve"][-1]
    assert last["fraction"] == 1.0 and abs(last["gpu_hours_total"] - 2.0) < 1e-9
    assert abs(last["sim_ns_total"] - 2 * (n - 1) * 50 * 0.002 / 1000) < 1e-9
    # --fes (2026-12-15): F along x vs the exact F (shapes, mean-shifted) on 30 bins inside [-0.75, 0.75] (beyond, F > 10 kT: too few samples)
    out3 = run([d], [sA, sB], discard=0.0, blocks=4, points=2, fes=("x", 30, (-0.75, 0.75)))
    fx = np.array(out3["fes"]["bins"])
    Fr = np.array([np.nan if v is None else v for v in out3["fes"]["F_runs"][0]])
    Fx = kt * 4.0 * (fx ** 2 - 0.25) ** 2 / 0.0625 + kt * 1.0 * fx
    dF = (Fr - Fx) - np.nanmean(Fr - Fx)
    print(f"--fes: max|F - exact| {np.nanmax(np.abs(dF)):.3f} kJ/mol on {np.isfinite(Fr).sum()} bins")
    assert np.isfinite(Fr).all() and out3["fes"]["F_mean"] == [None if not np.isfinite(v) else v for v in
                                                                (Fr - np.nanmin(Fr)).tolist()]
    assert np.nanmax(np.abs(dF)) < 1.0   # observed 0.59 (tail bins, F up to ~9 kT; bin-width error ~0.03)


def test_rejects_overlap_and_bad_method():
    from om_sampling.analysis.opes_dg import run
    cfg, name, m = _method("opes_metad", False, n_dep=5)
    d = os.path.join(BASE, "overlap")
    x = np.linspace(-0.9, 0.9, 50)
    _write_run(d, cfg, name, m, np.column_stack([np.zeros(50), np.zeros(50), x]), ["dA", "dB", "x"])
    with pytest.raises(ValueError, match="overlap"):
        run([d], [("A", [("x", -1.0, 0.1)]), ("B", [("x", 0.0, 1.0)])])
    st = json.load(open(os.path.join(d, "state.json")))
    st["sidecar"]["state"]["method_name"] = "metad"
    json.dump(st, open(os.path.join(d, "state.json"), "w"))
    with pytest.raises(ValueError, match="reweights"):
        run([d], [("A", [("x", -1.0, -0.1)]), ("B", [("x", 0.1, 1.0)])])


def test_static_wall_in_weights():
    """A static upper_wall next to the OPES bias (pilot2): U per frame == om_sampling.bias.reference.energy, and the
    reweighted ΔG of frames drawn from exp(-(F + V + U)/kT) matches the exact grid ΔG (states reaching into the wall);
    without U the same frames miss it (negative control). Static bias with a schedule is refused."""
    from om_sampling.analysis.opes_dg import final_bias, run, static_energy
    from om_sampling.bias.reference import energy
    from om_sampling.sidecar.methods import make_method
    from om_sampling.spec import config_from_dict
    cfg0, name = _cfg("opes_metad", False)
    d0 = cfg0.to_dict()
    d0["biases"].append({"name": "wall", "kind": "upper_wall", "cvs": ["x"], "kappa": 200.0, "at": 0.3, "exp": 2})
    cfg = config_from_dict(d0)
    m = make_method(name, cfg, {})
    rng = np.random.default_rng(3)
    for k in range(61):
        x = float(np.clip(rng.normal(-0.5 if k < 30 else 0.4, 0.15), -0.95, 0.95))
        m.on_sample({"step": 50 * k, "sim_time_ps": 0.1 * k, "cv": [0.0, 0.0, x], "initial": k == 0, "update": True,
                     "walker": 0, "seq": k})
    kt = m.kbt
    grid = np.linspace(-1.0, 1.0, 4001)
    cols = ["dA", "dB", "x"]
    gdata = np.column_stack([np.zeros_like(grid), np.zeros_like(grid), grid])
    U, used = static_energy(cfg, cols, gdata)
    assert used == ["wall"]
    walls = [b for b in cfg.biases if b.kind == "upper_wall"]
    ref = np.array([energy(walls, {"x": g}, {"x": 0.0}) for g in grid])
    assert np.abs(U - ref).max() <= 4 * EPS64 * max(1.0, ref.max())
    F = kt * 4.0 * (grid ** 2 - 0.25) ** 2 / 0.0625 + kt * 1.0 * grid
    V = final_bias(m, grid[:, None])
    logp = -(F + V + U) / kt
    p = np.exp(logp - logp.max())
    p /= p.sum()
    n = 200_000
    x = grid[np.random.default_rng(20261123).choice(len(grid), size=n, p=p)]
    A, B = (-1.0, -0.1), (0.1, 1.0)
    inA, inB = (grid >= A[0]) & (grid <= A[1]), (grid >= B[0]) & (grid <= B[1])
    exact = -kt * (math.log(np.exp(-F[inB] / kt).sum()) - math.log(np.exp(-F[inA] / kt).sum()))
    d = os.path.join(BASE, "wall")
    _write_run(d, cfg, name, m, np.column_stack([np.zeros(n), np.zeros(n), x]), cols)
    r = run([d], [("A", [("x", *A)]), ("B", [("x", *B)])], discard=0.0, blocks=8, points=2)["runs"][0]
    lw = final_bias(m, x[:, None]) / kt          # negative control: OPES bias only
    a, b = (x >= A[0]) & (x <= A[1]), (x >= B[0]) & (x <= B[1])
    w = np.exp(lw - lw.max())
    no_u = -kt * math.log(w[b].sum() / w[a].sum())
    print(f"wall: exact dG {exact:.4f}, with U {r['dG']:.4f} +- {r['block_se']:.4f}, without U {no_u:.4f} kJ/mol; "
          f"static {r['static_biases']}")
    assert r["static_biases"] == ["wall"]
    assert abs(r["dG"] - exact) <= 4 * r["block_se"]
    assert abs(no_u - exact) > 10 * r["block_se"]
    d1 = cfg.to_dict()
    d1["biases"][-1]["update_schedule"] = [{"step": 0, "kappa": 200.0}]
    with pytest.raises(ValueError, match="update_schedule"):
        static_energy(config_from_dict(d1), cols, gdata)


def test_composite_two_opes_components():
    """Sidecar method composite (docs/design_multibias.md §2): w = exp((V_ox(x) + V_oy(y))/kT).
    What composite adds to the single-bias tool is only the sum over components, so: (1) run() == a direct numpy
    ΔG with log w = (V_ox(x) + V_oy(y))/kT on the same frames (to 1e-9 relative); (2) negative control: V_ox alone
    differs by > 0.1 kJ/mol (V_oy really enters the weights). The statistical ΔG-vs-exact check stays with the single bias
    (test_analytic_double_well_and_bookkeeping): here the frames come from p_b ~ exp(-(F + V)/kT) with V flat at
    -barrier where no kernel was deposited, so the weights are heavy-tailed (n_eff ~ 750 of 200 000 for x alone) and a
    single draw scatters beyond its block SE (2026-11-23: x-factor ratio 0.431 vs 0.391 at 200 000 frames; the grid
    expectation of the estimator equals the exact ratio to 1e-15)."""
    from om_sampling.analysis.opes_dg import final_bias, run
    from om_sampling.sidecar.methods import make_method
    from om_sampling.spec import config_from_dict
    c = 1.0 / (4 * L)
    cvs = [{"name": "dA", "kind": "distance", "atoms": [1, 0]}, {"name": "dB", "kind": "distance", "atoms": [2, 0]},
           {"name": "x", "kind": "combine", "args": ["dA", "dB"], "coefficients": [c, -c], "powers": [2, 2]},
           {"name": "dC", "kind": "distance", "atoms": [3, 0]}, {"name": "dD", "kind": "distance", "atoms": [4, 0]},
           {"name": "y", "kind": "combine", "args": ["dC", "dD"], "coefficients": [c, -c], "powers": [2, 2]}]
    common = {"kind": "opes_metad", "barrier": 20.0, "temperature": 300.0, "grid_bin": [80], "grid_min": [-1.0],
              "grid_max": [1.0]}
    cfg = config_from_dict({"cvs": cvs, "biases": [dict(common, name="ox", cvs=["x"], sigma=[0.05], pace=50),
                                                   dict(common, name="oy", cvs=["y"], sigma=[0.04], pace=100)],
                            "sidecar": {"method": "composite", "update_stride": 2}})
    m = make_method("composite", cfg, {})
    rng = np.random.default_rng(7)
    for k in range(81):
        x = float(np.clip(rng.normal(-0.5 if k < 40 else 0.4, 0.15), -0.95, 0.95))
        y = float(np.clip(rng.normal(-0.3 if k < 50 else 0.3, 0.12), -0.95, 0.95))
        m.on_sample({"step": 50 * k, "sim_time_ps": 0.1 * k, "cv": [0.0, 0.0, x, 0.0, 0.0, y], "initial": k == 0,
                     "update": True, "walker": 0, "seq": k})
    ox, oy = m.comps["ox"], m.comps["oy"]
    assert len(ox.kernels) > 0 and len(oy.kernels) > 0 and ox.counter - 1 == 80 and oy.counter - 1 == 40
    kt = ox.kbt
    g = np.linspace(-1.0, 1.0, 4001)
    Fx = kt * 4.0 * (g ** 2 - 0.25) ** 2 / 0.0625 + kt * 1.0 * g
    Fy = kt * (g / 0.3) ** 2 + kt * 0.8 * g
    Vx, Vy = final_bias(ox, g[:, None]), final_bias(oy, g[:, None])
    n = 200_000

    def draw(F, V):
        lp = -(F + V) / kt
        p = np.exp(lp - lp.max())
        return g[rng.choice(len(g), size=n, p=p / p.sum())]
    x, y = draw(Fx, Vx), draw(Fy, Vy)
    A = ((g >= -1.0) & (g <= -0.1), (g >= -1.0) & (g <= 0.0))
    B = ((g >= 0.1) & (g <= 1.0), (g > 0.0) & (g <= 1.0))

    def zbox(inx, iny):
        return np.exp(-Fx[inx] / kt).sum() * np.exp(-Fy[iny] / kt).sum()
    exact = -kt * math.log(zbox(*B) / zbox(*A))
    d = os.path.join(BASE, "composite")
    cols = ["dA", "dB", "x", "dC", "dD", "y"]
    _write_run(d, cfg, "composite", m, np.column_stack([np.zeros(n), np.zeros(n), x, np.zeros(n), np.zeros(n), y]),
               cols)
    sA, sB = ("A", [("x", -1.0, -0.1), ("y", -1.0, 0.0)]), ("B", [("x", 0.1, 1.0), ("y", 1e-12, 1.0)])
    r = run([d], [sA, sB], discard=0.0, blocks=8, points=2)["runs"][0]
    # negative control: V_ox only
    lw = final_bias(ox, x[:, None]) / kt
    a, b = (x <= -0.1) & (y <= 0.0), (x >= 0.1) & (y > 0.0)
    w = np.exp(lw - lw.max())
    dg_x_only = -kt * math.log(w[b].sum() / w[a].sum())
    lw2 = (final_bias(ox, x[:, None]) + final_bias(oy, y[:, None])) / kt
    w2 = np.exp(lw2 - lw2.max())
    dg_both = -kt * math.log(w2[b].sum() / w2[a].sum())
    print(f"\n  composite ox+oy: opes_dg {r['dG']:.10f} vs numpy V_ox + V_oy {dg_both:.10f} kJ/mol (+- {r['block_se']:.4f}; "
          f"exact on the grid {exact:.4f}, kernels {r['kernels']}); negative control V_ox only {dg_x_only:.4f}")
    assert r["bias"] == "ox+oy" and r["kernels"] == {"ox": len(ox.kernels), "oy": len(oy.kernels)}
    assert abs(r["dG"] - dg_both) <= 1e-9 * max(1.0, abs(dg_both))
    assert abs(dg_x_only - r["dG"]) > 0.1   # V_oy is in the weights: 1e8 x the identity tolerance above


@pytest.mark.parametrize("periodic", [False, True])
def test_opes_export(tmp_path, periodic):
    """analysis.opes_export (TODOLIST 1215 H69): the frozen OPES bias reapplied as an external bias equals
    final_bias at every node (Catmull-Rom passes through the nodes; 1e-9 kJ/mol), 1-D non-periodic and 2-D with a
    periodic axis."""
    from om_sampling.analysis.opes_dg import final_bias
    from om_sampling.analysis.opes_export import export_grid
    from om_sampling.bias.reference import energy
    from om_sampling.spec.bias import BiasSpec
    cfg, name, m = _method("opes_metad", periodic)
    periods = {c.name: c.period for c in cfg.cvs}
    nodes = [24, 11] if periodic else [41]
    e = export_grid(m, nodes, periods, str(tmp_path / "v.npy"))
    b = BiasSpec(e["name"], "external", tuple(e["cvs"]), {k: e[k] for k in ("file", "grid_min", "grid_max")})
    v = np.load(tmp_path / "v.npy")
    assert list(v.shape) == nodes
    lo, hi = np.array(e["grid_min"]), np.array(e["grid_max"])
    worst = 0.0
    for idx in np.ndindex(*v.shape):
        x = [lo[k] + (hi[k] - lo[k]) * idx[k] / (nodes[k] if periods[e["cvs"][k]] > 0 else nodes[k] - 1)
             for k in range(len(nodes))]
        got = energy([b], dict(zip(e["cvs"], x)), periods)
        worst = max(worst, abs(got - float(final_bias(m, np.array([x]))[0])))
    print(f"  opes_export periodic={periodic}: max |external - V| at nodes {worst:.1e}")
    assert worst < 1e-9


def test_lowrank_opes_reweights_a_known_double_well(tmp_path):
    """lowrank_opes (2026-12-22): bias_values equals the method frame by frame; dG of a run whose frames are drawn from the analytic
    p(x) exp(-V/kT) with the run's own final V agrees with the exact dG"""
    from om_sampling.sidecar.methods.lowrank_opes import LowRankOPESMethod
    from om_sampling.spec import config_from_dict
    cfg = config_from_dict({"cvs": [{"name": "x", "kind": "distance", "atoms": [0, 1]}, {"name": "y", "kind": "distance", "atoms": [0, 2]}],
                            "biases": [{"name": "b", "kind": "lowrank_opes", "cvs": ["x", "y"], "barrier": 20.0, "temperature": 300.0, "pace": 10, "scale": 0.5,
                                        "freeze_after": 2000, "frame_every": 20, "rank": 4, "clusters": 2, "seed": 1}], "sidecar": {"method": "lowrank_opes"}})
    m = LowRankOPESMethod(cfg, {})
    kbt, rng = m.kbt, np.random.default_rng(5)
    F = lambda x, y: 8.0 * ((x / 0.5) ** 2 - 1) ** 2 + 4.0 * x + 0.5 * 40.0 * y * y                                  # noqa: E731
    gx, gy = np.meshgrid(np.linspace(-1, 1, 81), np.linspace(-1.2, 1.2, 41), indexing="ij")
    G = np.c_[gx.ravel(), gy.ravel()]
    e = F(gx, gy).ravel()

    def draw(n):
        p = np.exp(-(e + m.bias_values(G)) / kbt)
        return G[rng.choice(len(G), n, p=p / p.sum())]
    for k in range(300):
        m.on_sample({"step": 10 * (k + 1), "sim_time_ps": 0.02 * k, "cv": draw(1)[0].tolist(), "update": True, "initial": False})
    x = draw(8000)
    assert np.allclose(m.bias_values(x[:50]), [m.bias_and_derivatives(q)[0] for q in x[:50]], rtol=1e-12)
    assert np.ptp(m.bias_values(x)) > 5
    _write_run(str(tmp_path / "r"), cfg, "lowrank_opes", m, x, ["x", "y"])
    from om_sampling.analysis.opes_dg import parse_state, run
    r = run([str(tmp_path / "r")], [parse_state("A:x=-1,0"), parse_state("B:x=0.0000001,1")], discard=0.0, blocks=8)["runs"][0]
    p = np.exp(-e / kbt)
    exact = -kbt * np.log(p[G[:, 0] > 1e-7].sum() / p[G[:, 0] <= 0].sum())
    print(f"  lowrank_opes dG {r['dG']:.3f} +- {r['block_se']:.3f}, exact {exact:.3f}")
    assert abs(r["dG"] - exact) < 5 * r["block_se"] and r["kernels"] == 4
