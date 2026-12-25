"""runtime.adcg / bias.adcg (2026-12-22): the determinant repulsion's gradient; replica at strength 0 free of force; the runner's kicks equal
that gradient at the current positions; resumed run = uninterrupted run row for row; refusals. Sampling correctness on the analytic double
well: experiments/2026-12-22_adcg_runtime (long)."""
import json

import numpy as np
import pytest
import yaml

from om_sampling.bias.adcg import log_det, log_det_gradient

pytestmark = [pytest.mark.cpu]


def test_gradient_bounds_and_free_replica():
    rng = np.random.default_rng(1)
    c = np.array([0.0, 0.5, 0.7, 0.9, 0.95])
    Z = np.c_[rng.normal(0, 0.4, 5), rng.uniform(-np.pi, np.pi, 5)]
    Z[1, 1], Z[2, 1] = np.pi - 0.05, -np.pi + 0.05                 # neighbours across the wrap
    l, per = [0.5, 0.8], [0.0, 2 * np.pi]
    v, g = log_det_gradient(Z, c, l, per)
    assert v == pytest.approx(log_det(Z, c, l, per)) and np.log(1 - c ** 2).sum() <= v <= 0
    fd = np.zeros_like(Z)
    for i in np.ndindex(Z.shape):
        d = np.zeros_like(Z)
        d[i] = 1e-6
        fd[i] = (log_det(Z + d, c, l, per) - log_det(Z - d, c, l, per)) / 2e-6
    assert np.abs(fd - g).max() < 1e-8 and np.all(g[0] == 0) and np.abs(g[1:]).max() > 0.1
    W = Z.copy()
    W[2, 1] += 2 * np.pi
    assert log_det(W, c, l, per) == pytest.approx(v, abs=1e-12)
    same = np.zeros((5, 2))                                         # every replica on one point: the lower end of what M allows, still finite
    assert np.isfinite(log_det(same, c, l, per)) and np.allclose(log_det_gradient(same, c, l, per)[1], 0)


def _cfg(tmp_path, name="a", steps=200, **kw):
    a = {"cvs": ["x"], "length": 0.4, "strengths": [0.0, 0.6, 0.9], "alpha": 8.0, "exchange_every": 20, "seed": 3}
    a.update(kw)
    raw = {"system": {"loader": "analytic", "model": "doublewell", "positions": [[-0.5, 0.0, 0.0]]},
           "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False},
                   {"name": "y", "kind": "position", "atoms": [0], "component": "y", "pbc": False}],
           "biases": [], "adcg": a,
           "run": {"steps": steps, "segment_steps": 10, "checkpoint_every": 2, "platform": "Reference", "temperature_K": 300.0, "friction_per_ps": 10.0,
                   "timestep_ps": 0.004, "mts_slow_every": 2, "seed": 20261222}}
    p = tmp_path / f"{name}.yaml"
    p.write_text(yaml.safe_dump(raw))
    return str(p)


def test_run_resume_and_slot_zero(tmp_path):
    from om_sampling.analysis.opes_dg import read_colvar
    from om_sampling.runtime.adcg import ADCG
    cfg = _cfg(tmp_path)
    r = ADCG(cfg, str(tmp_path / "a")).run()
    ADCG(cfg, str(tmp_path / "b")).run(80)
    for f in ("slot0/colvar.dat", "replica_slots.dat"):              # rows of an interrupted stretch
        with open(tmp_path / "b" / f, "a") as fh:
            fh.write("999 9 9 9 9\n")
    r2 = ADCG(cfg, str(tmp_path / "b")).run()
    for f in ("slot0/colvar.dat", "slot1/colvar.dat", "slot2/colvar.dat", "replica_slots.dat"):
        assert (tmp_path / "a" / f).read_text() == (tmp_path / "b" / f).read_text()
    assert r == r2 and r["rounds"] == 10 and sum(r["rounds_at_strength_0"]) == 10 and r["acceptance"] > 0 and r["mean_log_det"] < 0
    names, d = read_colvar(str(tmp_path / "a" / "slot0" / "colvar.dat"))
    assert names == ["step", "time_ps", "replica", "x", "y"] and len(d) == 21 and d[-1, 1] == pytest.approx(0.8)
    kept = yaml.safe_load((tmp_path / "a" / "slot0" / "config.resolved.yaml").read_text())
    assert not kept["biases"] and "adcg" not in kept
    assert sorted(p.name for p in (tmp_path / "a" / "checkpoint").iterdir()) == ["rep0_200.chk", "rep1_200.chk", "rep2_200.chk", "state.json"]
    with pytest.raises(ValueError, match="other adcg options"):
        ADCG(_cfg(tmp_path, "c", alpha=2.0), str(tmp_path / "b")).run()


def test_kick_is_the_gradient_at_the_current_positions(tmp_path):
    """no friction change needed: the slopes set before each step are dU/dz at the replicas' positions of that moment, and the slow
    force on the particle is minus the slope"""
    import openmm.unit as u
    from om_sampling.runtime.adcg import ADCG, KB
    a = ADCG(_cfg(tmp_path, steps=1), str(tmp_path / "k"))
    a._contexts()
    for k, x in enumerate((-0.5, -0.45, -0.2)):
        a.ctx[k].setPositions([[x, 0.1 * k, 0.0]] * a.job.system.getNumParticles())
    build, seen = a._contexts, {}
    a._contexts = lambda: None
    a.run(1)
    for k, c in enumerate(a.ctx):
        seen[k] = c.getParameter(a.slopes[0])
    _, g = log_det_gradient(np.array([[-0.5], [-0.45], [-0.2]]), np.array([0.0, 0.6, 0.9]), [0.4], [0.0])
    want = -8.0 * KB * 300.0 * g[:, 0]
    assert build is not None and [seen[k] for k in range(3)] == pytest.approx(want.tolist(), abs=1e-9) and seen[0] == 0 and seen[1] > 0 > seen[2]
    st = a.ctx[1].getState(getForces=True, groups={a.ro["mts_slow_group"]})
    assert st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)[0, 0] == pytest.approx(-seen[1], rel=1e-5)


def test_refusals(tmp_path):
    from om_sampling.runtime.adcg import ADCG
    for kw, msg in (({"strengths": [0.1, 0.5]}, "the first 0"), ({"strengths": [0.0, 1.0]}, "all < 1"), ({"cvs": ["q"]}, "must name CVs"), ({"exchange_every": 15}, "must divide"),
                    ({"length": [0.1, 0.2]}, "one per cv"), ({"threads": 2}, "only on CUDA"), ({"strength": 1}, "unknown keys")):
        with pytest.raises(ValueError, match=msg):
            ADCG(_cfg(tmp_path, "bad", **kw), str(tmp_path / "bad"))
    a = ADCG(_cfg(tmp_path, "lad", strengths={"min": 0.5, "max": 0.9, "num": 5}), str(tmp_path / "lad"))
    assert a.o["strengths"] == pytest.approx([0, 0.5, 0.5 + 0.4 / 3, 0.5 + 0.8 / 3, 0.9])
