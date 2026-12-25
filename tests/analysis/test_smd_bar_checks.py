"""analysis.smd_work --reverse: refusals and overlap diagnostics (2026-12-22, plan 12-16 ticket T140); hand-made runs."""
import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]
END, N = 200, 20


def _write(d, a, b, seed=0, stop=END, temp=300.0, kappa=500.0, segment=N):
    from om_sampling.spec.config import config_from_dict, dump_config
    d.mkdir()
    dump_config(config_from_dict({
        "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
        "biases": [{"name": "us", "kind": "harmonic", "cvs": ["x"], "kappa": kappa, "at": a,
                    "update_schedule": [{"step": 0, "at": [a]}, {"step": END, "at": [b]}]}],
        "run": {"steps": END, "segment_steps": segment, "temperature_K": temp}}), str(d / "config.resolved.yaml"))
    rng = np.random.default_rng(seed)
    s = np.arange(0, stop + 1, segment)
    x = a + (b - a) * s / END * 0.9 + rng.normal(0, 0.05, len(s))
    with open(d / "colvar.dat", "w") as fh:
        fh.write("#! FIELDS step time_ps bias_version x\n")
        for i, v in zip(s, x):
            fh.write(f"{i} {i * 0.002} 0 {float(v)!r}\n")
    return str(d)


def test_refusals(tmp_path):
    from om_sampling.analysis.smd_work import run
    f = [_write(tmp_path / f"f{k}", 0.0, 0.3, k) for k in range(3)]
    r = [_write(tmp_path / f"r{k}", 0.3, 0.0, 10 + k) for k in range(3)]
    ok = run(f, bootstrap=50, reverse=r)
    assert ok["complete"] and ok["bar"]["n_R"] == 3 and 0 <= ok["bar"]["overlap"] <= 1
    lo, hi = ok["bar"]["dF_ci95"]
    assert lo <= hi and ok["bar"]["second_law_bounds"][1] == pytest.approx(np.mean(ok["work_final"]))
    cases = {"stops at step 180": dict(a=0.3, b=0.0, stop=180), "backwards": dict(a=0.3, b=0.01),
             "temperature": dict(a=0.3, b=0.0, temp=310.0), "kappa": dict(a=0.3, b=0.0, kappa=400.0),
             "segment_steps": dict(a=0.3, b=0.0, segment=40)}
    for k, (msg, kw) in enumerate(cases.items()):
        with pytest.raises(ValueError, match=msg):
            run(f, bootstrap=0, reverse=r[:2] + [_write(tmp_path / f"bad{k}", **kw)])
    with pytest.raises(ValueError, match="backwards"):                # the forward runs again as "reverse"
        run(f, bootstrap=0, reverse=[_write(tmp_path / "same", 0.0, 0.3, 5)])
    with pytest.raises(ValueError, match="listed twice"):
        run(f + [f[0]], bootstrap=0)
    short = _write(tmp_path / "short", 0.0, 0.3, 7, stop=160)
    part = run(f + [short], bootstrap=0)                              # forward only: common length, marked
    assert not part["complete"] and part["series"][-1]["step"] == 160
    with pytest.raises(ValueError, match="forward runs stop"):
        run(f + [short], bootstrap=0, reverse=r)


def test_overlap():
    from om_sampling.analysis.smd_work import bar, overlap
    kt, rng = 2.494, np.random.default_rng(0)
    out = []
    for s in (0.01, 2.0, 12.0):                                       # sd of the work in kT; Crooks-consistent Gaussians
        w = s * kt
        wf, wr = rng.normal(5 + w * w / (2 * kt), w, 4000), rng.normal(-5 + w * w / (2 * kt), w, 4000)
        out.append(overlap(wf, wr, bar(wf, wr, kt), kt))
    assert out[0] == pytest.approx(1.0, abs=1e-3) and 0.1 < out[1] < 0.9 and out[2] < 1e-3
