"""analysis.metad_reweight (2026-12-15, TODOLIST 1215 H4): well-tempered MetaD c(t) reweighting.

api run: analytic DoubleWell2D (barrier 8 kJ/mol, minima at x = +-0.5; exact F(x) = 8 ((x/0.5)^2 - 1)^2, symmetric so
ΔG(x > 0 vs x < 0) = 0), WT-MetaD on x (height 1.2, sigma 0.05, biasfactor 6, pace 100 steps), Reference platform,
60,000 steps of 2 fs, two seeds. Checks: c(t) is 0 before the first hill and finite after; ΔG within 4 block standard
errors of 0 (+0.3 kJ/mol); F(x) on [-0.65, 0.65] within 3.0 kJ/mol of the exact shape (both mean-shifted over the
bins). Noise measured when this test was written (both seeds): per-bin deviations scatter with rms ~0.8 kJ/mol and
max ~1.5 over 26 bins, signs random; 3.0 ~ 4 x that rms. dG then: -1.20 +- 0.55 and -0.67 +- 0.45.
"""
import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]


def _run(tmp_path, seed):
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    raw = {"system": {"loader": "analytic", "model": "doublewell"},
           "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
           "biases": [{"name": "m", "kind": "metad", "cvs": ["x"], "sigma": 0.05, "height": 1.2, "pace": 100,
                       "biasfactor": 6.0, "temperature": 300.0, "grid_min": -1.2, "grid_max": 1.2, "grid_bin": 240}],
           "sidecar": {"method": "metad", "update_stride": 1},
           "run": {"steps": 60000, "segment_steps": 100, "checkpoint_every": 100, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.002, "seed": seed}}
    d = tmp_path / f"m{seed}"
    Job.from_config(config_from_dict(raw), outdir=str(d)).run()
    return str(d)


@pytest.mark.parametrize("seed", [1, 2])
def test_metad_c_t_reweighting(tmp_path, seed):
    from om_sampling.analysis.metad_reweight import run
    from om_sampling.models import DoubleWell2D
    from om_sampling.analysis.opes_dg import parse_state
    d = _run(tmp_path, seed)
    r = run(d, "x", bins=26, rng=(-0.65, 0.65), discard=0.2,
            states=[parse_state("L:x=-2,0"), parse_state("R:x=0,2")])
    c = np.array([v for _, v in r["c_t"]])
    assert c[0] == 0.0 and np.all(np.isfinite(c)) and c[-1] > 0
    dg = r["dG"]
    x = np.array(r["bins"])
    F = np.array([np.nan if v is None else v for v in r["F"]])
    ex = DoubleWell2D().exact_fes_x(x)
    ok = np.isfinite(F)
    dF = (F - ex)[ok] - np.mean((F - ex)[ok])
    print(f"  seed {seed}: hills {r['hills']}, c(t_end) {c[-1]:.2f}, dG {dg['dG']:.2f} +- {dg['block_se']:.2f}, "
          f"max|F - exact| {np.abs(dF).max():.2f} kJ/mol on {ok.sum()} bins")
    assert abs(dg["dG"]) < 4 * dg["block_se"] + 0.3
    assert ok.sum() == 26 and np.abs(dF).max() < 3.0
