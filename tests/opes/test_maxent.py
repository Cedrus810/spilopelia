"""Sidecar method maxent (2026-12-16, TODOLIST 1215 H113) vs PLUMED MAXENT (`plumed driver --noatoms` replay,
diagnostics.maxent_replay): the multipliers after every update and the total work, for EQUAL, INEQUAL>, GAUSSIAN and
LAPLACE error models, two CVs, and the TSTART / TEND average. PLUMED prints <arg>_coupling (the raw multiplier, not
converted by TYPE) and work from calculate(), i.e. one update behind: compared with a one-row shift.

Bound (rounding, derived): each update is a handful of double operations on the same doubles in the same order
(PLUMED's time = step x timestep, ours the same product), so each multiplier carries at most ~4 eps of
max(1, |l|) per update, accumulated over n updates: 4 n eps max(1, max |l|); the work likewise with the CV scale.
Also: prepare() gives kT conv(l) as the linear bias's kappa; state round trip; refusals.
"""
import os

import numpy as np
import pytest

from conftest import EPS64, OUT
from om_sampling.diagnostics.plumed_driver import maxent_replay
from om_sampling.sidecar.methods.maxent import KB, MaxEntMethod
from om_sampling.spec import config_from_dict

pytestmark = [pytest.mark.plumed]
PACE, DT, T = 100, 0.002, 300.0
CASES = {
    "equal": (1, {"kappa": 0.5, "tau": 2.0}, [0.4]),
    "ineq": (1, {"kappa": 0.8, "tau": 1.0, "type": "INEQUAL>"}, [0.6]),
    "gauss2": (2, {"kappa": [0.5, 0.3], "tau": [2.0, 5.0], "error_type": "GAUSSIAN", "sigma": 0.2}, [0.4, 0.9]),
    "laplace": (1, {"kappa": 0.5, "tau": 2.0, "error_type": "LAPLACE", "sigma": 0.3, "alpha": 2.0}, [0.3]),
    "average": (1, {"kappa": 0.5, "tau": 2.0, "tstart": 20.0, "tend": 40.0}, [0.4]),
}


def _cfg(d, opts, at):
    cvs = [{"name": "d1", "kind": "distance", "atoms": [0, 1]}, {"name": "d2", "kind": "distance", "atoms": [2, 3]}][:d]
    b = {"name": "lin", "kind": "linear", "cvs": [c["name"] for c in cvs], "kappa": [0.0] * d, "at": at}
    return config_from_dict({"cvs": cvs, "biases": [b], "sidecar": {"method": "maxent"},
                             "run": {"temperature_K": T}}), dict(opts, bias="lin")


def _walk(n, d, seed):
    rng = np.random.default_rng(seed)
    x = np.empty((n, d))
    x[0] = 0.8
    for k in range(1, n):
        x[k] = np.clip(x[k - 1] + rng.normal(0, 0.05, d), 0.1, 1.5)
    return x


@pytest.mark.parametrize("name", sorted(CASES))
def test_maxent_matches_plumed(name):
    d, opts, at = CASES[name]
    cfg, o = _cfg(d, opts, at)
    n = 300
    cv = _walk(n, d, seed=60 + len(name))
    m = MaxEntMethod(cfg, {"maxent": o})
    lam, work = [], []
    for k in range(n):
        m.on_sample({"step": k * PACE, "sim_time_ps": k * PACE * DT, "cv": list(cv[k]), "update": True,
                     "initial": k == 0})
        lam.append(list(m.lam))                     # raw multipliers: PLUMED's <arg>_coupling is lambda unconverted
        work.append(sum(m.work))
    lam, work = np.array(lam), np.array(work)
    per = lambda v: list(v) if isinstance(v, list) else [v] * d
    pl = maxent_replay(os.path.join(OUT, "maxent", name), [k * PACE for k in range(n)], [k * PACE * DT for k in range(n)],
                       cv, ["d1", "d2"][:d], [0.0] * d, at, per(opts["kappa"]), per(opts["tau"]), PACE, DT, T,
                       opts.get("type", "EQUAL"), opts.get("error_type"), opts.get("sigma"), opts.get("alpha"),
                       opts.get("tstart"), opts.get("tend"))
    # PLUMED sets <arg>_coupling and work in calculate(), before that step's update(): its row k shows the state after
    # the update of step k - 1 (row 0: the initial 0)
    pc, pw = pl["coupling"][1:], pl["work"][1:]
    assert np.all(pl["coupling"][0] == 0.0)
    lam, work = lam[:-1], work[:-1]
    tol_l = 4 * n * EPS64 * max(1.0, float(np.abs(lam).max()))
    tol_w = 4 * n * EPS64 * max(1.0, float(np.abs(lam).max())) * max(1.0, float(np.abs(cv).max())) * n
    dl, dw = float(np.abs(pc - lam).max()), float(np.abs(pw - work).max())
    print(f"\n{name}: final lambda {lam[-1]} (PLUMED {pc[-1]}); max dl {dl:.1e} (bound {tol_l:.1e}), "
          f"max dwork {dw:.1e} (bound {tol_w:.1e})")
    assert dl <= tol_l and dw <= tol_w
    p = m.prepare(0)
    assert all(abs(p[f"lin_kappa_{c}"] - KB * T * m.conv(m.lam[i])) < 1e-15 for i, c in enumerate(["d1", "d2"][:d]))
    m2 = MaxEntMethod(cfg, {"maxent": o})
    m2.load(m.state())
    assert m2.lam == m.lam and m2.work == m.work


def test_maxent_refusals():
    cfg, o = _cfg(1, {"kappa": 0.5, "tau": 2.0}, [0.4])
    with pytest.raises(ValueError, match="linear bias"):
        MaxEntMethod(cfg, {"maxent": dict(o, bias="nope")})
    with pytest.raises(ValueError, match="tau"):
        MaxEntMethod(cfg, {"maxent": {"bias": "lin", "kappa": 0.5}})
    with pytest.raises(ValueError, match="error_type"):
        MaxEntMethod(cfg, {"maxent": dict(o, error_type="CAUCHY", sigma=0.1)})


def test_maxent_api_end_to_end(tmp_path):
    """Through the runtime (analytic harmonic kx 40, linear bias lin on x at 0.1, Reference, 40,000 steps): wiring and
    sign. The multiplier is negative (target above the unbiased mean 0; the exact fixed point -0.1 kx / kT = -1.60 is
    approached slowly with the decaying rate: -0.97 measured here); replaying the run's own Sidecar samples
    (samples.jsonl) through a fresh MaxEntMethod gives the stored multiplier exactly; the second-half <x> is above 0 by
    more than 3 block standard errors (measured 6.6)."""
    from molink.runtime.sidecar_runner import read_checkpoint_state
    from om_sampling.runtime.api import Job
    kx = 40.0
    raw = {"system": {"loader": "analytic", "model": "harmonic", "kx": kx, "positions": [[0.0, 0.0, 0.0]]},
           "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
           "biases": [{"name": "lin", "kind": "linear", "cvs": ["x"], "kappa": 0.0, "at": 0.1}],
           "sidecar": {"method": "maxent", "update_stride": 1,
                       "maxent": {"bias": "lin", "kappa": 0.5, "tau": 2.0}},
           "run": {"steps": 40000, "segment_steps": 20, "checkpoint_every": 100, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.004, "seed": 20261216}}
    d = tmp_path / "me"
    Job.from_config(config_from_dict(raw), outdir=str(d)).run()
    lines = open(d / "colvar.dat").read().splitlines()
    f = lines[0].split()[2:]
    x = np.array([[float(v) for v in l.split()] for l in lines[1:]])[:, f.index("x")]
    st = read_checkpoint_state(os.path.join(str(d), "state.json"))
    lam = st["sidecar"]["state"]["lanes"]["method"]["method"]["maxent"]["lam"][0]
    exact = -0.1 * kx / (KB * 300.0)
    h = x[len(x) // 2:]
    blocks = np.array([b.mean() for b in np.array_split(h, 8)])
    se = blocks.std(ddof=1) / np.sqrt(8)
    import json
    cfg = config_from_dict(raw)
    m = MaxEntMethod(cfg, raw["sidecar"])
    for ln in open(d / "sidecar" / "samples.jsonl"):
        m.on_sample(json.loads(ln))
    print(f"  maxent api: lambda {lam:.3f} (fixed point {exact:.3f}; replay {m.lam[0]:.3f}), <x> second half "
          f"{h.mean():.4f} +- {se:.4f}")
    assert lam < 0 and m.lam[0] == lam and h.mean() > 3 * se
