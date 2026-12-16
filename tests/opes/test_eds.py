"""Sidecar method eds (2026-12-16, TODOLIST 1215 H34; PLUMED EDS gradient-descent form) on a linear bias.

Method level, exact sampling: for U = 0.5 kx x^2 (kx 40, 300 K) plus E = alpha (x - 0.1), samples are iid normal with
mean -alpha / kx and variance kT / kx, so the coupling that puts <x> at 0.1 is alpha* = -kx 0.1 = -4 kJ/mol/nm. Six
seeds, 400 cycles each (period 50, range 1 kT): the coupling averaged over the last quarter of each run must match
alpha* within 4 standard errors over the seeds (the seed-to-seed spread includes the coupling's own AdaGrad noise). State round trip: a run split in two via state()/load() equals one run.
End to end (api, Reference, 20000 steps): the coupling sent to the TorchForce moves negative and <x> moves above 0.
"""
import json
import os

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]
KT = 0.0083144626 * 300.0
KX = 40.0


def _cfg(kappa=0.0, at=0.1):
    from om_sampling.spec import config_from_dict
    return config_from_dict({
        "system": {"loader": "analytic", "model": "harmonic", "kx": KX},
        "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
        "biases": [{"name": "lin", "kind": "linear", "cvs": ["x"], "kappa": kappa, "at": at}],
        "run": {"steps": 10, "temperature_K": 300.0, "platform": "Reference"}})


OPTS = {"eds": {"bias": "lin", "period": 50, "range": 1.0}}


def _drive(m, rng, n):
    out = []
    for k in range(n):
        a = m.prepare(k)["lin_kappa_x"]
        m.on_sample({"step": k, "cv": [rng.normal(-a / KX, np.sqrt(KT / KX))], "update": True, "initial": k == 0})
        out.append(a)
    return np.array(out)


def test_converges_to_exact_coupling():
    from om_sampling.sidecar.methods import make_method
    tails = []
    for seed in range(1, 7):
        m = make_method("eds", _cfg(), OPTS)
        a = _drive(m, np.random.default_rng(seed), 400 * 100)
        tails.append(a[3 * len(a) // 4:].mean())
    tails = np.array(tails)
    se = tails.std(ddof=1) / np.sqrt(len(tails))
    print(f"  eds: tail coupling {tails.mean():.3f} (exact -4), se {se:.3f}")
    assert abs(tails.mean() + 4.0) < 4 * se


def test_state_round_trip():
    from om_sampling.sidecar.methods import make_method
    m = make_method("eds", _cfg(), OPTS)
    rng = np.random.default_rng(7)
    a = _drive(m, rng, 5000)
    m2 = make_method("eds", _cfg(), OPTS)
    rng2 = np.random.default_rng(7)
    b1 = _drive(m2, rng2, 2345)
    m3 = make_method("eds", _cfg(), OPTS)
    m3.load(json.loads(json.dumps(m2.state())))
    b2 = _drive(m3, rng2, 5000 - 2345)
    assert np.array_equal(a, np.concatenate([b1, b2]))


def test_refusals():
    from om_sampling.sidecar.methods import make_method
    with pytest.raises(ValueError, match="linear bias"):
        make_method("eds", _cfg(), {"eds": {"bias": "nope", "period": 50}})
    with pytest.raises(ValueError, match="scale"):
        make_method("eds", _cfg(at=0.0), {"eds": {"bias": "lin", "period": 50}})


def test_api_end_to_end(tmp_path):
    from molink.runtime.sidecar_runner import read_checkpoint_state
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    raw = {"system": {"loader": "analytic", "model": "harmonic", "kx": KX, "positions": [[0.0, 0.0, 0.0]]},
           "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
           "biases": [{"name": "lin", "kind": "linear", "cvs": ["x"], "kappa": 0.0, "at": 0.1}],
           "sidecar": {"method": "eds", "update_stride": 1, "eds": {"bias": "lin", "period": 20, "range": 1.0}},
           "run": {"steps": 20000, "segment_steps": 20, "checkpoint_every": 100, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.004, "seed": 20261216}}
    d = tmp_path / "eds"
    Job.from_config(config_from_dict(raw), outdir=str(d)).run()
    lines = open(d / "colvar.dat").read().splitlines()
    f = lines[0].split()[2:]
    x = np.array([[float(v) for v in l.split()] for l in lines[1:]])[:, f.index("x")]
    st = read_checkpoint_state(os.path.join(str(d), "state.json"))
    q = st["sidecar"]["state"]["lanes"]["method"]["method"]["eds"]["lin_kappa_x"]
    print(f"  eds api: coupling {q['current']:.3f} after {q['updates']} updates, <x> last half {x[len(x)//2:].mean():.3f}")
    assert q["updates"] >= 5 and q["current"] < 0 and x[len(x) // 2:].mean() > 0
