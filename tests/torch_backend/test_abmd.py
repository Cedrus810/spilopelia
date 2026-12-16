"""abmd ratchet (2026-12-16, TODOLIST 1215 H17; spec/bias.py abmd, sidecar method abmd).

Energy: BiasSet vs bias.reference.energy for rho above / below rhomin (double: 1e4 eps64), dE/ds vs central
differences. Method: rhomin is the running minimum of (s - at)^2 over the samples; state / load continue it. api:
Harmonic2D (kx 40) particle starting at x = 0, abmd towards at = 0.5 (kappa 2e4 kJ/mol/nm^4), sidecar method abmd,
Reference, 20,000 steps: without the ratchet <x> = 0 (sd 0.25 nm); with it the last 20 % of the run sits near 0.5
(mean x > 0.35) and the Sidecar's final rhomin is below the starting rho 0.25.
"""
import json
import os

import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cpu]
EPS64 = np.finfo(np.float64).eps


def test_energy_vs_reference():
    from om_sampling.backends.torch.biasset import BiasSet
    from om_sampling.bias.reference import energy
    from om_sampling.spec.bias import BiasSpec
    from om_sampling.spec.cv import CVSpec
    cvs = [CVSpec("x", "distance", (0, 1), False), CVSpec("t", "torsion", (0, 1, 2, 3), False)]
    b = BiasSpec("ab", "abmd", ("x", "t"), {"kappa": [50.0, 20.0], "at": [0.3, 3.0]})
    bs = torch.jit.script(BiasSet([b], cvs))
    names = list(bs.param_names)
    assert names == ["ab_kappa_x", "ab_kappa_t", "ab_at_x", "ab_at_t", "ab_rhomin_x", "ab_rhomin_t"]
    rng = np.random.default_rng(1)
    worst, active = 0.0, 0
    for _ in range(200):
        x, t = rng.uniform(0, 1), rng.uniform(-np.pi, np.pi)
        rm = {"ab_rhomin_x": rng.uniform(0, 0.3), "ab_rhomin_t": rng.uniform(0, 2.0)}
        par = dict(b.global_parameters(), **rm)
        p = torch.tensor([par[n] for n in names], dtype=torch.float64)
        s = torch.tensor([x, t], dtype=torch.float64, requires_grad=True)
        e = bs(s, p)
        ref = energy([b], {"x": x, "t": t}, {"x": 0.0, "t": 2 * np.pi}, rm)
        active += ref > 0
        worst = max(worst, abs(float(e) - ref) / max(1.0, abs(ref)))
        g, = torch.autograd.grad(e, s)
        h = 1e-7
        fd = (energy([b], {"x": x + h, "t": t}, {"x": 0.0, "t": 2 * np.pi}, rm)
              - energy([b], {"x": x - h, "t": t}, {"x": 0.0, "t": 2 * np.pi}, rm)) / (2 * h)
        assert abs(float(g[0]) - fd) < 1e-5 * max(1.0, abs(fd))
    print(f"  abmd energy: {active}/200 active, |torch - numpy| rel {worst:.1e}")
    assert 20 < active < 200 and worst <= 1e4 * EPS64


def test_method_running_minimum():
    from om_sampling.sidecar.methods import make_method
    from om_sampling.spec import config_from_dict
    cfg = config_from_dict({"cvs": [{"name": "x", "kind": "distance", "atoms": [0, 1]}],
                            "biases": [{"name": "ab", "kind": "abmd", "cvs": ["x"], "kappa": 1.0, "at": 0.5}]})
    m = make_method("abmd", cfg, {})
    xs = [0.0, 0.2, 0.1, 0.4, 0.3, 0.45]
    got = []
    for k, x in enumerate(xs[:3]):
        m.on_sample({"step": k, "cv": [x], "update": True, "initial": k == 0})
        got.append(m.prepare(k)["ab_rhomin_x"])
    m2 = make_method("abmd", cfg, {})
    m2.load(json.loads(json.dumps(m.state())))
    for k, x in enumerate(xs[3:]):
        m2.on_sample({"step": k + 3, "cv": [x], "update": True, "initial": False})
        got.append(m2.prepare(k + 3)["ab_rhomin_x"])
    exp = np.minimum.accumulate([(x - 0.5) ** 2 for x in xs])
    assert np.allclose(got, exp, rtol=0, atol=1e-15)


def test_api_ratchet(tmp_path):
    from molink.runtime.sidecar_runner import read_checkpoint_state
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    raw = {"system": {"loader": "analytic", "model": "harmonic", "kx": 40.0, "positions": [[0.0, 0.0, 0.0]]},
           "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
           "biases": [{"name": "ab", "kind": "abmd", "cvs": ["x"], "kappa": 2.0e4, "at": 0.5}],
           "sidecar": {"method": "abmd", "update_stride": 1},
           "run": {"steps": 20000, "segment_steps": 20, "checkpoint_every": 100, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.002, "seed": 20261216}}
    d = tmp_path / "ab"
    Job.from_config(config_from_dict(raw), outdir=str(d)).run()
    lines = open(d / "colvar.dat").read().splitlines()
    f = lines[0].split()[2:]
    x = np.array([[float(v) for v in l.split()] for l in lines[1:]])[:, f.index("x")]
    tail = x[int(0.8 * len(x)):]
    st = read_checkpoint_state(os.path.join(str(d), "state.json"))
    rm = st["sidecar"]["state"]["lanes"]["method"]["method"]["rhomin"]["ab_rhomin_x"]
    print(f"  abmd api: <x> last 20 % {tail.mean():.3f}, final rhomin {rm:.4f}")
    assert tail.mean() > 0.35 and rm < 0.25
