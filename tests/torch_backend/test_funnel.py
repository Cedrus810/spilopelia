"""funnel restraint (2026-12-15, TODOLIST 1215; spec/bias.py funnel).

Energy: TorchScript BiasSet vs bias.reference.energy and analysis.opes_dg.static_energy on (z, r) points in the cone,
the cylinder and inside (double: tolerance 1e4 eps64 |E|, the G0 rule); dE/d(z, r) vs central differences of the
reference (h 1e-7; the energy is C1 at the wall, points within 1e-5 of a kink are skipped). Spec refusals. api: a free
particle (weak confinement k 5) with fixed axis anchors at the origin and (0, 0, 1), CVs axis_projection proj / ext,
funnel r_cyl 0.1, z_cc 0.5, alpha 0.5, kappa 5000: r - R(z) stays below 0.15 nm (~7 x sqrt(kT / kappa)) and the
restraint is touched (some frame within 0.03 nm of the wall).
"""
import math

import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cpu]
EPS64 = np.finfo(np.float64).eps
P = {"kappa": 300.0, "z_cc": 0.8, "alpha": 0.4, "r_cyl": 0.15}


def _spec():
    from om_sampling.spec.bias import BiasSpec
    from om_sampling.spec.cv import CVSpec
    cvs = [CVSpec("z", "distance", (0, 1), False), CVSpec("r", "distance", (1, 2), False)]
    return cvs, BiasSpec("fn", "funnel", ("z", "r"), dict(P))


def test_energy_and_gradient_vs_reference():
    from om_sampling.analysis.opes_dg import static_energy
    from om_sampling.backends.torch.biasset import BiasSet
    from om_sampling.bias.reference import energy
    from om_sampling.spec.config import Config
    cvs, b = _spec()
    bs = torch.jit.script(BiasSet([b], cvs))
    params = torch.tensor([P["kappa"]], dtype=torch.float64)
    rng = np.random.default_rng(2)
    pts = np.column_stack([rng.uniform(-0.5, 1.5, 400), rng.uniform(0.0, 1.0, 400)])
    E_t, E_n, worst_g, active = [], [], 0.0, 0
    for z, r in pts:
        s = torch.tensor([z, r], dtype=torch.float64, requires_grad=True)
        e = bs(s, params)
        E_t.append(float(e))
        ref = energy([b], {"z": z, "r": r}, {"z": 0.0, "r": 0.0})
        E_n.append(ref)
        R = P["r_cyl"] + max(P["z_cc"] - z, 0) * math.tan(P["alpha"])
        if abs(r - R) < 1e-5 or abs(z - P["z_cc"]) < 1e-5:
            continue
        active += r > R
        g, = torch.autograd.grad(e, s)
        h = 1e-7
        fd = [(energy([b], {"z": z + h, "r": r}, {}) - energy([b], {"z": z - h, "r": r}, {})) / (2 * h),
              (energy([b], {"z": z, "r": r + h}, {}) - energy([b], {"z": z, "r": r - h}, {})) / (2 * h)]
        worst_g = max(worst_g, float(np.abs(g.numpy() - fd).max()) / max(1.0, float(np.abs(fd).max())))
    E_t, E_n = np.array(E_t), np.array(E_n)
    U, _ = static_energy(Config([*cvs], [b]), ["z", "r"], pts)
    dE = np.abs(E_t - E_n).max()
    print(f"  funnel: {active} active of {len(pts)}; |torch - numpy| {dE:.1e}; |opes_dg - numpy| "
          f"{np.abs(U - E_n).max():.1e}; |autograd - FD| rel {worst_g:.1e}")
    assert 50 < active < 350
    assert dE <= 1e4 * EPS64 * max(1.0, np.abs(E_n).max())
    assert np.abs(U - E_n).max() <= 1e4 * EPS64 * max(1.0, np.abs(E_n).max())
    assert worst_g < 1e-6


def test_spec_refusals():
    from om_sampling.spec.bias import BiasSpec
    with pytest.raises(ValueError, match="cvs"):
        BiasSpec("fn", "funnel", ("z",), dict(P))
    with pytest.raises(ValueError, match="alpha"):
        BiasSpec("fn", "funnel", ("z", "r"), dict(P, alpha=2.0))
    with pytest.raises(ValueError, match="exactly"):
        BiasSpec("fn", "funnel", ("z", "r"), dict(P, at=0.1))
    with pytest.raises(ValueError, match="update_schedule"):
        BiasSpec("fn", "funnel", ("z", "r"), dict(P), update_schedule=({"step": 0, "kappa": [1.0, 1.0]},))


def test_api_particle_stays_in_funnel(tmp_path):
    import openmm as mm
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    system = mm.System()
    for m in (0.0, 0.0, 12.0):                     # two fixed anchors (mass 0) and the free particle
        system.addParticle(m)
    conf = mm.CustomExternalForce("2.5*(x*x+y*y+(z-0.5)*(z-0.5))")
    conf.addParticle(2, [])
    system.addForce(conf)
    fp = {"kappa": 5000.0, "z_cc": 0.5, "alpha": 0.5, "r_cyl": 0.1}
    raw = {"cvs": [{"name": "z", "kind": "axis_projection", "atoms": [0, 1, 2], "component": "proj", "pbc": False},
                   {"name": "r", "kind": "axis_projection", "atoms": [0, 1, 2], "component": "ext", "pbc": False}],
           "biases": [dict({"name": "fn", "kind": "funnel", "cvs": ["z", "r"]}, **fp)],
           "run": {"steps": 20000, "segment_steps": 20, "checkpoint_every": 100, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 5.0, "timestep_ps": 0.002, "seed": 20261215}}
    d = tmp_path / "fn"
    Job.from_config(config_from_dict(raw), system=system, positions=[[0, 0, 0], [0, 0, 1.0], [0.02, 0.0, 0.5]],
                    outdir=str(d)).run()
    lines = open(d / "colvar.dat").read().splitlines()
    f = lines[0].split()[2:]
    rows = np.array([[float(v) for v in l.split()] for l in lines[1:]])
    z, r = rows[:, f.index("z")], rows[:, f.index("r")]
    R = fp["r_cyl"] + np.maximum(fp["z_cc"] - z, 0) * math.tan(fp["alpha"])
    print(f"  api funnel: z in [{z.min():.2f}, {z.max():.2f}], max(r - R) {np.max(r - R):.3f} nm")
    assert np.max(r - R) < 0.15 and np.max(r - R) > -0.03
