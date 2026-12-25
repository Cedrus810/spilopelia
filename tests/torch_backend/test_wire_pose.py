"""water_wire and ligand_pose (backends/torch/wire.py, cv/pose.py; 2026-12-23, TODOLIST 16, 17): scripted torch vs the numpy reference, forces vs central
differences of the scripted module, limits, symmetry, refusals; CUDA + graphs = Reference."""
import heapq

import numpy as np
import pytest
import torch

EPS64 = np.finfo(np.float64).eps
BOX = np.array([[2.4, 0, 0], [0.3, 2.5, 0], [-0.2, 0.4, 2.6]])
N = 36
W = tuple(range(12, N))
PARKED = np.array([0, 1.1, 0]) + 0.04 * np.arange(N - 12)[:, None] * [1, 0, 0]      # waters out of the way
LIG = (6, 7, 8, 9, 10, 11)
RING = ((0, 1, 2, 3, 4, 5), (0, 5, 4, 3, 2, 1))          # a two-fold turn of a six-ring about the axis through 0 and 3


def _spec(name, kind, atoms, **p):
    from om_sampling.spec.cv import CVSpec
    return CVSpec(name, kind, atoms, True, p)


def _ref(seed=0):
    a = np.arange(6) * np.pi / 3
    ring = np.column_stack([0.6 + 0.14 * np.cos(a), 0.3 + 0.14 * np.sin(a), 0.1 * a]) + np.random.default_rng(seed).normal(0, 0.02, (6, 3))
    return tuple(tuple(float(v) for v in r) for r in ring)


def _cvs(which="all"):
    from om_sampling.cv import resolve
    t = dict(r_on=0.3, r_off=0.5)
    L = (0, (1, 2), 3, LIG)
    w = [_spec("w", "water_wire", (0, (1, 2), W), **t), _spec("w3", "water_wire", (0, (1, 2), W), max_links=3, beta=30.0, smooth=0.03, hop=0.05, r0=0.3, **t)]
    p = [_spec("ax", "ligand_pose", L, component="axial"), _spec("ra", "ligand_pose", L, component="radial"),
         _spec("co", "ligand_pose", L, component="cosine", vector=(0, 3)), _spec("c2", "ligand_pose", L, component="cosine2", vector=(1, 4)),
         _spec("rm", "ligand_pose", L, component="rmsd", reference=_ref()), _spec("rs", "ligand_pose", L, component="rmsd", reference=_ref(), permutations=RING, sharpness=30.0),
         _spec("ms", "ligand_pose", L, component="msd", reference=_ref(), permutations=RING)]
    return resolve({"all": w + p, "wire": w, "pose": p}[which], None, N)


def _frame(seed):
    r = np.random.default_rng(seed)
    x = r.normal(0, 0.15, (N, 3))
    x[0], x[1], x[2] = [-0.55, 0, 0], [0.5, 0.05, 0], [0.6, -0.05, 0]
    x[3] = [0.1, 0.5, 0.1]
    x[6:12] = np.array([0.1, 0.1, 0.3]) + 0.14 * np.array([[np.cos(a), np.sin(a), 0.1 * a] for a in np.arange(6) * np.pi / 3]) + r.normal(0, 0.02, (6, 3))
    x[12:] = r.uniform([-0.8, -0.45, -0.45], [0.8, 0.45, 0.45], (24, 3))
    return x


def _wrap(x):
    f = x @ np.linalg.inv(BOX)
    return (f - np.floor(f)) @ BOX


def _set(cvs, script=True):
    from om_sampling.backends.torch import CVSet
    f = CVSet(cvs, [12.0] * N, True)
    return torch.jit.script(f) if script else f


def _eval(f, x):
    xt = torch.tensor(x, requires_grad=True)
    s = f(xt, torch.tensor(BOX))
    g = [torch.autograd.grad(s[i], xt, retain_graph=True)[0].numpy() for i in range(len(s))]
    return s.detach().numpy(), np.array(g)


@pytest.mark.cpu
def test_vs_reference_and_forces():
    from om_sampling.cv.reference import evaluate
    cvs = _cvs()
    f = _set(cvs)
    wv, wf = np.zeros(len(cvs)), np.zeros(len(cvs))
    for seed in (1, 2, 3):
        x = _wrap(_frame(seed) + np.array([2.35, 0.1, 2.5]))
        s, g = _eval(f, x)
        ref = evaluate(cvs, x, BOX, [12.0] * N)
        wv = np.maximum(wv, [abs(s[i] - ref[c.name]) for i, c in enumerate(cvs)])
        fd = np.zeros_like(g)
        for a in range(N):
            for k in range(3):
                e = np.zeros_like(x)
                e[a, k] = 1e-6
                v = [f(torch.tensor(x + q * e), torch.tensor(BOX)).detach().numpy() for q in (1, -1)]
                fd[:, a, k] = (v[0] - v[1]) / 2e-6
        wf = np.maximum(wf, np.abs(g - fd).max((1, 2)))
        assert np.abs(g.sum(1)).max() < 1e-11 * max(1.0, np.abs(g).max())
        assert np.abs(g[:2]).max() < 1.0 + 1e-9 or np.abs(g[0]).max() < 3                     # a link pulls with at most 1
    print("\n " + "\n ".join(f"{c.name:4s} {s[i]:.5g}: value {wv[i]:.1e}, gradient {wf[i]:.1e}, largest gradient {np.abs(g[i]).max():.2f}" for i, c in enumerate(cvs)))
    assert (wv <= 1e4 * EPS64).all() and (wf < 1e-7).all()


@pytest.mark.cpu
def test_rigid_motion_and_exchange():
    cvs = _cvs()
    f, x = _set(cvs), _frame(4)
    s0, g0 = _eval(f, _wrap(x))
    q = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    q = q * np.sign(np.linalg.det(q))
    s1, _ = _eval(f, _wrap(x @ q.T + np.array([2.3, 0.0, 2.55])))
    assert np.abs(s1 - s0).max() < 1e-11
    y = x.copy()
    y[[12, 20, 33]] = x[[20, 33, 12]]                                                         # waters change places
    assert np.abs(_eval(f, _wrap(y))[0][:2] - s0[:2]).max() < 1e-12
    y = x.copy()
    y[list(LIG)] = x[[LIG[k] for k in RING[1]]]                                               # equivalent atoms change places
    s2 = _eval(f, _wrap(y))[0]
    assert np.abs(s2[7:] - s0[7:]).max() < 1e-12 and abs(s2[6] - s0[6]) > 1e-3                # rs, ms the same; without permutations a false flip


@pytest.mark.cpu
def test_wire_is_the_best_chain():
    """W against the exact cheapest chain (Dijkstra over all waters in the tube), from empty to the density of liquid water"""
    from om_sampling.cv import resolve
    c = resolve([_spec("w", "water_wire", (0, 1, W), r_on=0.41, r_off=0.5)], None, N)
    f, d = _set(c), []
    for seed in range(300):
        r = np.random.default_rng(seed)
        x = np.zeros((N, 3))
        x[0, 0], x[1, 0] = -0.5, 0.5
        x[12:] = PARKED
        got, want = [], r.integers(1, 18)                                                    # 0.5 nm^3 of tube: 17 waters at 33 nm^-3
        for q in r.uniform([-0.5, -0.4, -0.4], [0.5, 0.4, 0.4], (3000, 3)):
            if len(got) < want and np.hypot(q[1], q[2]) < 0.4 and all(np.linalg.norm(q - g) > 0.25 for g in got + [x[0], x[1]]):
                got.append(q)
        n = len(got)
        x[12:12 + n] = got
        p = np.vstack([x[0], x[1], x[12:12 + n]])
        D = np.linalg.norm(p[None] - p[:, None], axis=-1)
        cost = 0.02 + np.maximum(D - 0.35, 0)
        best, heap = {0: 0.0}, [(0.0, 0)]
        while heap:
            v, i = heapq.heappop(heap)
            for j in range(len(p)):
                if j != i and v + cost[i, j] < best.get(j, 9.0):
                    best[j] = v + cost[i, j]
                    heapq.heappush(heap, (best[j], j))
        d.append(float(f(torch.tensor(x), torch.tensor(BOX))[0]) - best[1])
    print(f"  W - cheapest chain: mean {np.mean(d):.4f}, from {np.min(d):.4f} to {np.max(d):.4f} nm")
    assert -0.05 < np.min(d) and np.max(d) < 0.03
    x[12:] = PARKED
    assert abs(float(f(torch.tensor(x), torch.tensor(BOX))[0]) - (1.0 - 0.35 + 0.02)) < 1e-12          # no water: |AB| - r0 + hop


@pytest.mark.cpu
def test_wire_switches_smoothly():
    """a water of a second chain moves in until the best chain changes, and a water enters the tube: value and gradient without a jump"""
    from om_sampling.cv import resolve
    c = resolve([_spec("w", "water_wire", (0, 1, W), r_on=0.2, r_off=0.3)], None, N)
    f = _set(c)
    x = np.zeros((N, 3))
    x[2:12], x[12:] = np.array([0, 1.1, 0.5]) + PARKED[:10], PARKED
    x[0], x[1] = [-0.45, 0, 0], [0.45, 0, 0]
    x[12], x[13] = [0.0, 0.1, 0], [0.0, -0.35, 0]
    v, g, h = [], [], 2e-4
    for y in np.arange(-0.35, -0.05, h):
        x[13, 1] = y
        s, q = _eval(f, x)
        v.append(s[0])
        g.append(q[0].reshape(-1))
    v, g = np.array(v), np.array(g)
    slope = np.diff(v) / h
    print(f"  W {v[0]:.4f} -> {v[-1]:.4f}; largest step of the gradient {np.abs(np.diff(g, axis=0)).max():.4f} per {h} nm")
    assert np.abs(slope - 0.5 * (g[1:, 13 * 3 + 1] + g[:-1, 13 * 3 + 1])).max() < 1e-4 and np.abs(np.diff(g, axis=0)).max() < 200 * h


@pytest.mark.cpu
def test_pose_from_pdb(tmp_path):
    """cv.pose: the structure itself has rmsd 0, a two-fold turn of the ring too, a real flip has not"""
    import mdtraj as md
    import yaml

    from om_sampling.cv import resolve
    from om_sampling.cv.pose import entries, symmetries
    from om_sampling.spec.config import config_from_dict
    top = md.Topology()
    ch = top.add_chain()
    for i in range(3):
        top.add_atom("CA", md.element.carbon, top.add_residue("GLY", ch))
    r = top.add_residue("LIG", ch)
    a = [top.add_atom(f"C{i}", md.element.carbon, r) for i in range(6)] + [top.add_atom("O1", md.element.oxygen, r)]
    for i in range(6):
        top.add_bond(a[i], a[(i + 1) % 6])
    top.add_bond(a[0], a[6])
    x = np.zeros((10, 3))
    x[1], x[2] = [1.0, 0, 0], [0.2, 0.8, 0]
    ang = np.arange(6) * np.pi / 3
    ring = 0.14 * np.column_stack([np.cos(ang), np.sin(ang), 0 * ang])
    x[3:9], x[9] = ring + [0.5, 0.3, 0.2], np.array([0.27, 0, 0]) + [0.5, 0.3, 0.2]
    x += 1.0
    p = tmp_path / "p.pdb"
    md.Trajectory(x[None].astype(np.float32), top).save_pdb(str(p))
    e = entries(str(p), [0, 1, 2], "sel:resname=LIG")
    assert e[0]["permutations"] == [[0, 1, 2, 3, 4, 5, 6], [0, 5, 4, 3, 2, 1, 6]]
    cfg = config_from_dict(yaml.safe_load(yaml.safe_dump({"cvs": e})))
    from om_sampling.backends.torch import CVSet
    f = torch.jit.script(CVSet(resolve(cfg.cvs, None, 10), [12.0] * 10, False))
    val = lambda y: f(torch.tensor(y), torch.zeros(3, 3, dtype=torch.float64)).detach().numpy()        # noqa: E731
    y = x.copy()
    y[[4, 5, 7, 8]] = x[[8, 7, 5, 4]]                                                          # turned about the C0-C3 axis
    z = x.copy()
    z[3:] = (x[3:] - x[3:9].mean(0)) * [-1, 1, -1] + x[3:9].mean(0)                            # turned about y: O1 points back
    v0, v1, v2 = val(x), val(y), val(z)
    print(f"  rmsd {v0[0]:.1e}, equivalent {v1[0]:.1e}, flipped {v2[0]:.3f}")
    assert v0[0] < 1e-3 and v1[0] < 1e-3 and v2[0] > 0.15
    assert len(symmetries(["C", "O", "O"], [(0, 1), (0, 2)])) == 2 and len(symmetries(["C"] * 6, [(i, (i + 1) % 6) for i in range(6)])) == 12
    xt = torch.tensor(np.vstack([x[:3], x[3:]]), requires_grad=True)
    cv = resolve([_spec("q", "ligand_pose", (0, 1, 2, (3, 4)), component="rmsd", reference=((0.0, 0, 0), (0.1, 0, 0)))], None, 5)
    g = torch.jit.script(CVSet(cv, [12.0] * 5, False))
    xt = torch.tensor([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [0.1, 0, 0]], dtype=torch.float64, requires_grad=True)
    s = g(xt, torch.zeros(3, 3, dtype=torch.float64))
    assert float(s[0].detach()) == 0.0 and torch.isfinite(torch.autograd.grad(s[0], xt)[0]).all()


@pytest.mark.cpu
def test_refusals_and_nan():
    from om_sampling.cv import resolve
    t = dict(r_on=0.3, r_off=0.5)
    L = (0, 1, 2, LIG)
    for kind, atoms, p in (("water_wire", (0, 1), t), ("water_wire", (0, 12, W), t), ("water_wire", (0, 1, W), dict(t, beta=0)), ("water_wire", (0, 1, W), dict(t, foo=1)),
                           ("water_wire", (0, 1, W), dict(t, max_links=1)), ("ligand_pose", L, {}), ("ligand_pose", L, dict(component="rmsd")),
                           ("ligand_pose", L, dict(component="cosine", vector=(0, 9))), ("ligand_pose", (0, 1, 6, LIG), dict(component="axial")),
                           ("ligand_pose", L, dict(component="rmsd", reference=_ref()[:5])), ("ligand_pose", L, dict(component="rmsd", reference=_ref(), permutations=((0, 1),))),
                           ("ligand_pose", L, dict(component="axial", reference=_ref()))):
        with pytest.raises(ValueError):
            resolve([_spec("q", kind, atoms, **p)], None, N)
    c = resolve([_spec("w", "water_wire", (0, 1, W), max_atoms=3, **t)], None, N)
    s, g = _eval(_set(c), _frame(1))
    assert np.isnan(s[0]) and np.isnan(g[0]).any()


@pytest.mark.gpu
def test_cuda_graphs():
    import openmm as mm
    import openmm.unit as u

    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec.bias import BiasSpec
    out = {}
    for plat, graphs in (("Reference", False), ("CUDA", True)):
        s = mm.System()
        for _ in range(N):
            s.addParticle(12.0)
        s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
        cvs = _cvs()
        pa = PathABias(cvs, [BiasSpec(f"b{c.name}", "harmonic", (c.name,), {"kappa": 20.0, "at": 0.5}) for c in cvs], s, None, cuda_graphs=graphs, readout_device="cpu")
        assert pa.force_index is not None
        c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(plat), {"Precision": "double"} if plat == "CUDA" else {})
        c.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
        for k in range(3):
            c.setPositions(_wrap(_frame(k + 1)))
            st = c.getState(getEnergy=True, getForces=True)
            out[plat, k] = (st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole), st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
    de = max(abs(out["CUDA", k][0] / out["Reference", k][0] - 1) for k in range(3))
    df = max(np.abs(out["CUDA", k][1] - out["Reference", k][1]).max() / np.abs(out["Reference", k][1]).max() for k in range(3))
    print(f"  CUDA graphs vs Reference: energy {de:.1e}, forces {df:.1e} (relative)")
    assert de < 1e-10 and df < 1e-9
