"""water_exchange, permeation, water_wire (2026-12-23, TODOLIST 14-16) on constructed trajectories with known answers."""
import itertools
import json

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]
L = 3.0
BOX = np.diag([L, L, L])


def _rot(seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q * np.sign(np.linalg.det(q))


def _pdb(path, groups):
    """groups = [(resname, [(name, element)])]; returns the MDTraj topology written with zero coordinates"""
    import mdtraj as md
    top = md.Topology()
    ch = top.add_chain()
    for rn, ats in groups:
        r = top.add_residue(rn, ch)
        a = [top.add_atom(n, md.element.get_by_symbol(e), r) for n, e in ats]
        for h in a[1:]:
            if rn == "HOH":
                top.add_bond(a[0], h)
    md.Trajectory(np.arange(top.n_atoms * 3, dtype=np.float32).reshape(1, -1, 3) / 100, top).save_pdb(str(path))


# ---------------------------------------------------------------------------------------------------- 14
def test_exchange_hidden_by_occupancy(tmp_path):
    """two waters change places between two sites (both sites occupied in every frame), a third one stays in bulk"""
    from om_sampling.analysis.water_exchange import main
    T = 40
    x = np.zeros((T, 5, 3))
    x[:, 0], x[:, 1] = [0.1, 0.1, 0.1], [2.9, 1.5, 0.1]                 # sites next to the cell faces
    x[:, 4] = [1.5, 0.5, 1.5]
    x[:25, 2], x[25:, 2] = x[0, 0] + 0.05, x[0, 1] + 0.05
    x[:25, 3], x[25:, 3] = x[0, 1] - 0.05, x[0, 0] - 0.05
    x[:, 2:] %= L
    np.save(tmp_path / "t.npy", x)
    np.save(tmp_path / "t.boxes.npy", np.repeat(BOX[None], T, 0))
    _pdb(tmp_path / "t.pdb", [("LIG", [("C1", "C")]), ("LIG", [("C1", "C")])] + [("HOH", [("O", "O")])] * 3)
    assert main([str(tmp_path / "t.npy"), "--top", str(tmp_path / "t.pdb"), "--site", "s1:0.2:0", "--site", "s2:0.2:1", "--dt-ps", "2",
                 "--out", str(tmp_path / "o.json")]) == 0
    r = json.load(open(tmp_path / "o.json"))
    assert r["exchange"]["counts"] == [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    for s in ("s1", "s2"):
        q = r["sites"][s]
        assert q["occupancy"] == 1.0 and q["replaced"] == 1 and q["waters"] == 2
        assert q["residence"]["cut_at_start"] == 1 and q["residence"]["cut_at_end"] == 1 and q["residence"]["ends"] == 1
        assert q["residence"]["observed"] == 80.0
    assert sorted((v["atom"], v["site"], v["first"], v["last"]) for v in r["visits"]) == [(2, "s1", 0, 24), (2, "s2", 25, 39), (3, "s1", 25, 39), (3, "s2", 0, 24)]


def test_gap_and_bulk():
    from om_sampling.analysis.water_exchange import analyse
    occ = np.full((30, 1), -1)
    occ[5:10, 0] = 7
    occ[12:20, 0] = 7                                                   # back after 2 frames away
    occ[24:26, 0] = 3
    a, b = analyse(occ, ["s"], 0), analyse(occ, ["s"], 2)
    assert [(v["first"], v["last"]) for v in a["visits"] if v["water"] == 7] == [(5, 9), (12, 19)] and a["exchange"]["counts"] == [[0, 3], [3, 0]]
    assert [(v["first"], v["last"], v["frames"]) for v in b["visits"] if v["water"] == 7] == [(5, 19, 13)] and b["exchange"]["counts"] == [[0, 2], [2, 0]]


def test_residence_time_of_a_known_process():
    """leaving probability 0.02 per frame, refilled at 0.1: tau = 50 frames although every trajectory cuts visits off"""
    from om_sampling.analysis.water_exchange import analyse
    rng = np.random.default_rng(3)
    tau, se = [], []
    for _ in range(20):
        occ, w, n = np.full((1500, 1), -1), 0, 1
        for t in range(1500):
            if w >= 0 and rng.random() < 0.02:
                w = -1
            elif w < 0 and rng.random() < 0.1:
                w, n = n, n + 1
            occ[t, 0] = w
        q = analyse(occ, ["s"])["sites"]["s"]["residence"]
        tau.append(q["tau"])
        se.append(q["tau_se"])
    m, e = np.mean(tau), np.std(tau, ddof=1) / 20 ** 0.5
    print(f"  tau {m:.1f} +- {e:.1f} frames (50), quoted se {np.mean(se):.1f}, spread {np.std(tau, ddof=1):.1f}")
    assert abs(m - 50) < 4 * e


def test_site_carried_by_the_fit(tmp_path):
    """a fixed point follows the aligned atoms through rotation, translation and wrapping"""
    from om_sampling.analysis.water_exchange import run
    rng = np.random.default_rng(1)
    body, p = rng.uniform(1.0, 2.0, (6, 3)), np.array([1.6, 1.4, 1.5])
    _pdb(tmp_path / "t.pdb", [("LIG", [(f"C{i}", "C") for i in range(6)]), ("HOH", [("O", "O")]), ("HOH", [("O", "O")])])
    import mdtraj as md
    t = md.load(str(tmp_path / "t.pdb"))
    ref = np.vstack([body, [[0, 0, 0], [0, 0, 0]]])
    md.Trajectory(ref[None].astype(np.float32), t.topology).save_pdb(str(tmp_path / "ref.pdb"))
    x = []
    for k in range(12):
        R = _rot(k)
        f = lambda y: (y - 1.5) @ R.T + 1.5 + 0.3 * k                    # noqa: E731
        x.append(np.vstack([f(body), f(p + 0.03)[None], f(p + (0.02 if k == 7 else 0.5))[None]]) % L)
    np.save(tmp_path / "t.npy", np.array(x))
    np.save(tmp_path / "t.boxes.npy", np.repeat(BOX[None], 12, 0))
    r = run(str(tmp_path / "t.npy"), str(tmp_path / "ref.pdb"), [], [("p", 0.1, p.tolist())], "sel:resname=LIG")
    assert r["sites"]["p"]["occupancy"] == 1.0 and r["sites"]["p"]["waters"] == 1


# ---------------------------------------------------------------------------------------------------- 15
def _track(zs, move=False, rs=None, half=0.5):
    """events of particles with axial positions zs (T, n) in the channel frame; move: the whole system drifts, turns and is wrapped"""
    from om_sampling.analysis.permeation import Tracker, channel, summary
    T, n = zs.shape
    tr = Tracker(n, 0.3)
    for k in range(T):
        loc = np.zeros((n + 2, 3))
        loc[0, 2], loc[1, 2] = -half, half
        loc[2:, 2] = zs[k]
        loc[2:, 0] = 0.05 if rs is None else rs[k]
        R = _rot(5) if move else np.eye(3)
        c = np.array([0.2, 2.9, 1.0]) + (0.11 * k if move else 0.0)
        x = (loc @ R.T + c) % L if move else loc + c
        mid, u, h = channel(x, np.array([0]), np.array([1]), BOX)
        tr.add(k, mid, u, h, x[2:], BOX)
    ev = tr.finish()
    return ev, tr.jumps, summary(ev, tr.jumps, T, T - 1)


def test_permeation_events():
    t = np.linspace(0, 1, 41)
    z = np.column_stack([-0.9 + 1.8 * t, 0.9 - 1.8 * t,                  # up, down
                         -0.9 + 1.2 * np.sin(np.pi * t),                 # in and back out below
                         -1.9 * t, 0.0 * t, -0.9 + 0.9 * t])             # cut_start (leaves below), whole time inside, cut_end
    for move in (False, True):
        ev, jumps, s = _track(z, move)
        kinds = [next(e["kind"] for e in ev if e["particle"] == p) for p in range(6)]
        assert kinds == ["up", "down", "return_lower", "cut_start", "cut_end", "cut_end"] and len(ev) == 6 and not jumps
        assert s["counts"]["up"] == s["counts"]["down"] == 1
        assert abs(next(e for e in ev if e["particle"] == 2)["z_max"] - 0.3) < 1e-9
    a, b = _track(z)[0], _track(z, True)[0]
    assert [(e["particle"], e["start"], e["end"], e["kind"]) for e in a] == [(e["particle"], e["start"], e["end"], e["kind"]) for e in b]


def test_periodic_way_round_is_no_permeation():
    """a particle circles through the periodic boundary outside the channel; another crosses the channel between two frames"""
    t = np.arange(60)
    z = np.column_stack([-0.6 - 0.1 * t, np.where(t < 30, -0.6, 0.6)])
    r = np.column_stack([np.full(60, 0.6), np.full(60, 0.05)])           # the first one passes the slab outside the cylinder
    ev, jumps, s = _track(z, rs=r)
    assert not ev and [(j["particle"], j["direction"]) for j in jumps] == [(1, "up")]
    z = np.column_stack([-0.6 - 0.1 * np.arange(65)])                                # the same on the axis: up to down through the channel, each lap
    ev, jumps, s = _track(z)
    assert s["counts"]["up"] == 0 and s["counts"]["down"] == 2 and not jumps, s


def test_lateral_and_rate():
    z = np.column_stack([np.linspace(-0.8, 0.8, 17)] * 2)
    r = np.zeros_like(z)
    r[7:10, 0] = 0.4                                                     # leaves the cylinder in the middle and comes back
    r[9:, 1] = 0.4                                                       # leaves it for good, ends above
    ev, _, s = _track(z, rs=r)
    assert [e["kind"] for e in ev] == ["up", "up"] and [e["lateral"] for e in sorted(ev, key=lambda e: e["particle"])] == [False, True]
    assert s["lateral_passages"] == 1 and s["rate"]["up"]["value"] == 2 / 16


def test_permeation_cli(tmp_path):
    from om_sampling.analysis.permeation import main
    T = 21
    x = np.zeros((T, 4, 3)) + [1.5, 1.5, 0]
    x[:, 0, 2], x[:, 1, 2], x[:, 2, 2], x[:, 3, 2] = 1.0, 2.0, 0.7 + 0.08 * np.arange(T), 2.5
    np.save(tmp_path / "t.npy", x)
    _pdb(tmp_path / "t.pdb", [("LIG", [("C1", "C")]), ("LIG", [("C1", "C")])] + [("HOH", [("O", "O")])] * 2)
    assert main([str(tmp_path / "t.npy"), "--top", str(tmp_path / "t.pdb"), "--lower", "0", "--upper", "1", "--radius", "0.2",
                 "--out", str(tmp_path / "o.json")]) == 0
    r = json.load(open(tmp_path / "o.json"))
    assert r["counts"]["up"] == 1 and len(r["events"]) == 1 and r["events"][0]["atom"] == 2 and r["events"][0]["residue"] == 2


# ---------------------------------------------------------------------------------------------------- 16
def _brute(D, src, dst, cutoff):
    """(fewest links, smallest longest link) over all simple chains"""
    n = len(D)
    mid = [i for i in range(n) if i not in src and i not in dst]
    hops, gap = np.inf, np.inf
    for m in range(len(mid) + 1):
        for p in itertools.permutations(mid, m):
            for a in src:
                for b in dst:
                    q = (a, *p, b)
                    w = [D[i, j] for i, j in zip(q, q[1:])]
                    gap = min(gap, max(w))
                    if max(w) <= cutoff:
                        hops = min(hops, len(w))
    return hops, gap


def test_wire_against_all_chains():
    from om_sampling.analysis.water_wire import frame
    from om_sampling.cv.reference import mic
    rng, n_on = np.random.default_rng(0), 0
    for _ in range(60):
        a, b = np.array([[2.8, 1.5, 1.5], [2.9, 1.7, 1.5]]), np.array([[0.7, 1.5, 1.5]])         # across the cell face
        w = np.column_stack([rng.uniform(2.8, 3.7, 5) % L, rng.normal(1.5, 0.12, (5, 2))])
        r = frame(a, b, w, BOX, 5.0, 0.35)
        x = np.vstack([a, b, w])
        D = np.linalg.norm(mic(x[None] - x[:, None], BOX), axis=-1)
        h, g = _brute(D, (0, 1), (2,), 0.35)
        assert (r["hops"] or np.inf) == h and abs(r["gap"] - g) < 1e-12
        i, j = r["break_link"]
        assert abs(D[i, j] - g) < 1e-12 and -0.1 < r["break_at"] < 1.1
        n_on += r["hops"] is not None
        if r["hops"]:
            c = r["chain"]
            assert len(c) == h + 1 and all(D[p, q] <= 0.35 for p, q in zip(c, c[1:]))
    print(f"  {n_on} of 60 connected")
    assert 5 < n_on < 55


def test_wire_radius_angle_lifetime(tmp_path):
    """a chain O...O-H...O of two waters: broken in frames 4-5 at its middle link; hydrogens turned away in frame 8; waters outside the radius
    do not count"""
    from om_sampling.analysis.water_wire import run
    T = 12
    _pdb(tmp_path / "t.pdb", [("ASP", [("OD1", "O")]), ("GLU", [("OE1", "O")])] + [("HOH", [("O", "O"), ("H1", "H"), ("H2", "H")])] * 2)
    x = np.zeros((T, 8, 3))
    x[:, 1, 0] = 0.84
    for k in range(T):
        ox = [0.28, 0.56] if k not in (4, 5) else [0.22, 0.62]
        for w in range(2):
            o = np.array([ox[w], 0.0, 0.0])
            d = 1.0 if k != 8 else -1.0                                  # water 1 -> water 2 -> acceptor; frame 8: pointing back
            x[k, 2 + 3 * w] = o
            x[k, 3 + 3 * w] = o + [0.096 * d, 0, 0]
            x[k, 4 + 3 * w] = o + [-0.024 * d, 0.093, 0]
    np.save(tmp_path / "t.npy", x)
    r = run(str(tmp_path / "t.npy"), str(tmp_path / "t.pdb"), 0, 1, 0.3)
    assert [q["hops"] for q in r["per_frame"]] == [3] * 4 + [None] * 2 + [3] * 6
    assert abs(r["per_frame"][4]["gap"] - 0.4) < 1e-6 and abs(r["per_frame"][4]["break_at"] - 0.5) < 1e-6 and r["break_histogram_10"][5] + r["break_histogram_10"][4] == 2
    assert r["lifetime"]["ends"] == 1 and r["lifetime"]["cut_at_start"] == 1 and r["lifetime"]["cut_at_end"] == 1 and r["lifetime"]["observed"] == 10
    h = run(str(tmp_path / "t.npy"), str(tmp_path / "t.pdb"), 0, 1, 0.3, angle=30)
    # donor side: the first water has no hydrogen on the link to OD1 (its H1 points to water 2), OD1 has none: not a wire except when turned back
    assert [q["hops"] for q in h["per_frame"]] == [None] * 12
    y = x.copy()
    y[:, 2:5, 0], y[:, 5:8, 0] = 0.56 - x[:, 2:5, 0], x[:, 5:8, 0]       # the first water points to OD1, the second to OE1: middle link open
    y[:, 7] = y[:, 5] + [-0.096, 0, 0]                                    # and the second water's other H to the first one
    np.save(tmp_path / "u.npy", y)
    g = run(str(tmp_path / "u.npy"), str(tmp_path / "t.pdb"), 0, 1, 0.3, angle=30)
    assert [q["hops"] for q in g["per_frame"]][:4] == [3] * 4 and g["per_frame"][8]["hops"] is None    # frame 8: hydrogens reversed
    x[:, 2:, 1] += 0.5
    np.save(tmp_path / "v.npy", x)
    assert run(str(tmp_path / "v.npy"), str(tmp_path / "t.pdb"), 0, 1, 0.3)["per_frame"][0]["waters_near"] == 0
