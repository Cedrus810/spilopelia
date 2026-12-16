"""analysis.hbonds (2026-12-16, TODOLIST 1215 H99).

Two water-like donor / acceptor molecules (O-H ... O) with geometry set per frame: frames 0-5 linear O-H...O with
H...O = 0.18 nm (H-bond), frames 6-7 H...O = 0.30 nm (too far), frames 8-9 H...O = 0.18 nm but D-H...A = 90 deg
(bent): occupancy of the O1-H1...O2 bond = 6 / 10 exactly; per-frame counts 1,1,1,1,1,1,0,0,0,0; the reverse
direction (O2-H2...O1, H2 pointing away) never forms. --sel2 limits candidates to the cross pairs.
"""
import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]


def _traj(tmp_path):
    import mdtraj as md
    top = md.Topology()
    ch = top.add_chain()
    atoms = []
    for k in range(2):
        r = top.add_residue("WAT", ch, resSeq=k + 1)
        o = top.add_atom("O", md.element.oxygen, r)
        h = top.add_atom("H1", md.element.hydrogen, r)
        top.add_bond(o, h)
        atoms += [o, h]
    xyz = []
    for f in range(10):
        o1, h1 = np.array([0.0, 0, 0]), np.array([0.1, 0, 0])
        if f < 6:
            o2 = h1 + [0.18, 0, 0]
        elif f < 8:
            o2 = h1 + [0.30, 0, 0]
        else:
            o2 = h1 + [0, 0.18, 0]
        h2 = o2 + [0, 0, 0.1]
        xyz.append([o1, h1, o2, h2])
    t = md.Trajectory(np.array(xyz, dtype=np.float32), top)
    t.save_pdb(str(tmp_path / "t.pdb"))
    t.save_dcd(str(tmp_path / "t.dcd"))
    return str(tmp_path / "t.dcd"), str(tmp_path / "t.pdb")


def test_hbonds(tmp_path):
    from om_sampling.analysis.hbonds import run
    traj, top = _traj(tmp_path)
    r = run(traj, top, min_occ=0.0)
    assert r["candidates"] == 2
    occ = {(h["donor"], h["acceptor"]): h["occupancy"] for h in r["hbonds"]}
    assert occ[(0, 2)] == pytest.approx(0.6, abs=1e-12)
    assert occ[(2, 0)] == 0.0
    assert r["count_per_frame"] == [1] * 6 + [0] * 4
    r2 = run(traj, top, sel="sel:resid=0", sel2="sel:resid=1", min_occ=0.1)
    assert [(h["donor"], h["acceptor"]) for h in r2["hbonds"]] == [(0, 2)]
