"""analysis.cluster (2026-12-16, TODOLIST 1215 H96): GROMOS clustering by RMSD.

A 5-atom molecule in two shapes (A: 12 frames, B: 8 frames), each frame randomly rotated / translated plus 0.01 nm
noise: RMSD within a shape ~0.02 nm, between shapes ~0.3 nm, so with cutoff 0.1 nm the clusters are exactly {A} and {B}
(sizes 12, 8), every frame's assignment matches its shape, and centre PDBs are written. gromos() on a hand matrix.
"""
import json

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]


def _rot(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def test_gromos_hand():
    from om_sampling.analysis.cluster import gromos
    D = np.array([[0, .1, .1, 1], [.1, 0, .1, 1], [.1, .1, 0, 1], [1, 1, 1, 0]], dtype=float)
    assert gromos(D, 0.2) == [(0, [0, 1, 2]), (3, [3])]


def test_two_shapes(tmp_path):
    import mdtraj as md
    from om_sampling.analysis.cluster import run
    rng = np.random.default_rng(2)
    A = np.array([[0, 0, 0], [0.15, 0, 0], [0.3, 0, 0], [0.45, 0, 0], [0.6, 0, 0]], dtype=float)
    B = np.array([[0, 0, 0], [0.15, 0, 0], [0.2, 0.14, 0], [0.1, 0.25, 0], [-0.05, 0.2, 0]], dtype=float)
    shapes = [0] * 12 + [1] * 8
    rng.shuffle(shapes)
    xyz = np.array([(A if s == 0 else B) @ _rot(rng).T + rng.normal(0, 1, 3) + rng.normal(0, 0.01, (5, 3))
                    for s in shapes])
    top = md.Topology()
    ch = top.add_chain()
    for k in range(5):
        top.add_atom("C", md.element.carbon, top.add_residue("UNK", ch))
    t = md.Trajectory(xyz, top)
    t.save_pdb(str(tmp_path / "t.pdb"))
    t.save_dcd(str(tmp_path / "t.dcd"))
    r = run(str(tmp_path / "t.dcd"), str(tmp_path / "t.pdb"), "sel:index=0-4", cutoff=0.1, outdir=str(tmp_path / "cl"))
    assert [c["size"] for c in r["clusters"]] == [12, 8]
    a = np.loadtxt(tmp_path / "cl" / "assignment.dat", dtype=int)[:, 1]
    assert all(a[k] == shapes[k] for k in range(20)) and (tmp_path / "cl" / "centre1.pdb").exists()
