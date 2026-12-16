"""analysis.structure (2026-12-16, TODOLIST 1215 H97).

A rigid 20-atom body, randomly rotated / translated per frame, with atom 3 displaced by +0.1 nm along body x in odd
frames: RMSD to frame 0 ~ 0 for even frames (float32 QCP self-RMSD measured 3.1e-4 nm: bound 1e-3), > 1e-2 for odd
(0.1/sqrt(20) = 0.022 nm); RMSF against an independent numpy Kabsch superposition on
frame 0 (MDTraj stores float32: atol 1e-4 nm); atom 3 has the largest RMSF; Rg of even frames = Rg of the body.
"""
import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]


def _kabsch(x, ref):
    xc, rc = x - x.mean(0), ref - ref.mean(0)
    u, _, vt = np.linalg.svd(xc.T @ rc)
    d = np.sign(np.linalg.det(u @ vt))
    return xc @ (u @ np.diag([1, 1, d]) @ vt) + ref.mean(0)


def test_structure(tmp_path):
    import mdtraj as md
    from om_sampling.analysis.structure import run
    rng = np.random.default_rng(5)
    body = rng.normal(0, 0.5, (20, 3))
    xyz = []
    for f in range(10):
        b = body.copy()
        if f % 2:
            b[3, 0] += 0.1
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        q *= np.sign(np.linalg.det(q))
        xyz.append(b @ q.T + rng.normal(0, 1, 3))
    xyz = np.array(xyz, dtype=np.float32)
    top = md.Topology()
    ch = top.add_chain()
    for k in range(20):
        top.add_atom("C", md.element.carbon, top.add_residue("UNK", ch))
    t = md.Trajectory(xyz, top)
    t.save_pdb(str(tmp_path / "t.pdb"))
    t.save_dcd(str(tmp_path / "t.dcd"))
    r = run(str(tmp_path / "t.dcd"), str(tmp_path / "t.pdb"), "sel:index=0-19")
    xyz = md.load(str(tmp_path / "t.dcd"), top=str(tmp_path / "t.pdb")).xyz.astype(float)
    rmsd = np.array(r["rmsd_nm"])
    assert np.all(rmsd[0::2] < 1e-3) and np.all(rmsd[1::2] > 1e-2)
    al = np.array([_kabsch(x, xyz[0]) for x in xyz])
    ref_rmsf = np.sqrt(((al - al.mean(0)) ** 2).sum(2).mean(0))
    assert np.allclose(r["rmsf_nm"], ref_rmsf, atol=1e-4)
    assert int(np.argmax(r["rmsf_nm"])) == 3
    rg_body = np.sqrt(((body - body.mean(0)) ** 2).sum(1).mean())
    assert np.allclose(np.array(r["rg_nm"])[0::2], rg_body, atol=1e-4)


def test_sasa_isolated_atoms(tmp_path):
    """Two carbons 2 nm apart (no occlusion): SASA of each = 4 pi (0.17 + 0.14)^2 nm^2 (MDTraj carbon radius 0.17,
    probe 0.14), every sphere point accessible, so exact up to float32 (rel 1e-5)."""
    import mdtraj as md
    from om_sampling.analysis.structure import run
    top = md.Topology()
    ch = top.add_chain()
    for k in range(2):
        top.add_atom("C", md.element.carbon, top.add_residue("UNK", ch))
    t = md.Trajectory(np.array([[[0, 0, 0], [2.0, 0, 0]]] * 3, dtype=np.float32), top)
    t.save_pdb(str(tmp_path / "s.pdb"))
    t.save_dcd(str(tmp_path / "s.dcd"))
    r = run(str(tmp_path / "s.dcd"), str(tmp_path / "s.pdb"), "sel:index=0-1", sasa=True)
    one = 4 * np.pi * 0.31 ** 2
    assert np.allclose(r["sasa_total_nm2"], 2 * one, rtol=1e-5)
    assert np.allclose(list(r["sasa_residue_nm2"].values()), one, rtol=1e-5)


def test_dssp_ptp1b():
    """PTP1B crystal start structure (experiments/2026-11-22_ptp1b_system): per-residue fractions are 0 / 1 on one
    frame, sum to 1, and agree with MDTraj compute_dssp called directly; the protein has helices and strands."""
    import os
    import mdtraj as md
    from om_sampling.analysis.structure import run
    pdb = os.path.join(os.path.dirname(__file__), "..", "..", "experiments", "2026-11-22_ptp1b_system", "closed",
                       "start.pdb")
    r = run(pdb, pdb, "sel:protein name=CA", dssp=True)
    codes = md.compute_dssp(md.load(pdb), simplified=True)[0]
    fr = r["dssp_fraction"]
    assert all(abs(sum(v.values()) - 1.0) < 1e-12 for v in fr.values())
    assert all(fr[k][codes[k]] == 1.0 for k in fr)
    n = {c: sum(v[c] for v in fr.values()) for c in "HE"}
    assert n["H"] > 50 and n["E"] > 20
