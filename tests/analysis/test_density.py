"""analysis.density (2026-12-16, TODOLIST 1215 H106).

A rigid 4-atom "protein" randomly rotated / translated per frame in a 3 nm periodic box, with one "water" atom fixed
in its body frame, shifted by a box vector in odd frames (wrapped image): after the minimum-image step and the fit, every frame puts the water in
the same voxel (the one holding the water of frame 0, the fit reference), so that voxel has density 1 / spacing^3
and all others 0; the DX file reads back to the same grid
and its integral is one atom per frame.
"""
import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]


def _rot(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def test_density_single_site(tmp_path):
    import mdtraj as md
    from om_sampling.analysis.density import read_dx, run
    rng = np.random.default_rng(3)
    body = np.array([[0, 0, 0], [0.3, 0, 0], [0, 0.3, 0], [0, 0, 0.3]], dtype=float)
    body -= body.mean(0)
    site = np.array([0.325, 0.025, 0.025])
    L = 3.0
    xyz = []
    for f in range(12):
        R, tr = _rot(rng), rng.uniform(1.2, 1.8, 3)
        fr = np.vstack([body, site]) @ R.T + tr
        if f % 2:
            fr[4, 0] += L
        xyz.append(fr)
    top = md.Topology()
    ch = top.add_chain()
    for k in range(4):
        top.add_atom("CA", md.element.carbon, top.add_residue("ALA", ch))
    top.add_atom("O", md.element.oxygen, top.add_residue("HOH", ch))
    t = md.Trajectory(np.array(xyz, dtype=np.float32), top, unitcell_lengths=np.full((12, 3), L, dtype=np.float32),
                      unitcell_angles=np.full((12, 3), 90.0, dtype=np.float32))
    t.save_pdb(str(tmp_path / "t.pdb"))
    t.save_dcd(str(tmp_path / "t.dcd"))
    out = str(tmp_path / "d.dx")
    r = run(str(tmp_path / "t.dcd"), str(tmp_path / "t.pdb"), "sel:resname=HOH", align="sel:resname=ALA",
            size_nm=2.0, spacing_nm=0.05, out=out)
    g, origin, sp = read_dx(out)
    assert g.shape == (40, 40, 40) and abs(sp - 0.05) < 1e-12
    assert r["atoms_per_frame_in_grid"] == 1.0
    peak = np.unravel_index(np.argmax(g), g.shape)
    assert g[peak] == pytest.approx(1 / 0.05 ** 3, rel=1e-5) and np.count_nonzero(g) == 1
    assert g.sum() * 0.05 ** 3 == pytest.approx(1.0, rel=1e-5)
    x0 = md.load(str(tmp_path / "t.dcd"), top=str(tmp_path / "t.pdb")).xyz[0].astype(np.float64)
    want = np.floor((x0[4] - x0[:4].mean(0) + 1.0) / 0.05).astype(int)     # frame 0 is the fit reference
    assert tuple(peak) == tuple(want)
