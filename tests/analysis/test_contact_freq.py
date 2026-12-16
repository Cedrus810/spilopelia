"""analysis.contact_freq (2026-12-16, TODOLIST 1215 H87) on a hand-made 4-atom trajectory.

Pair (0, 2) alternates 0.3 / 0.6 nm (frequency 0.5), (0, 3) stays at 0.3 (1.0), (1, 2) and (1, 3) stay far (0): the
frequencies are exact, the band 0.2-0.8 picks (0, 2) only, its reference distance is 0.3 (the in-contact mean), and the
CV entry builds a contactmap_dist spec.
"""
import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]


def test_contact_freq(tmp_path):
    import mdtraj as md
    from om_sampling.analysis.contact_freq import run
    from om_sampling.spec.cv import CVSpec
    top = md.Topology()
    ch = top.add_chain()
    for k in range(4):
        r = top.add_residue("GLY", ch)
        top.add_atom("CA", md.element.carbon, r)
    xyz = np.zeros((10, 4, 3))
    xyz[:, 1] = [3.0, 0, 0]
    xyz[:, 3] = [0.0, 0.3, 0]
    for f in range(10):
        xyz[f, 2] = [0.0, 0.0, 0.3 if f % 2 == 0 else 0.6]
    t = md.Trajectory(xyz, top)
    t.save_pdb(str(tmp_path / "t.pdb"))
    t.save_dcd(str(tmp_path / "t.dcd"))
    r = run(str(tmp_path / "t.dcd"), str(tmp_path / "t.pdb"), "sel:index=0-1", "sel:index=2-3", cutoff=0.45)
    f = {tuple(p["pair"]): p["freq"] for p in r["top"]}
    assert f == {(0, 3): 1.0, (0, 2): 0.5}
    cv = r["cv"]
    assert cv["atoms"] == [[0, 2]] and abs(cv["reference_distances"][0] - 0.3) < 1e-6
    spec = CVSpec("cm", "contactmap_dist", tuple(tuple(p) for p in cv["atoms"]), True,
                  {k: cv[k] for k in ("r0", "reference_distances")})
    assert spec.parameters["r0"] == 0.45
