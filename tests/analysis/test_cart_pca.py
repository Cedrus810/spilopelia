"""analysis.cart_pca -> pca_projection CV (2026-12-16, TODOLIST 1215 H101).

15-atom structure moved along one internal mode u (orthogonal to the six rigid-body modes; amplitude uniform in
+-0.3 nm) with 0.005 nm noise, each frame randomly rotated and translated: PC1 = u up to |cos| > 0.99 and > 90 %
of the variance (noise variance is 45 * 2.5e-5 = 1.1e-3 nm^2 against 0.03 nm^2 along u); a pca_projection CV built
from the npz (file + component 0, atoms from the file) reproduces the stored projections on the same frames
(1e4 eps64 max(1, |value|), the torch-vs-numpy bound of the CV test).
"""
import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cpu]
EPS64 = np.finfo(np.float64).eps


def _rot(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def test_cart_pca_to_cv(tmp_path):
    import mdtraj as md
    from om_sampling.analysis.cart_pca import run
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import CVSpec
    rng = np.random.default_rng(2)
    n = 15
    base = rng.normal(0, 0.4, (n, 3))
    base -= base.mean(0)
    rigid = [np.tile(e, (n, 1)) for e in np.eye(3)] + [np.cross(e, base) for e in np.eye(3)]
    u = rng.normal(size=(n, 3))
    B = np.array([r.ravel() for r in rigid]).T
    Q, _ = np.linalg.qr(B)
    u = u.ravel() - Q @ (Q.T @ u.ravel())
    u = (u / np.linalg.norm(u)).reshape(n, 3)
    xyz = []
    for _ in range(200):
        f = base + rng.uniform(-0.3, 0.3) * u + rng.normal(0, 0.005, (n, 3))
        xyz.append(f @ _rot(rng).T + rng.uniform(1, 2, 3))
    top = md.Topology()
    ch = top.add_chain()
    for k in range(n):
        top.add_atom("C", md.element.carbon, top.add_residue("UNK", ch))
    t = md.Trajectory(np.array(xyz, dtype=np.float32), top)
    t.save_pdb(str(tmp_path / "t.pdb"))
    t.save_dcd(str(tmp_path / "t.dcd"))
    out = str(tmp_path / "pca.npz")
    r = run(str(tmp_path / "t.dcd"), str(tmp_path / "t.pdb"), f"sel:index=0-{n - 1}", n_vec=3, out=out)
    z = np.load(out)
    # PC1 lives in the reference's frame: compare with u carried into it (rotate base onto the reference)
    ref = z["reference"]
    U, _, Vt = np.linalg.svd(base.T @ ref)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    cos = abs((z["eigenvectors"][0] * (u @ R.T)).sum())
    print(f"  |cos(PC1, u)| {cos:.4f}  explained {r['explained'][0]:.3f}")
    assert cos > 0.99 and r["explained"][0] > 0.9
    cvs = resolve([CVSpec("pc1", "pca_projection", (), False, {"file": out, "component": 0})], None, n)
    mod = CVSet(cvs, [12.0] * n, False)
    x64 = md.load(str(tmp_path / "t.dcd"), top=str(tmp_path / "t.pdb")).xyz.astype(np.float64)
    got = np.array([float(mod(torch.tensor(f), torch.zeros(3, 3, dtype=torch.float64))[0]) for f in x64])
    want = z["projections"][:, 0]
    print(f"  CV vs stored projections max {np.abs(got - want).max():.1e}")
    assert np.abs(got - want).max() <= 1e4 * EPS64 * max(1.0, np.abs(want).max())
