"""analysis.sum_hills (2026-12-16, TODOLIST 1215 H26): F = -gamma/(gamma-1) V_final on the MetaD grid.

Reuses the WT-MetaD run of test_metad_reweight (analytic double well, exact F = 8 ((x/0.5)^2 - 1)^2): the node grid has
grid_bin + 1 nodes from grid_min to grid_max, F min 0, and on [-0.65, 0.65] F agrees with the exact shape within
3 kJ/mol (the same noise-based bound as the c(t) test; the final bias converges no faster than the reweighting).
"""
import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]


def test_sum_hills(tmp_path):
    import test_metad_reweight as T
    from om_sampling.analysis.sum_hills import run
    from om_sampling.models import DoubleWell2D
    r = run(T._run(tmp_path, 1))
    x, F = np.array(r["axes"][0]), np.array(r["F"])
    assert len(x) == 241 and abs(x[0] + 1.2) < 1e-12 and abs(x[-1] - 1.2) < 1e-12 and F.min() == 0.0
    m = (x >= -0.65) & (x <= 0.65)
    d = (F - DoubleWell2D().exact_fes_x(x))[m]
    d -= d.mean()
    print(f"  sum_hills: max|F - exact| {np.abs(d).max():.2f} kJ/mol on {m.sum()} nodes, hills {r['hills']}")
    assert np.abs(d).max() < 3.0


def test_external_export(tmp_path):
    """--external (TODOLIST 1215 H58): the saved V reapplied through spec/bias.py external equals the grid's bias at
    every node (Catmull-Rom passes through the nodes; round-off only) and F = -gamma/(gamma-1) V there."""
    import test_metad_reweight as T
    from om_sampling.analysis.sum_hills import run
    from om_sampling.bias.reference import energy
    from om_sampling.spec.bias import BiasSpec
    r = run(T._run(tmp_path, 1), external=str(tmp_path / "v.npy"))
    e = r["external"]
    b = BiasSpec(e["name"], "external", tuple(e["cvs"]), {k: e[k] for k in ("file", "grid_min", "grid_max")})
    x = np.array(r["axes"][0])
    v = np.load(tmp_path / "v.npy")
    got = np.array([energy([b], {e["cvs"][0]: float(xx)}, {e["cvs"][0]: 0.0}) for xx in x])
    assert v.shape == (241,) and np.abs(got - v).max() < 1e-9
    F = -r["factor"] * v
    assert np.allclose(F - F.min(), np.array(r["F"]), atol=1e-9)
