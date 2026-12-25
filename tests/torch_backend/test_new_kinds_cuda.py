"""The CV / bias kinds added 2026-12-15/16 on CUDA with CUDA Graphs (TODOLIST 1215 H49).

One periodic 10-particle System (charges in a NonbondedForce for dipole / dhenergy) with a path A TorchForce built
from every new CV kind (displacement, axis_projection, vector_angle, plane_distance, dipole, dihcor, puckering,
gyration_shape, dhenergy, native_q, cylinder_count, bridge, point_distance, plane_angle, contactmap_dist, hbond_count, cell, custom (H132)) under harmonic biases, plus a linear and an external (grid) bias:
cuda_graphs=True on the CUDA platform (Precision double) must capture (no host sync in forward) and give the
Reference platform's energy and forces. Tolerance 1e-8 relative on the energy and 1e-7 relative on the largest force
component (double precision on both sides; the GPU sums in another order: the measured differences are printed).
Skipped without a CUDA platform.
"""
import numpy as np
import pytest

pytestmark = [pytest.mark.gpu]


def _system():
    import openmm as mm
    rng = np.random.default_rng(5)
    n = 10
    s = mm.System()
    for _ in range(n):
        s.addParticle(12.0)
    s.setDefaultPeriodicBoxVectors(mm.Vec3(2.4, 0, 0), mm.Vec3(0, 2.4, 0), mm.Vec3(0, 0, 2.4))
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(1.0)
    for q in rng.uniform(-0.5, 0.5, n):
        nb.addParticle(float(q), 0.3, 0.0)
    s.addForce(nb)
    x = np.array([[0.0, 0, 0], [0.15, 0, 0], [0.2, 0.14, 0], [0.1, 0.25, 0.05], [-0.03, 0.2, -0.02],
                  [-0.1, 0.08, 0.04]]) + 1.0
    x = np.vstack([x, rng.uniform(0.6, 1.6, (4, 3))])
    return s, x


def _specs(x):
    from om_sampling.spec.bias import BiasSpec
    from om_sampling.spec.cv import CVSpec
    cvs = [CVSpec("dx", "displacement", (0, 6), True, {"component": "x"}),
           CVSpec("ap", "axis_projection", (0, 1, (6, 7)), True, {"component": "proj"}),
           CVSpec("va", "vector_angle", (0, 1, 6, 7), True, {}),
           CVSpec("pl", "plane_distance", (0, 1, 2, 8), True, {}),
           CVSpec("mu", "dipole", (0, 1, 2, 3, 4, 5), True, {}),
           CVSpec("dc", "dihcor", ((0, 1, 2, 3, 1, 2, 3, 4),), True, {}),
           CVSpec("pk", "puckering", (0, 1, 2, 3, 4, 5), True, {"component": "qx"}),
           CVSpec("gs", "gyration_shape", (0, 1, 2, 3, 4, 5, 6, 7), True, {"type": "asphericity"}),
           CVSpec("dh", "dhenergy", ((0, 1, 2), (7, 8, 9)), True, {"ionic_strength": 0.1}),
           CVSpec("nq", "native_q", ((0, 6), (1, 7), (2, 9)), True,
                  {"reference": [float(np.linalg.norm(x[6] - x[0])), 0.4, 0.5]}),
           CVSpec("cy", "cylinder_count", (0, (1, 2), (6, 7, 8, 9)), True, {"radius": 0.4, "width": 0.05}),
           CVSpec("br", "bridge", ((0, 1), (2,), (6, 7, 8, 9)), True, {"r0": 0.4}),
           CVSpec("pd", "point_distance", ((0, 1, 2),), True, {"point": [1.2, 1.1, 0.9]}),
           CVSpec("pa", "plane_angle", (0, 1, 2, 6, 7, 8), True, {}),
           CVSpec("cmd", "contactmap_dist", ((0, 6), (1, 7)), True, {"r0": 0.4, "reference": [0.6, 0.3]}),
           CVSpec("hb", "hbond_count", (((0, 1), (2, 3)), (6, 7, 8)), True, {"r0": 0.3}),
           CVSpec("pc", "pca_projection", (0, 1, 2, 3, 4, 5), True,            # H101
                  {"reference": x[:6] + np.random.default_rng(8).normal(0, 0.03, (6, 3)),
                   "vector": np.random.default_rng(9).normal(size=(6, 3)) / np.sqrt(18.0)}),
           CVSpec("mnd", "min_distance", ((0, 1, 2), (6, 7, 8, 9)), True, {"beta": 50.0}),   # H102
           CVSpec("abt", "alphabeta", ((0, 1, 2, 3), (6, 7, 8, 9)), True, {"reference": [0.5, -1.0]}),   # H112
           CVSpec("cu", "custom", (), True, {"args": ["dx", "va", "mnd"],                                  # H132
                                              "func": "exp(-x^2)*cos(y) + max(x,z) - step(y-1)*sqrt(abs(z)+0.1)"}),
           CVSpec("cs", "custom", (), True, {"args": ["mnd"], "func": "select(step(x), x, sqrt(-x))"}),   # 2026-12-23
           CVSpec("vol", "cell", (), True, {})]
    biases = [BiasSpec(f"b{c.name}", "harmonic", (c.name,), {"kappa": 50.0, "at": 0.1}) for c in cvs[:-1]]
    biases += [BiasSpec("lin", "linear", ("dx",), {"kappa": 3.0, "at": 0.0}),
               BiasSpec("bv", "harmonic", ("vol",), {"kappa": 2.0, "at": 13.0}),
               BiasSpec("ext", "external", ("nq",), {"values": [0.0, 1.0, 4.0, 2.0, 0.5], "grid_min": 0.0,
                                                     "grid_max": 1.0})]
    return cvs, biases


def _eval(platform, cuda_graphs):
    import openmm as mm
    import openmm.unit as u
    from om_sampling.runtime.openmm_torchforce import PathABias
    s, x = _system()
    cvs, biases = _specs(x)
    pa = PathABias(cvs, biases, s, None, cuda_graphs=cuda_graphs, readout_device="cpu")
    assert pa.force_index is not None
    s.getForce(pa.force_index).setForceGroup(1)
    props = {"Precision": "double"} if platform == "CUDA" else {}
    c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(platform), props)
    c.setPositions(x * u.nanometer)
    out = []
    for _ in range(3):                                   # graph capture happens on the first calls: evaluate repeatedly
        st = c.getState(getEnergy=True, getForces=True, groups={1})
        out.append((st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
                    st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)))
    assert out[-1][0] != 0.0
    return out[-1]


def test_new_kinds_cuda_graphs_match_reference():
    import openmm as mm
    if "CUDA" not in [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]:
        pytest.skip("no CUDA platform")
    e_ref, f_ref = _eval("Reference", False)
    e_gpu, f_gpu = _eval("CUDA", True)
    de = abs(e_gpu - e_ref) / max(1.0, abs(e_ref))
    df = float(np.abs(f_gpu - f_ref).max()) / max(1.0, float(np.abs(f_ref).max()))
    print(f"  new kinds on CUDA + graphs: E {e_gpu:.10f} vs {e_ref:.10f} (rel {de:.1e}); forces rel {df:.1e}")
    assert de < 1e-8 and df < 1e-7
