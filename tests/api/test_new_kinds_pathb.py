"""Every CV kind added 2026-12-15/16 as the CV of a path B MetaD bias on ala2 (PME, Reference, 20 steps; TODOLIST
1215 H77): the CustomCVForce wrapping a one-CV TorchForce builds (dependency closure included), the run completes and
the CV column is finite. A smoke test of the wiring, not of the sampling.
"""
import math

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]


def _ala2_indices():
    import os
    import openmm.app as app
    from om_sampling.runtime.api import ala2_data_dir
    top = app.AmberPrmtopFile(os.path.join(ala2_data_dir(None), "alanine-dipeptide.prmtop")).topology
    res = list(top.residues())
    o_ace = [a.index for a in res[0].atoms() if a.name == "O"][0]
    n_nme = [a.index for a in res[2].atoms() if a.name == "N"][0]
    wat = [a.index for r in res[3:] for a in r.atoms() if a.name == "O"]
    heavy = [a.index for r in res[:3] for a in r.atoms() if a.element.symbol != "H"]
    return o_ace, n_nme, wat, heavy


O_ACE, N_NME, WAT, HEAVY = _ala2_indices()
CASES = {
    "displacement": ({"atoms": [4, 14], "component": "x"}, (-3.0, 3.0)),
    "axis_projection": ({"atoms": [4, 6, 14], "component": "proj"}, (-3.0, 3.0)),
    "vector_angle": ({"atoms": [4, 6, 14, 16]}, (-0.1, 3.3)),
    "plane_distance": ({"atoms": [4, 6, 8, 14]}, (-3.0, 3.0)),
    "plane_angle": ({"atoms": [4, 6, 8, 14, 16, 18]}, (-0.1, 3.3)),
    "dipole": ({"atoms": list(range(22))}, (0.0, 5.0)),
    "dihcor": ({"atoms": [[4, 6, 8, 14, 6, 8, 14, 16]]}, (-0.1, 1.1)),
    "gyration_shape": ({"atoms": HEAVY, "type": "asphericity"}, (0.0, 2.0)),
    "dhenergy": ({"atoms": [list(range(0, 11)), list(range(11, 22))], "ionic_strength": 0.1}, (-2000.0, 2000.0)),
    "native_q": ({"atoms": [[4, 14], [1, 16]], "reference": [0.5, 0.6]}, (-0.1, 1.1)),
    "cylinder_count": ({"atoms": [4, 14, WAT[:100]], "radius": 0.5}, (-1.0, 101.0)),
    "bridge": ({"atoms": [[O_ACE], [N_NME], WAT], "r0": 0.35}, (-0.5, 10.0)),
    "point_distance": ({"atoms": [4], "point": [1.0, 1.0, 1.0]}, (0.0, 5.0)),
    "contactmap_dist": ({"atoms": [[4, 14], [1, 16]], "r0": 0.4, "reference": [0.5, 0.2]}, (-0.1, 3.0)),
    "cell": ({"atoms": []}, (20.0, 50.0)),
    "hbond_count": ({"atoms": [[[N_NME, N_NME + 1]], "sel:water name=O"]}, (-0.5, 10.0)),
    "pca_projection": ({"atoms": HEAVY, "reference": np.random.default_rng(1).normal(0, 0.2, (len(HEAVY), 3)).tolist(),
                        "vector": (np.random.default_rng(2).normal(size=(len(HEAVY), 3))
                                   / np.sqrt(3 * len(HEAVY))).tolist()}, (-3.0, 3.0)),          # H101
    "min_distance": ({"atoms": [[O_ACE], "sel:water name=O"], "beta": 50.0}, (0.0, 1.5)),                 # H102
    "alphabeta": ({"atoms": [[4, 6, 8, 14], [6, 8, 14, 16]], "reference": [-1.4, 1.2]}, (-0.1, 2.1)),     # H112
}


@pytest.mark.parametrize("platform", ["Reference", pytest.param("CUDA", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("kind", sorted(CASES))
def test_kind_as_metad_cv(tmp_path, kind, platform):
    """CUDA (TODOLIST 1215 H81): the same on the GPU with CUDA Graphs on (cuda_graphs is the run default); skipped
    without a CUDA platform."""
    import openmm as mm
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    if platform == "CUDA" and "CUDA" not in [mm.Platform.getPlatform(i).getName()
                                             for i in range(mm.Platform.getNumPlatforms())]:
        pytest.skip("no CUDA platform")
    spec, (lo, hi) = CASES[kind]
    raw = {"system": {"loader": "ala2"},
           "cvs": [dict({"name": "c", "kind": kind}, **spec)],
           "biases": [{"name": "md", "kind": "metad", "cvs": ["c"], "sigma": [(hi - lo) / 50], "height": 0.1,
                       "pace": 10, "grid_min": [lo], "grid_max": [hi], "grid_bin": [200], "biasfactor": 10.0,
                       "temperature": 300.0}],
           "sidecar": {"method": "metad", "update_stride": 1},
           "run": {"steps": 20, "segment_steps": 10, "checkpoint_every": 10, "platform": platform,
                   "temperature_K": 300.0, "friction_per_ps": 1.0, "timestep_ps": 0.002, "seed": 20261216}}
    d = tmp_path / f"{kind}_{platform}"
    Job.from_config(config_from_dict(raw), outdir=str(d)).run()
    rows = [l.split() for l in open(d / "colvar.dat") if not l.startswith("#")]
    head = open(d / "colvar.dat").readline().split()[2:]
    v = [float(r[head.index("c")]) for r in rows]
    print(f"  {kind} {platform}: {len(rows)} rows, c = {v[0]:.4f} .. {v[-1]:.4f}")
    assert len(rows) == 3 and all(math.isfinite(x) and lo <= x <= hi for x in v)
