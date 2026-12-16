"""Cross-module example (ROADMAP_v2 §4 "first cross-module example", minimal form on ala2; TODOLIST 1215 H76):
water bridge CV -> frozen TorchScript scalar CV -> OPES -> resume.

ala2 in water (PME, Reference): CVs phi, its cos / sin (trig), a `bridge` count (ACE O and NME N bridged by any water
oxygen), and a `model` CV = a frozen linear TorchScript module of (cos phi, sin phi, bridge); OPES_METAD on the model
CV through the Sidecar. A 300-step run and a 150-step run resumed to 300 give the same rows up to round-off (the OPES
table rebuilt from the saved state differs from the incrementally built one in the last bits: rows agreed to 1e-13 at
step 210 when this was written; bound 1e-8 absolute, the printed maximum is the measurement), the OPES state holds
kernels, and the colvar's model column equals the module applied to
the recorded arguments (1e-12).
"""
import os

import numpy as np
import pytest
import torch
import yaml

pytestmark = [pytest.mark.cpu]


class _Lin(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor([0.8, -0.5, 0.3], dtype=torch.float64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x * self.w).sum().reshape(1)


def _raw(tmp_path, steps):
    import openmm.app as app
    from om_sampling.runtime.api import ala2_data_dir
    top = app.AmberPrmtopFile(os.path.join(ala2_data_dir(None), "alanine-dipeptide.prmtop")).topology
    res = list(top.residues())
    o_ace = [a.index for a in res[0].atoms() if a.name == "O"][0]
    n_nme = [a.index for a in res[2].atoms() if a.name == "N"][0]
    wat = [a.index for r in res[3:] for a in r.atoms() if a.name == "O"]
    path = str(tmp_path / "lin.pt")
    if not os.path.exists(path):
        torch.jit.save(torch.jit.script(_Lin()), path)
    return {"system": {"loader": "ala2"},
            "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"},
                    {"name": "cphi", "kind": "trig", "args": ["phi"], "function": "cos"},
                    {"name": "sphi", "kind": "trig", "args": ["phi"], "function": "sin"},
                    {"name": "br", "kind": "bridge", "atoms": [[o_ace], [n_nme], wat], "r0": 0.35},
                    {"name": "m", "kind": "model", "args": ["cphi", "sphi", "br"], "file": path, "dtype": "float64"}],
            "biases": [{"name": "op", "kind": "opes_metad", "cvs": ["m"], "sigma": [0.05], "barrier": 10.0,
                        "pace": 10, "temperature": 300.0, "grid_min": [-3.0], "grid_max": [3.0], "grid_bin": [300]}],
            "sidecar": {"method": "opes", "update_stride": 1},
            "run": {"steps": steps, "segment_steps": 10, "checkpoint_every": 5, "platform": "Reference",
                    "temperature_K": 300.0, "friction_per_ps": 1.0, "timestep_ps": 0.002, "seed": 20261216}}


def _rows(d):
    return [l for l in open(os.path.join(d, "colvar.dat")) if not l.startswith("#")]


def test_bridge_model_opes_resume(tmp_path):
    from molink.runtime.sidecar_runner import read_checkpoint_state
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    Job.from_config(config_from_dict(_raw(tmp_path, 300)), outdir=a).run()
    Job.from_config(config_from_dict(_raw(tmp_path, 300)), outdir=b).run(150)
    Job.from_config(config_from_dict(_raw(tmp_path, 300)), outdir=b).run(300)
    ra, rb = _rows(a), _rows(b)
    xa = np.array([[float(v) for v in l.split()] for l in ra])
    xb = np.array([[float(v) for v in l.split()] for l in rb])
    assert xa.shape == xb.shape and int(xa[-1, 0]) == 300
    diff = float(np.abs(xa - xb).max())
    assert diff < 1e-8
    st = read_checkpoint_state(os.path.join(a, "state.json"))
    kern = st["sidecar"]["state"]["lanes"]["method"]["method"]
    assert any(k in kern for k in ("kernels", "kernels_center")), sorted(kern)[:10]
    head = open(os.path.join(a, "colvar.dat")).readline().split()[2:]
    x = np.array([[float(v) for v in l.split()] for l in ra])
    m = x[:, head.index("cphi")] * 0.8 - 0.5 * x[:, head.index("sphi")] + 0.3 * x[:, head.index("br")]
    print(f"  cross-module: max |resumed - straight| {diff:.1e}; {len(ra)} rows, bridge range {x[:, head.index('br')].min():.3f}..{x[:, head.index('br')].max():.3f}")
    assert np.abs(m - x[:, head.index("m")]).max() < 1e-12
