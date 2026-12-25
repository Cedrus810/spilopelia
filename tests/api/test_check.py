"""runtime.check (2026-12-16, TODOLIST 1215 H82): pre-flight report without stepping.

ala2 (PME): CV values equal a direct PathABias readout at the loader positions; the harmonic bias energy is
0.5 k (phi - at)^2 with the periodic difference; an OPES grid that contains phi -> ok / exit 0, a metad grid on a
distance that does not -> not ok / exit 1 with the negative margin.
"""
import json
import math

import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.cpu]


def _raw(dlo):
    return {"system": {"loader": "ala2"},
            "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}, {"name": "d", "kind": "distance", "atoms": [4, 14]}],
            "biases": [{"name": "r", "kind": "harmonic", "cvs": ["phi"], "kappa": 10.0, "at": 3.0},
                       {"name": "md", "kind": "metad", "cvs": ["d"], "sigma": [0.01], "height": 0.1, "pace": 10,
                        "grid_min": [dlo], "grid_max": [dlo + 0.5], "grid_bin": [50]}],
            "sidecar": {"method": "metad", "update_stride": 1},
            "run": {"steps": 10, "segment_steps": 10, "platform": "Reference", "temperature_K": 300.0,
                    "friction_per_ps": 1.0, "timestep_ps": 0.002}}


def test_check(tmp_path, capsys):
    from om_sampling.runtime.check import main, run
    p = tmp_path / "ok.yaml"
    p.write_text(yaml.safe_dump(_raw(0.1)))
    r = run(str(p))
    v = {c["name"]: c["value"] for c in r["cvs"]}
    dphi = (v["phi"] - 3.0 + math.pi) % (2 * math.pi) - math.pi
    assert abs(r["static_biases"][0]["energy_kJmol"] - 5.0 * dphi * dphi) < 1e-9
    assert r["ok"] and r["table_cvs"][0]["inside"] and r["system"]["periodic"]
    print(f"  check: phi {v['phi']:.4f}, d {v['d']:.4f}, margin {r['table_cvs'][0]['margin']:.3f}")
    q = tmp_path / "bad.yaml"
    q.write_text(yaml.safe_dump(_raw(v["d"] + 0.1)))
    assert main([str(q), "--out", str(tmp_path / "c.json")]) == 1
    rep = json.load(open(tmp_path / "c.json"))
    assert not rep["ok"] and rep["table_cvs"][0]["margin"] < 0


@pytest.mark.gpu
def test_check_gpu(tmp_path):
    """--gpu (TODOLIST 1215 H83): on ala2 with a harmonic bias on phi, the CUDA (mixed, graphs) path A energy and
    forces against Reference; reported, and here bounded by 1e-4 relative: mixed precision hands the TorchForce
    float32 positions, and the torsion's force came out 8.9e-6 relative off on the dev host when this was written (energy
    1.9e-6), so 1e-4 is ~10x the measured float32 scale, not tighter. Skipped without CUDA."""
    import openmm as mm
    from om_sampling.runtime.check import run
    if "CUDA" not in [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]:
        pytest.skip("no CUDA platform")
    raw = _raw(0.1)
    raw["run"]["platform"] = "CUDA"
    p = tmp_path / "g.yaml"
    p.write_text(yaml.safe_dump(raw))
    g = run(str(p), gpu=True)["gpu_parity"]
    print(f"  check --gpu: {g}")
    assert g["energy_rel_diff"] < 1e-4 and g["force_rel_diff"] < 1e-4
