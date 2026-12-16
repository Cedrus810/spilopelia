"""runtime.energy_decomp (2026-12-16, TODOLIST 1215 H95).

ala2 (PME, Reference) with a harmonic bias on phi: one entry per Force plus the TorchForce last; the sum over the
groups equals the total energy (1e-6 relative: PME is evaluated per group, the reciprocal part only in the
NonbondedForce's group, so the split is exact up to round-off; measured difference printed); the TorchForce entry equals
0.5 k (phi - at)^2 with the periodic difference (1e-9 kJ/mol).
"""
import math

import pytest
import yaml

pytestmark = [pytest.mark.cpu]


def test_decomp(tmp_path):
    from om_sampling.runtime.check import run as check
    from om_sampling.runtime.energy_decomp import run
    raw = {"system": {"loader": "ala2"}, "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}],
           "biases": [{"name": "r", "kind": "harmonic", "cvs": ["phi"], "kappa": 10.0, "at": 2.0}],
           "run": {"steps": 10, "segment_steps": 10, "platform": "Reference", "temperature_K": 300.0,
                   "friction_per_ps": 1.0, "timestep_ps": 0.002}}
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw))
    r = run(str(p))
    f = r["frames"][0]
    print(f"  decomp: {r['forces']}; total {f['total']:.4f}, sum {f['sum_of_groups']:.4f}")
    assert r["forces"][-1].startswith("TorchForce")
    assert abs(f["sum_of_groups"] - f["total"]) < 1e-6 * abs(f["total"])
    phi = check(str(p))["cvs"][0]["value"]
    d = (phi - 2.0 + math.pi) % (2 * math.pi) - math.pi
    assert abs(f["energies"][r["forces"][-1]] - 5.0 * d * d) < 1e-9
