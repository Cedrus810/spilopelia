"""analysis.driver (2026-12-16, TODOLIST 1215 H53): CVs of a config on a trajectory after the fact.

ala2 explicit (Reference, 100 steps, DCD every 10 steps: frame k = step 10 k): the driver's phi / psi / a distance per
frame equal the run's own colvar.dat rows at those steps within 1e-4 (rad / nm): the DCD stores float32 Angstrom
(relative rounding 6e-8 on ~30 A coordinates ~ 2e-6 A per coordinate, amplified by 1 / (bond length) in a torsion;
the measured maximum is printed); the bias column equals bias.reference.energy of the driver's own CV values.
"""
import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.cpu]


def test_driver_matches_run_readout(tmp_path):
    from om_sampling.analysis.driver import run
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    raw = {"system": {"loader": "ala2"},
           "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"},
                   {"name": "psi", "kind": "torsion", "atoms": "psi:1"},
                   {"name": "d", "kind": "distance", "atoms": [4, 14]}],
           "biases": [{"name": "r", "kind": "harmonic", "cvs": ["d"], "kappa": 100.0, "at": 0.5}],
           "run": {"steps": 100, "segment_steps": 10, "checkpoint_every": 100, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 1.0, "timestep_ps": 0.002, "seed": 20261216,
                   "trajectory": {"every_steps": 10}}}
    d = tmp_path / "run"
    Job.from_config(config_from_dict(raw), outdir=str(d)).run()
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw))
    out = run(str(p), str(d / "trajectory.dcd"), out=str(tmp_path / "drv.dat"))
    lines = [l.split() for l in open(out) if not l.startswith("#")]
    head = open(out).readline().split()[2:]
    rows = [l.split() for l in open(d / "colvar.dat") if not l.startswith("#")]
    chead = open(d / "colvar.dat").readline().split()[2:]
    col = {int(r[0]): r for r in rows}
    worst = 0.0
    for l in lines:
        k = int(l[0])
        for name in ("phi", "psi", "d"):
            a = float(l[head.index(name)])
            b = float(col[10 * k][chead.index(name)])
            dd = abs(a - b)
            dd = min(dd, 2 * np.pi - dd) if name != "d" else dd
            worst = max(worst, dd)
        dv = float(l[head.index("d")])
        assert abs(float(l[head.index("bias_kJmol")]) - 50.0 * (dv - 0.5) ** 2) < 1e-9
    print(f"  driver: {len(lines)} frames, max |driver - run readout| {worst:.1e}")
    assert len(lines) == 11 and worst < 1e-4
