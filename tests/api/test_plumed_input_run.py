"""A PLUMED input through spec.parse_plumed into a runnable Job (2026-12-16, TODOLIST 1215 H118): TORSION +
RESTRAINT SLOPE + METAD (WT, CALC_RCT, ACCELERATION) on ala2, the system / run blocks added to the parsed config;
200 steps at PACE 20 deposit 10 hills (steps 20 ... 200; none at step 0) and the results log carries rct and acc."""
import dataclasses
import glob
import json

import pytest

pytestmark = [pytest.mark.cpu]


def test_plumed_input_runs(tmp_path):
    from om_sampling.runtime.api import Job
    from om_sampling.spec import parse_plumed
    cfg = parse_plumed("""phi: TORSION ATOMS=5,7,9,15
s: RESTRAINT ARG=phi AT=0 KAPPA=0 SLOPE=0.5
m: METAD ARG=phi SIGMA=0.35 HEIGHT=1.2 PACE=20 BIASFACTOR=8 TEMP=300 GRID_MIN=-pi GRID_MAX=pi GRID_BIN=100 CALC_RCT ACCELERATION
""")
    extra = dict(cfg.extra, system={"loader": "ala2"}, sidecar=dict(cfg.extra["sidecar"], update_stride=1),
                 run={"steps": 200, "segment_steps": 20, "checkpoint_every": 5, "platform": "Reference",
                      "temperature_K": 300.0, "friction_per_ps": 1.0, "timestep_ps": 0.002, "seed": 20261216})
    d = tmp_path / "run"
    Job.from_config(dataclasses.replace(cfg, extra=extra), outdir=str(d)).run()
    recs = [json.loads(l) for f in glob.glob(str(d / "**" / "*.jsonl"), recursive=True) for l in open(f) if '"acc"' in l]
    summ = [r["summary"] for r in recs if isinstance(r.get("summary"), dict) and "acc" in r["summary"]]
    print(f"  last summary {summ[-1]}")
    assert summ[-1]["hills"] == 10 and "rct" in summ[-1]


def test_plumed_opes_input_runs(tmp_path):
    """H120: an OPES_METAD PLUMED input (with GRID_* and EXTRA_BIAS on a RESTRAINT, CALC_WORK) runs on ala2 through the
    normal runtime: 200 steps, PACE 20; the results log carries the work."""
    from om_sampling.runtime.api import Job
    from om_sampling.spec import parse_plumed
    cfg = parse_plumed("""phi: TORSION ATOMS=5,7,9,15
r: RESTRAINT ARG=phi AT=-1.2 KAPPA=5
o: OPES_METAD ARG=phi SIGMA=0.3 BARRIER=20 PACE=20 TEMP=300 CALC_WORK EXTRA_BIAS=r.bias GRID_MIN=-pi GRID_MAX=pi GRID_BIN=100
""")
    extra = dict(cfg.extra, system={"loader": "ala2"}, sidecar=dict(cfg.extra["sidecar"], update_stride=1),
                 run={"steps": 200, "segment_steps": 20, "checkpoint_every": 5, "platform": "Reference",
                      "temperature_K": 300.0, "friction_per_ps": 1.0, "timestep_ps": 0.002, "seed": 20261216})
    d = tmp_path / "run"
    Job.from_config(dataclasses.replace(cfg, extra=extra), outdir=str(d)).run()
    recs = [json.loads(l) for f in glob.glob(str(d / "**" / "*.jsonl"), recursive=True) for l in open(f) if '"work"' in l]
    summ = [r["summary"] for r in recs if isinstance(r.get("summary"), dict) and "work" in r["summary"]]
    print(f"  last summary {summ[-1]}")
    assert summ[-1]["deposited"] == 10
