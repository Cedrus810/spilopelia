"""api.Job with run.steinhardt_neighbor_list (docs/design_api_neighbor_list.md; user 2026-11-15 N1 = "a": the key is
not part of the run identity because list mode gives the all-pairs numbers bit for bit). Free particles in a periodic
box with a q6 umbrella (force_backend molink, CUDA mixed):
  1. list on vs off, 400 steps each from the same start: colvar.dat (CV readout every segment) bitwise equal;
     run.json records the key;
  2. 200 steps with the list on, then resume to 400 with it off (identity unchanged, so the resume is accepted):
     equal to the uninterrupted run.
Needs OM_ES_MOLINK_BUILD = molink's neighbor-list build (np-) and module >= 0.8.3.
"""
import json
import os
import shutil

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest

from conftest import OUT
from test_molink_hydration_nlist import _has_lists

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set"),
              pytest.mark.skipif(not _has_lists(), reason="molink build without addNeighborList")]
N = 24
BOX = np.diag([2.6, 2.6, 2.6])
SW = {"r0": 0.30, "nn": 6, "cutoff_start": 0.35, "cutoff": 0.42}


def _system():
    s = mm.System()
    for _ in range(N):
        s.addParticle(12.0)
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
    nb = mm.NonbondedForce()                    # neighbor lists need a NonbondedForce with a cutoff >= the CV cutoff
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(0.9)
    for _ in range(N):
        nb.addParticle(0.0, 0.3, 0.0)
    s.addForce(nb)
    return s


def _raw(nl, steps):
    return {"cvs": [dict({"name": "q", "kind": "q6", "atoms": [list(range(N))]}, **SW)],
            "biases": [{"name": "us", "kind": "harmonic", "cvs": ["q"], "kappa": 300.0, "at": 0.3}],
            "run": {"steps": steps, "segment_steps": 25, "checkpoint_every": 4, "platform": "CUDA", "precision": "mixed",
                    "temperature_K": 300.0, "friction_per_ps": 5.0, "timestep_ps": 0.002, "seed": 20261115,
                    "force_backend": "molink", "steinhardt_neighbor_list": nl}}


def _run(outdir, nl, steps, start):
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    job = Job.from_config(config_from_dict(_raw(nl, steps)), system=_system(), positions=start, box=BOX,
                          outdir=str(outdir))
    job.run()
    return open(os.path.join(outdir, "colvar.dat")).read()     # the runner's boundary readout, bitwise (as tests/api)


def test_list_mode_through_api_and_resume_across_the_switch():
    rng = np.random.default_rng(1115)
    start = rng.normal(0, 0.25, (N, 3)) + 1.3
    base = os.path.join(OUT, "molink_api_nlist")
    shutil.rmtree(base, ignore_errors=True)
    off = _run(os.path.join(base, "off"), False, 400, start)
    on = _run(os.path.join(base, "on"), True, 400, start)
    rec = json.load(open(os.path.join(base, "on", "run.json")))["records"][0]
    assert rec["run"]["steinhardt_neighbor_list"] is True
    _run(os.path.join(base, "switch"), True, 200, start)
    sw = _run(os.path.join(base, "switch"), False, 400, start)
    rows = np.loadtxt(os.path.join(base, "off", "colvar.dat"), comments="#")
    print(f"\n  colvar rows {len(rows)}, q6 {rows[:, -1].min():.3f}..{rows[:, -1].max():.3f}; on == off {on == off}; "
          f"switched resume == off {sw == off}")
    assert on == off and sw == off
