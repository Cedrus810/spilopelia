"""api.Job with run.molink_async (2026-11-24, user "做"): molink's MOLINKForce async execution (gather on the Context's
stream, module / scatter on a side stream overlapping OpenMM's bonded / nonbonded / PME, joined in post-computation;
molink/docs/MOLINK_ASYNC_EXECUTION_DESIGN.md). Same numbers as the synchronous run, so the key is recorded in run.json but
is not part of the run identity (as the neighbor-list keys, test_molink_api_nlist).
  1. q6 umbrella on free particles with a NonbondedForce (something to overlap) and molink's neighbor list, path A:
     async on vs off, 400 steps from the same start: colvar.dat bitwise equal; run.json records the key; 200 steps
     async, then resume to 400 synchronous: equal to the uninterrupted run;
  2. composite (two OPES components, PathBMulti of PathBMolink) on DoubleWell2D: async on vs off, colvar and both
     components' kernels bitwise equal (every MOLINKForce of the job is switched);
  3. refused with force_backend torch and for a non-bool value.
Needs OM_ES_MOLINK_BUILD = molink's async build (async-20261124T204854 or later); the async tests skip on older builds.
"""
import json
import os
import shutil

import numpy as np
import pytest

from conftest import OUT
from test_molink_api_nlist import BOX, _system as _q6_system
from test_molink_api_nlist import _raw as _q6_raw

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]


def _has_async():
    try:
        from om_sampling.runtime.molink_force import molinkforce
        return hasattr(molinkforce().MOLINKForce, "setAsyncExecution")
    except Exception:
        return False


needs_async = pytest.mark.skipif(not _has_async(), reason="molink build without setAsyncExecution")


def _q6_run(outdir, on, steps, start):
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    raw = _q6_raw(True, steps)
    raw["run"]["molink_async"] = on
    Job.from_config(config_from_dict(raw), system=_q6_system(), positions=start, box=BOX, outdir=str(outdir)).run()
    return open(os.path.join(outdir, "colvar.dat")).read()


@needs_async
def test_async_q6_bitwise_and_resume_across_the_switch():
    rng = np.random.default_rng(1124)
    start = rng.normal(0, 0.25, (24, 3)) + 1.3
    base = os.path.join(OUT, "molink_async_q6")
    shutil.rmtree(base, ignore_errors=True)
    off = _q6_run(os.path.join(base, "off"), False, 400, start)
    on = _q6_run(os.path.join(base, "on"), True, 400, start)
    rec = json.load(open(os.path.join(base, "on", "run.json")))["records"][0]
    _q6_run(os.path.join(base, "switch"), True, 200, start)
    sw = _q6_run(os.path.join(base, "switch"), False, 400, start)
    rows = np.loadtxt(os.path.join(base, "off", "colvar.dat"), comments="#")
    print(f"\n  colvar rows {len(rows)}, q6 {rows[:, -1].min():.3f}..{rows[:, -1].max():.3f}; async == sync {on == off}; "
          f"async 200 + sync resume == sync {sw == off}")
    assert rec["run"]["molink_async"] is True
    assert on == off and sw == off


@needs_async
def test_async_composite_bitwise():
    from test_molink_composite import CK, N, _logs, _raw
    from om_sampling.models import DoubleWell2D
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    out = {}
    for on in (False, True):
        raw = _raw()
        raw["biases"][1].update(grid_min=[-1.5], grid_max=[1.5], grid_bin=[120])
        raw["run"] = {"platform": "CUDA", "precision": "mixed", "segment_steps": N, "checkpoint_every": CK,
                      "force_backend": "molink", "temperature_K": 300.0, "friction_per_ps": 5.0,
                      "timestep_ps": 0.002, "seed": 20261124, "molink_async": on}
        d = os.path.join(OUT, "molink_async_composite", "on" if on else "off")
        shutil.rmtree(d, ignore_errors=True)
        from om_sampling.sidecar.state_store import default_workdir, remove_workdir
        remove_workdir(default_workdir(os.path.join(d, "sidecar")))
        Job.from_config(config_from_dict(raw), system=DoubleWell2D().create_system(), positions=[[-0.5, 0.05, 0.0]],
                        outdir=d).run(400)
        out[on] = (open(os.path.join(d, "colvar.dat")).read(), _logs(d))
    nk = {k: v.count("\n") for k, v in out[True][1].items()}
    print(f"\n  composite async: kernels {nk}; colvar equal {out[True][0] == out[False][0]}; "
          f"kernels equal {out[True][1] == out[False][1]}")
    assert all(v > 0 for v in nk.values())
    assert out[True] == out[False]


def test_async_refused_off_molink():
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    raw = _q6_raw(False, 50)
    raw["run"].update(force_backend="torch", molink_async=True)
    with pytest.raises(ValueError, match="molink_async"):
        Job.from_config(config_from_dict(raw), system=_q6_system(), positions=np.full((24, 3), 1.3), box=BOX,
                        outdir=os.path.join(OUT, "molink_async_refused"))
    raw = _q6_raw(False, 50)
    raw["run"]["molink_async"] = "yes"
    with pytest.raises(ValueError, match="molink_async"):
        Job.from_config(config_from_dict(raw), system=_q6_system(), positions=np.full((24, 3), 1.3), box=BOX,
                        outdir=os.path.join(OUT, "molink_async_refused"))
