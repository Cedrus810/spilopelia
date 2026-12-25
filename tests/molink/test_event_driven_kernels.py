"""runtime.event_driven with `kernels` (2026-12-24, TODOLIST C): search -> analysis.auto_projection -> opes_kernels on the native path, one particle in a double well
along x, CUDA. biased.yaml is a plain opes_kernels config whose first row is the event's direction; the biased runs go to the other well and back; a rerun does no MD."""
import json
import os

import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]
READ = ["x", "y", "z"]


def _config(tmp_path, **kernels):
    raw = {"system": {"loader": "analytic", "model": "doublewell", "barrier": 9.0, "mass": 12.0},
           "cvs": [{"name": n, "kind": "position", "atoms": [0], "component": n, "pbc": False} for n in READ], "sidecar": {"method": "opes_kernels", "update_stride": 5},
           "run": {"steps": 1, "segment_steps": 10, "checkpoint_every": 50, "platform": "CUDA", "precision": "mixed", "force_backend": "molink", "temperature_K": 300.0,
                   "friction_per_ps": 5.0, "timestep_ps": 0.004, "seed": 11},
           "event_driven": {"trajectories": 3, "steps": 60000, "chunk_steps": 20000, "verify": {"runs": 2, "steps": 20000}, "states": {"A": "x=-2,-0.3", "B": "x=0.3,2"}, "readouts": READ,
                            "events": {"reference": [0, 200], "calibrate": 300, "ridge": 0.1, "width": 5, "factor": 2.0, "gap": 20, "background": 100},
                            "kernels": {"barrier": 20.0, "temperature": 300.0, "pace": 50, "capacity": 1024, "lag": 5, **kernels}}}
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw))
    return str(p)


def test_search_to_kernels(tmp_path):
    from om_sampling.runtime.event_driven import run
    from om_sampling.spec.config import load_config
    c, out = _config(tmp_path), tmp_path / "o"
    r = run(c, str(out))
    e, b = r["event"], load_config(str(out / "biased.yaml")).biases[0]
    A, d = np.array(b.parameters["projection"]), np.array(e["direction"])
    print(f"\n  rows {[(q['source'], round(q['relaxation_ps'], 2)) for q in e['rows']['event']]}, row norm {e['row_norm']}")
    for q in r["verify"]:
        print("  ", q["arm"], q["run"], "passages", q["passages"], "A-B", q["transitions"])
    assert b.kind == "opes_kernels" and list(b.cvs) == READ and e["rows"]["event"][0]["source"] == "event"
    assert abs(A[0] @ d / np.linalg.norm(A[0]) / np.linalg.norm(d)) > 1 - 1e-9 and list(b.parameters["sigma"]) == [1.0] * len(A)
    ev = [q for q in r["verify"] if q["arm"] == "event"]
    assert len(ev) == 2 and all(sum(q["transitions"].values()) > 0 for q in ev) and set(ev[0]["passages"]) == {"first_half", "second_half"}
    assert run(c, str(out)) == r


def test_wrong_parameters_fail_before_the_search(tmp_path):
    from om_sampling.runtime.event_driven import options
    from om_sampling.spec.config import load_config
    with pytest.raises(ValueError, match="unknown opes_kernels parameters"):
        options(load_config(_config(tmp_path, typo=1)))
    with pytest.raises(ValueError, match="pace"):
        options(load_config(_config(tmp_path, pace=30)))
    raw = yaml.safe_load(open(_config(tmp_path)))
    raw["event_driven"].pop("readouts")
    (tmp_path / "d.yaml").write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="go together"):
        options(load_config(str(tmp_path / "d.yaml")))
