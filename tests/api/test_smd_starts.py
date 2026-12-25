"""runtime.smd starting structures, seeds and the equilibration cache (2026-12-22, plan 12-16 tickets T138 / T139), on a
single particle in a harmonic well (Reference)."""
import os
import shutil

import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.cpu]


def _raw(**smd):
    return {"system": {"loader": "analytic", "model": "harmonic", "kx": 40.0, "positions": [[0.0, 0.0, 0.0]]},
            "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
            "biases": [{"name": "us", "kind": "harmonic", "cvs": ["x"], "kappa": 500.0, "at": 0.0}],
            "smd": {"bias": "us", "at_to": 0.3, "steps": 100, "replicas": 2, **smd},
            "run": {"steps": 100, "segment_steps": 20, "checkpoint_every": 5, "platform": "Reference",
                    "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.002, "seed": 100}}


def _go(tmp_path, out, **smd):
    from om_sampling.runtime.smd import run
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(_raw(**smd)))
    return run(str(p), str(tmp_path / out))


def _x0(d):
    from om_sampling.analysis.opes_dg import read_colvar
    names, data = read_colvar(os.path.join(d, "colvar.dat"))
    return data[0, names.index("x")]


def test_seed_plan():
    from om_sampling.runtime.smd import seed_plan
    p = seed_plan(7, 8, 1, True, True)
    assert len(p) == 32 and len(set(p.values())) == 32
    assert p["rep", 3] == 10 and p["rev", 3] == 1010          # the seeds of the pulls are those of 12-16
    with pytest.raises(ValueError, match="rep1 and rev0 would both use seed 1007"):
        seed_plan(7, 2, 1000, True, False)


def test_equilibrated_starts_and_cache(tmp_path):
    kw = dict(reverse=True, start="equilibrate", equil_steps=50)
    r = _go(tmp_path, "o", **kw)
    o = tmp_path / "o"
    assert r["starts"] == {"forward": "equilibrate", "reverse": "equilibrate"}
    x = {d: np.load(o / d / "equil.npz")["positions"][0, 0] for d in ("rep0", "rep1", "rev0", "rev1")}
    assert len(set(x.values())) == 4
    for d, v in x.items():
        assert _x0(o / d) == pytest.approx(v, abs=1e-9)          # the pull starts at the kept structure
    # unfinished set: one replica gone, one with a broken structure file and no pull yet; the others are not touched
    keep = (o / "rep0" / "colvar.dat").read_bytes()
    shutil.rmtree(o / "rev1")
    shutil.rmtree(o / "rep1")
    os.makedirs(o / "rep1")
    (o / "rep1" / "equil.npz").write_bytes(b"PK\x03\x04 cut off")
    again = _go(tmp_path, "o", **kw)
    assert again["work_final"] == r["work_final"] and again["bar"]["work_reverse"] == r["bar"]["work_reverse"]
    assert (o / "rep0" / "colvar.dat").read_bytes() == keep
    # another equilibration length: refused where the pull has started, made again where it has not
    with pytest.raises(ValueError, match=r"other \['equil_steps'\] and its pull has started"):
        _go(tmp_path, "o", **dict(kw, equil_steps=60))
    os.makedirs(tmp_path / "p" / "rep0")
    shutil.copy(o / "rep0" / "equil.npz", tmp_path / "p" / "rep0" / "equil.npz")
    _go(tmp_path, "p", **dict(kw, equil_steps=60))
    assert np.load(tmp_path / "p" / "rep0" / "equil.npz")["positions"][0, 0] != x["rep0"]


def test_fixed_and_given_starts(tmp_path):
    r = _go(tmp_path, "f")
    assert r["starts"] == {"forward": "fixed"} and _x0(tmp_path / "f" / "rep1") == 0.0      # unchanged default
    f, b = tmp_path / "f.npz", tmp_path / "b.npz"
    np.savez(f, positions=np.array([[[0.01, 0, 0]], [[-0.02, 0, 0]], [[0.5, 0, 0]]]))
    np.savez(b, positions=np.array([[[0.28, 0, 0]], [[0.31, 0, 0]]]))
    r = _go(tmp_path, "g", reverse=True, starts={"forward": str(f), "reverse": str(b)})
    assert [_x0(tmp_path / "g" / d) for d in ("rep0", "rep1", "rev0", "rev1")] == pytest.approx([0.01, -0.02, 0.28, 0.31])
    with pytest.raises(ValueError, match="at least 4"):
        _go(tmp_path, "h", replicas=4, reverse=True, starts={"forward": str(f), "reverse": str(b)})
