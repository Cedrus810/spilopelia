"""runtime.hrex (2026-12-16, TODOLIST 1215 H47): generic Hamiltonian replica exchange over global parameters.

Equivalence: windows over the harmonic bias's "us_at_x" equal to runtime.reus's windows give the same exchange
history (replica_windows.dat identical) and the same CV rows (same seeds; the swap criterion from total-energy
differences instead of the bias energies, equal up to round-off, which decides no swap here). Resume row for row; the
window configs carry the window's at (analysis.umbrella-ready); unknown parameter names are refused.
"""
import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.cpu]
AT = [-0.3, -0.15, 0.0, 0.15, 0.3]


def _raw(steps):
    return {"system": {"loader": "analytic", "model": "harmonic", "kx": 40.0, "positions": [[0.0, 0.0, 0.0]]},
            "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
            "biases": [{"name": "us", "kind": "harmonic", "cvs": ["x"], "kappa": 200.0, "at": 0.0}],
            "run": {"steps": steps, "segment_steps": 10, "checkpoint_every": 2, "platform": "Reference",
                    "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.004, "seed": 20261215}}


def _write(tmp_path, name, raw):
    p = tmp_path / f"{name}.yaml"
    p.write_text(yaml.safe_dump(raw))
    return str(p)


def _cv_rows(d, w, col):
    return [l.split()[col] for l in open(d / f"win{w}" / "colvar.dat") if not l.startswith("#")]


def test_hrex_equals_reus_and_resumes(tmp_path):
    from om_sampling.runtime.hrex import HREX
    from om_sampling.runtime.reus import REUS
    from om_sampling.spec.config import load_config
    r1 = _raw(2000)
    r1["reus"] = {"bias": "us", "at": AT, "exchange_every": 50, "seed": 3}
    REUS(_write(tmp_path, "reus", r1), str(tmp_path / "reus")).run()
    r2 = _raw(2000)
    r2["hrex"] = {"windows": [{"us_at_x": a} for a in AT], "exchange_every": 50, "seed": 3}
    cfg = _write(tmp_path, "hrex", r2)
    h = HREX(cfg, str(tmp_path / "h")).run()
    assert open(tmp_path / "reus" / "replica_windows.dat").read() == open(tmp_path / "h" / "replica_windows.dat").read()
    for w in range(len(AT)):
        assert _cv_rows(tmp_path / "reus", w, 3) == _cv_rows(tmp_path / "h", w, 4)
        assert load_config(str(tmp_path / "h" / f"win{w}" / "config.resolved.yaml")).biases[0].parameters["at"] == (AT[w],)
    HREX(cfg, str(tmp_path / "b")).run(1000)
    HREX(cfg, str(tmp_path / "b")).run(2000)
    for w in range(len(AT)):
        assert _cv_rows(tmp_path / "h", w, 4) == _cv_rows(tmp_path / "b", w, 4)
    print("  hrex acceptance", [round(x, 2) for x in h["acceptance"]])


def test_refusal(tmp_path):
    from om_sampling.runtime.hrex import HREX
    r = _raw(100)
    r["hrex"] = {"windows": [{"nope": 1.0}, {"nope": 2.0}], "exchange_every": 50}
    with pytest.raises(ValueError, match="not global parameters"):
        HREX(_write(tmp_path, "bad", r), str(tmp_path / "x")).run()


def test_hrex_energies_mbar_matches_umbrella(tmp_path):
    """energies: true + analysis.hrex (TODOLIST 1215 H48): on bias windows the total-energy MBAR equals the
    bias-energy MBAR (umbrella.mbar on opes_dg.static_energy) on the same rows, F in window 2 included (the common
    force-field energy cancels; round-off only: within 1e-6)."""
    import json
    from om_sampling.analysis import hrex as ah
    from om_sampling.analysis import umbrella
    from om_sampling.runtime.hrex import HREX
    r = _raw(4000)
    r["hrex"] = {"windows": [{"us_at_x": a} for a in AT], "exchange_every": 50, "seed": 3, "energies": True}
    d = tmp_path / "e"
    HREX(_write(tmp_path, "e", r), str(d)).run()
    out = tmp_path / "h.json"
    assert ah.main([str(d), "--cv", "x", "--window", "2", "--bins", "12", "--range=-0.35,0.35", "--cv2", "x",
                    "--out", str(out)]) == 0
    h = json.load(open(out))
    wins = umbrella.load_windows([str(d / f"win{w}") for w in range(len(AT))], 0.1)
    names = wins[0][2]
    data = np.vstack([w[3] for w in wins])
    from om_sampling.analysis.opes_dg import static_energy
    kt = h["kT"]
    ub = np.array([static_energy(w[1], names, data)[0] for w in wins]) / kt     # bias-only reduced energies
    n_k = np.array([len(w[3]) for w in wins])
    f, _, _ = umbrella.mbar(ub, n_k)
    lw = -ub[2] - umbrella._lse(np.log(n_k)[:, None] + f[:, None] - ub, axis=0)
    edges = np.linspace(-0.35, 0.35, 13)
    edges[-1] = np.nextafter(edges[-1], np.inf)
    Fu = umbrella.fes_1d(data[:, names.index("x")], lw - umbrella._lse(lw), edges, kt)
    Fh = np.array([np.nan if v is None else v for v in h["F"]])
    fh = np.array(h["f_k"])
    assert len(h["fes2"]["F"]) == 12                                                                     # H72
    assert len(h["f_k_err"]) == len(AT) and h["f_k_err"][0] == 0.0 and all(e > 0 for e in h["f_k_err"][1:])   # H62
    ok = np.isfinite(Fu) & np.isfinite(Fh)
    print(f"  hrex MBAR: max|f_k - bias-only| {np.abs(fh - f).max():.1e} kT, max|F - bias-only| "
          f"{np.abs(Fh - Fu)[ok].max():.1e} kJ/mol")
    assert np.abs(fh - f).max() < 1e-6 and ok.sum() >= 8 and np.abs(Fh - Fu)[ok].max() < 1e-6
    assert np.array_equal(np.isfinite(Fu), np.isfinite(Fh))


def test_threads_equal_serial(tmp_path):
    """hrex / rest2 threads (TODOLIST 1215 H60): refused on Reference; on CUDA a thread pool gives the serial rows
    exactly for hrex (analytic system: own Context and random stream per replica). rest2 shares the code path; on ala2
    with PME the CUDA forces are not bitwise reproducible run to run (atomic sums; serial and threaded rows differed by
    1e-10 rad after 10 steps, 2026-12-16), so there only a threaded run is checked to complete with exchanges."""
    import openmm as mm
    from om_sampling.runtime.hrex import HREX
    from om_sampling.runtime.rest2 import REST2
    r = _raw(1000)
    r["hrex"] = {"windows": [{"us_at_x": a} for a in AT], "exchange_every": 50, "seed": 3, "threads": 3}
    with pytest.raises(ValueError, match="CUDA / OpenCL"):
        HREX(_write(tmp_path, "ref", r), str(tmp_path / "ref"))
    if "CUDA" not in [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]:
        pytest.skip("no CUDA platform")
    for name, threads in (("ser", 1), ("thr", 3)):
        rr = _raw(1000)
        rr["run"]["platform"] = "CUDA"
        rr["hrex"] = {"windows": [{"us_at_x": a} for a in AT], "exchange_every": 50, "seed": 3, "threads": threads,
                      "devices": [0]}
        HREX(_write(tmp_path, f"h{name}", rr), str(tmp_path / f"h{name}")).run()
    for w in range(len(AT)):
        assert _cv_rows(tmp_path / "hser", w, 4) == _cv_rows(tmp_path / "hthr", w, 4)
    for name, threads in (("thr", 3),):
        rr = {"system": {"loader": "ala2"}, "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}],
              "rest2": {"lambdas": [1.0, 0.85, 0.7], "solute_residues": [0, 1, 2], "exchange_every": 20, "seed": 2,
                        "threads": threads, "devices": [0]},
              "run": {"steps": 200, "segment_steps": 10, "checkpoint_every": 5, "platform": "CUDA",
                      "temperature_K": 300.0, "friction_per_ps": 1.0, "timestep_ps": 0.002, "seed": 20261216}}
        res = REST2(_write(tmp_path, f"r{name}", rr), str(tmp_path / f"r{name}")).run()
    assert res["rounds"] == 10 and sum(res["attempts"]) == 10
    assert all(len(_cv_rows(tmp_path / "rthr", w, 4)) > 0 for w in range(3))
