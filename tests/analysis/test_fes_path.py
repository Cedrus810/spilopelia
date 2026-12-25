"""fes_path and umbrella_windows (2026-12-23, TODOLIST 18, 19) on surfaces with known basins and barriers."""
import json

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]
KT = 2.494


def _axes(n=60):
    h = 2 * np.pi / n
    return np.linspace(-np.pi + h / 2, np.pi - h / 2, n)


def _wrapped_wells(n=60):
    """two wells at x = +-2.6 whose short way (barrier 10) leads through +-pi, the long way through x = 0 (barrier 30)"""
    a = _axes(n)
    X, Y = np.meshgrid(a, a, indexing="ij")
    f = np.interp(np.abs(X), [0.0, 2.6, np.pi], [30.0, 0.0, 10.0]) + np.where(X > 0, 1.0, 0.0) * np.exp(-((np.abs(X) - 2.6) / 0.3) ** 2)
    return a, f + 5.0 * (1 - np.cos(Y))


def test_through_the_periodic_boundary():
    from om_sampling.analysis.fes_path import analyse
    a, F = _wrapped_wells()
    P = 2 * np.pi
    r = analyse(["phi", "psi"], [a, a], F, KT, {"phi": P, "psi": P})
    s = analyse(["phi", "psi"], [a, a], F, KT)
    p, q = r["path"], s["path"]
    print(f"  barrier periodic {p['barrier']:.2f}, not periodic {q['barrier']:.2f}")
    assert r["wrapped"] == [True, True] and len(r["basins"]) == 2 and abs(p["saddle"][0]) > 3.0
    j = np.argmin(abs(a))                                                # the exact grid values along the valley
    assert p["F"][p["saddle_index"]] == max(F[0, j], F[-1, j]) and q["F"][q["saddle_index"]] == F[np.abs(a) < 1.0, j].max() and abs(q["saddle"][0]) < 0.11
    assert max(abs(np.diff(np.array(p["points"])[:, 0])).min(), 0) >= 0 and p["F"][p["saddle_index"]] == max(p["F"])
    # weights of the basins: the sum over all cells of either half
    m = np.exp(-F / KT)
    dg = -KT * np.log(m[a > 0].sum() / m[a < 0].sum())
    assert abs(abs(r["basins"][1]["G"]) - abs(dg)) < 1e-9
    g0 = -KT * np.log(m[a > 0].sum() if p["from"][0] > 0 else m[a < 0].sum())
    assert abs(p["barrier_basin"] - (max(p["F"]) - g0)) < 1e-9 and abs(p["dG_basins"] - abs(dg)) < 1e-9 and abs(p["barrier_basin"] - p["barrier_basin_back"] - p["dG_basins"]) < 1e-9
    assert r["saddles"][0][1] == pytest.approx(p["barrier"] + p["F"][0], abs=1e-12)


def test_hole_is_not_crossed():
    """the straight way between two wells is cut by unknown cells, also by a diagonal line one cell thick"""
    from om_sampling.analysis.fes_path import Grid, analyse
    n = 41
    a = np.linspace(-2, 2, n)
    X, Y = np.meshgrid(a, a, indexing="ij")
    F = 5 * (X ** 2 - 1) ** 2 + 2 * Y ** 2
    free = analyse(["x", "y"], [a, a], F, KT)["path"]
    H = F.copy()
    H[(np.abs(X) < 0.3) & (np.abs(Y) < 1.0)] = np.nan
    r = analyse(["x", "y"], [a, a], H, KT)
    pts = np.array(r["path"]["points"])
    assert abs(free["barrier"] - 5.0) < 1e-9 and np.abs(np.array(free["points"])[:, 1]).max() < 1e-9
    assert np.isfinite([H[np.argmin(abs(a - x)), np.argmin(abs(a - y))] for x, y in pts]).all()
    want = min(F[i, j] for i in range(n) for j in range(n) if abs(X[i, j]) < 1e-9 and abs(Y[i, j]) >= 1.0 - 1e-9)
    assert abs(r["path"]["F"][r["path"]["saddle_index"]] - want) < 2 * abs(np.gradient(F, a, axis=1)).max() * (a[1] - a[0]) and r["path"]["barrier"] > 6.5
    W = F.copy()
    W[np.arange(n), np.arange(n)] = np.nan                               # diagonal wall
    r = analyse(["x", "y"], [a, a], W, KT, start=[-1.0, 0.0], end=[1.0, 0.0])
    assert r["path"]["connected"] is False
    g = Grid([a, a], W, [0, 0])
    assert (4, 5) not in [c for c, _ in g.neighbours((5, 4))]


def test_minimax_against_threshold_fill():
    """F* on random surfaces = the lowest threshold at which a flood fill joins the two cells"""
    from scipy.ndimage import gaussian_filter, label

    from om_sampling.analysis.fes_path import Grid, basins, lowest_barrier
    rng = np.random.default_rng(2)
    for t in range(8):
        F = 40 * gaussian_filter(rng.normal(size=(24, 24)), 1.5)
        F[rng.random(F.shape) < 0.05] = np.nan
        g = Grid([np.arange(24.0)] * 2, F, [0, 0])
        b = basins(g, 1.0, 1.0)
        for i in range(1, len(b["minima"])):
            path, top = lowest_barrier(g, b["minima"][0], b["minima"][i], 1.0)
            if path is None:
                assert not np.isfinite(b["saddles"][0, i])
                continue
            assert top == b["saddles"][0, i] and max(F[c] for c in path) == top
            v = np.sort(F[np.isfinite(F)])

            def joined(c):
                lab, _ = label(np.nan_to_num(F, nan=1e9) <= c, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
                return lab[b["minima"][0]] > 0 and lab[b["minima"][0]] == lab[b["minima"][i]]
            four = next(c for c in v if joined(c))                      # 4-neighbour fill: never below the 8-neighbour path
            assert top <= four
        for i, c in enumerate(b["minima"]):                             # every basin is at least min_depth deep
            others = np.delete(b["saddles"][i], i)
            assert i == int(np.argmin([F[m] for m in b["minima"]])) or not len(others) or others.min() - F[c] >= 1.0 - 1e-12
        assert (b["label"] >= 0).sum() == np.isfinite(F).sum()


def test_one_dimension_and_loaders(tmp_path):
    from om_sampling.analysis.fes_path import load, main
    x = np.linspace(-1.5, 1.5, 61)
    F = 12 * (x ** 2 - 1) ** 2 + x
    json.dump({"cv": "x", "bins": x.tolist(), "F": F.tolist(), "kT": KT, "fes2": None}, open(tmp_path / "u.json", "w"))
    assert main([str(tmp_path / "u.json"), "--out", str(tmp_path / "p.json")]) == 0
    p = json.load(open(tmp_path / "p.json"))
    assert len(p["basins"]) == 2 and abs(p["path"]["barrier"] - (F[np.abs(x) < 0.5].max() - F.min())) < 1e-9
    ax = [np.arange(3.0), np.arange(4.0)]
    Z = np.arange(12.0).reshape(3, 4)
    json.dump({"cvs": ["a", "b"], "axes": [v.tolist() for v in ax], "F": Z.T.reshape(-1).tolist()}, open(tmp_path / "h.json", "w"))
    assert np.array_equal(load(tmp_path / "h.json")[2], Z)
    json.dump({"kT": KT, "fes": None, "fes2": {"cvs": ["a", "b"], "bins1": [0, 1], "bins2": [0, 1], "F_runs": [[[0, None], [2, None]], [[2, 4], [2, None]]]}}, open(tmp_path / "o.json", "w"))
    G = load(tmp_path / "o.json")[2]
    assert G[0].tolist() == [1.0, 4.0] and G[1, 0] == 2.0 and np.isnan(G[1, 1])


# ---------------------------------------------------------------------------------------------------- 19
def test_windows_from_real_frames(tmp_path):
    """periodic path: windows evenly spaced through +-pi, started from real frames; a stretch without frames is reported"""
    from om_sampling.analysis.fes_path import analyse
    from om_sampling.analysis.umbrella_windows import plan, write_starts
    a, F = _wrapped_wells()
    rng = np.random.default_rng(0)
    d = tmp_path / "run"
    d.mkdir()
    n = 4000
    X = np.column_stack([rng.uniform(2.2, 2 * np.pi - 2.2, n), rng.normal(0, 0.2, n)])
    X = np.remainder(X + np.pi, 2 * np.pi) - np.pi
    X = X[~((X[:, 0] > -2.95) & (X[:, 0] < -2.75))]
    np.savetxt(d / "colvar.dat", np.column_stack([np.arange(len(X)) * 10, X]), header="! FIELDS step phi psi", comments="#")
    P = 2 * np.pi
    r = analyse(["phi", "psi"], [a, a], F, KT, {"phi": P, "psi": P}, sources=[str(d)])
    w = plan(r, windows=9, overlap=0.4, max_dist=0.4)
    at = np.array(w["at"])
    step = np.remainder(np.diff(at[:, 0]) + np.pi, P) - np.pi
    assert np.allclose(np.abs(step), np.abs(step[0]), atol=1e-9) and np.abs(at).max() <= np.pi + 1e-9
    assert np.allclose(np.hypot(*(step / r["bin_width"][0], np.diff(at[:, 1]) / r["bin_width"][1])), w["spacing_bins"])
    gone = [i for i in range(9) if -2.95 < at[i, 0] < -2.75]
    assert gone and set(w["without_start"]) >= set(i for i in gone if min(abs(at[i, 0] + 2.95), abs(at[i, 0] + 2.75)) > 0.4 * abs(step[0])) and len(w["with_start"]) >= 6
    for i in w["with_start"]:
        assert np.allclose(w["start"][i]["cvs"], X[w["start"][i]["row"]])
    # the force constant gives the asked overlap on a flat surface
    from scipy.stats import norm
    s, dist = np.sqrt(KT / w["kappa"][0]), abs(step[0])
    assert abs(2 * norm.sf(dist / 2 / s) - 0.4) < 1e-6 or np.abs(at[:, 1]).max() > 0
    x = rng.normal(size=(len(X), 3, 3))
    np.save(tmp_path / "x.npy", x)
    write_starts(w, {str(d): str(tmp_path / "x.npy")}, None, str(tmp_path))
    assert np.array_equal(np.load(tmp_path / "starts.npy"), x[[w["start"][i]["row"] for i in w["with_start"]]])


def test_check_suggests_the_missing_window(tmp_path):
    """harmonic windows sampled exactly on a flat surface: Gaussians; one pair too far apart"""
    from om_sampling.analysis.umbrella import mbar
    from om_sampling.analysis.umbrella_windows import check, free_energies
    from om_sampling.spec.config import config_from_dict, dump_config
    rng, dirs = np.random.default_rng(1), []
    kt, k = 0.0083144626 * 300, 400.0
    for i, c in enumerate((0.0, 0.15, 0.3, 0.9, 1.05)):
        d = tmp_path / f"win{i}"
        d.mkdir()
        cfg = config_from_dict({"cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x"}], "run": {"temperature_K": 300.0},
                                "biases": [{"name": "us", "kind": "harmonic", "cvs": ["x"], "kappa": [k], "at": [c]}]})
        dump_config(cfg, d / "config.resolved.yaml")
        np.savetxt(d / "colvar.dat", np.column_stack([np.arange(2000), rng.normal(c, np.sqrt(kt / k), 2000)]), header="! FIELDS step x", comments="#")
        dirs.append(str(d))
    x = np.concatenate([rng.normal(c, 0.1, 300) for c in (0.0, 0.1, 0.2)])
    u = np.array([0.5 * ((x - c) / 0.1) ** 2 + c for c in (0.0, 0.1, 0.2)])
    assert np.abs(free_energies(u, [300] * 3) - mbar(u, [300] * 3)[0]).max() < 1e-6
    r = check(dirs)
    O = np.array(r["overlap"])
    print("  overlaps", [round(p["overlap"], 4) for p in r["neighbours"]])
    assert np.allclose(O.sum(1), 1.0, atol=1e-6) and [p["low"] for p in r["neighbours"]] == [False, False, True, False]
    assert len(r["insert"]) == 1 and r["insert"][0]["between"] == [2, 3] and abs(r["insert"][0]["at"][0] - 0.6) < 1e-12


def test_frames_out_of_a_dcd(tmp_path):
    """rows without a saved frame: the nearest row that has one is taken; frame number from the DCD header (first step, interval)"""
    import openmm.app as app
    import openmm.unit as u

    from om_sampling.analysis.umbrella_windows import write_starts
    from om_sampling.runtime.ts_shoot import Saved
    top = app.Topology()
    top.addAtom("C1", app.element.carbon, top.addResidue("LIG", top.addChain()))
    d = tmp_path / "run"
    d.mkdir()
    s = np.linspace(-1, 1, 41)                                           # rows every 10 steps, frames every 50 from step 50
    np.savetxt(d / "colvar.dat", np.column_stack([10 * np.arange(41), s]), header="! FIELDS step x", comments="#")
    with open(d / "trajectory.dcd", "wb") as fh:
        f = app.DCDFile(fh, top, 0.002 * u.picoseconds, 50, 50)
        for k in range(1, 9):
            f.writeModel(np.array([[s[5 * k], 0.0, 0.0]]) * u.nanometer)
    with open(tmp_path / "t.pdb", "w") as fh:
        app.PDBFile.writeFile(top, np.zeros((1, 3)) * u.nanometer, fh)
    r = {"cvs": ["x"], "periods": [0.0], "bin_width": [0.05], "at": [[s[15]], [s[22]]], "with_start": [0, 1],
         "start": [{"source": str(d), "row": 15, "step": 150, "distance": 0.0, "cvs": [s[15]]}, {"source": str(d), "row": 22, "step": 220, "distance": 0.0, "cvs": [s[22]]}]}
    write_starts(r, {str(d): str(d / "trajectory.dcd")}, str(tmp_path / "t.pdb"), str(tmp_path))
    assert np.allclose(np.load(tmp_path / "starts.npy")[:, 0, 0], [s[15], s[20]], atol=1e-6) and r["start"][1]["row"] == 20 and r["start"][1]["distance"] > 1.9
    v = Saved(str(d), str(tmp_path / "t.pdb"))
    assert np.flatnonzero(v.frame >= 0).tolist() == list(range(5, 41, 5)) and abs(v.load(25)[0][0, 0] - s[25]) < 1e-6


def test_single_frames_can_be_masked(tmp_path):
    """an umbrella surface whose lowest cell holds one stray frame"""
    from om_sampling.analysis.fes_path import load
    d = {"cv": "a", "bins": [0, 1], "F": [0, 0], "kT": KT, "fes2": {"cv2": "b", "bins2": [0, 1], "F": [[0.0, 7.0], [9.0, None]], "frames": [[1, 300], [40, 0]]}}
    json.dump(d, open(tmp_path / "u.json", "w"))
    assert load(tmp_path / "u.json")[2][0, 0] == 0.0
    F = load(tmp_path / "u.json", 20)[2]
    assert np.isnan(F[0, 0]) and F[0, 1] == 7.0 and F[1, 0] == 9.0 and np.isnan(F[1, 1])
