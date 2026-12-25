"""The PLUMED conversion table docs/PLUMED_TABLE.md, made by running one or more samples per CV kind and bias kind (2026-12-22,
plan 12-16 ticket T149).

    cd tests && PYTHONPATH=.:../src:/path/to/molink python plumed_driver/plumed_table.py     # rewrites docs/PLUMED_TABLE.md

Columns, each from actually doing it on protein_case (110 atoms, 6 nm box, 2 frames):
  write   plumed_input / to_plumed's writer produces lines for it
  read    parse_plumed reads those lines back: "same" = the identical spec, "other form" = it parses, but to another kind or
          other parameters (shown), "no" = refused
  value   `plumed driver` on the written input against om_sampling.cv.reference, largest |difference| over the frames divided
          by max(1, |value|)
  resume  adaptive biases: can our run continue PLUMED's state files (HILLS / KERNELS / STATE)? None can; a run started from a
          parsed input resumes from our own checkpoints like any other.
test_plumed_table.py fails when a status changes and the document was not regenerated.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DOC = os.path.join(HERE, "..", "..", "docs", "PLUMED_TABLE.md")
sys.path[:0] = [p for p in (HERE, os.path.join(HERE, "..")) if p not in sys.path]          # also in the pool's processes


def _g(a, b):
    return list(range(a, b))


D1, D2 = {"name": "d1", "kind": "distance", "atoms": [1, 12]}, {"name": "d2", "kind": "distance", "atoms": [3, 40]}
T1 = {"name": "t1", "kind": "torsion", "atoms": [1, 6, 11, 16]}
R3 = [[0.0, 0.0, 0.0], [0.4, 0.1, 0.0], [0.1, 0.5, 0.2], [0.3, 0.3, 0.6]]
# (label, the CV, CVs it needs)
CVS = [
    ("atoms", D1, []), ("groups", dict(D1, atoms=[[1, 2, 3], 12]), []), ("", dict(D1, kind="angle", atoms=[1, 6, 11]), []), ("", T1, []),
    ("one group", {"kind": "coordination", "atoms": [_g(0, 5), _g(30, 36)], "r0": 0.5}, []),
    ("cutoff", {"kind": "coordination", "atoms": [_g(0, 5), _g(30, 36)], "r0": 0.5, "cutoff": 1.2, "cutoff_start": 1.0}, []),
    ("weights 1", {"kind": "contacts", "atoms": [[1, 20], [6, 30]], "r0": 0.6}, []),
    ("weights", {"kind": "contacts", "atoms": [[1, 20], [6, 30]], "r0": 0.6, "weights": [1.0, 2.5]}, []),
    ("", {"kind": "drmsd", "atoms": [[1, 20], [6, 30]], "reference": [0.5, 0.7]}, []),
    ("optimal", {"kind": "rmsd", "atoms": [1, 6, 11, 16], "reference": R3, "type": "optimal"}, []),
    ("simple", {"kind": "rmsd", "atoms": [1, 6, 11, 16], "reference": R3, "type": "simple"}, []),
    ("", {"kind": "pathmsd", "atoms": [1, 6, 11, 16], "frames": [R3, (np.array(R3) * 1.2).tolist()], "lambda": 20.0, "component": "s"}, []),
    ("", {"kind": "alpharmsd", "atoms": [], "type": "drmsd", "residues": _g(0, 9)}, []), ("", {"kind": "antibetarmsd", "atoms": [], "type": "drmsd", "residues": _g(0, 14)}, []),
    ("", {"kind": "parabetarmsd", "atoms": [], "type": "drmsd", "residues": _g(0, 14)}, []),
    ("", {"kind": "gyrate", "atoms": _g(0, 12)}, []), ("", {"kind": "position", "atoms": [5], "component": "y"}, []),
    ("", {"kind": "hydration", "atoms": [_g(60, 90), _g(0, 5)], "r_on": 0.3, "r_off": 0.6}, []),
    ("", {"kind": "combine", "args": ["d1", "d2"], "coefficients": [1.0, -2.0]}, [D1, D2]),
    ("powers", {"kind": "combine", "args": ["d1", "d2"], "coefficients": [1.0, -2.0], "offsets": [0.1, 0.2], "powers": [2, 1]}, [D1, D2]),
    ("", {"kind": "trig", "args": ["t1"], "function": "cos", "offset": 0.3}, [T1]),
    ("", {"kind": "cvpath", "args": ["d1", "d2"], "frames": [[0.3, 0.5], [0.6, 0.6], [0.9, 0.8]], "coefficients": [1.0, 1.0], "lambda": 20.0, "component": "s"}, [D1, D2]),
    ("", {"kind": "q6", "atoms": [_g(0, 20), _g(0, 20)], "r0": 0.4, "cutoff_start": 0.7, "cutoff": 0.9}, []), ("", {"kind": "local_q6", "atoms": [_g(0, 20), _g(0, 20)], "local_r0": 0.4, "local_cutoff_start": 0.7, "local_cutoff": 0.9, "r0": 0.4, "cutoff_start": 0.7, "cutoff": 0.9}, []),
    ("", {"kind": "custom", "args": ["d1", "d2"], "func": "exp(-x^2)*y + max(x,y)"}, [D1, D2]),
    ("", {"kind": "displacement", "atoms": [1, 12], "component": "z"}, []), ("", {"kind": "axis_projection", "atoms": [1, 12, 30], "component": "ext"}, []),
    ("", {"kind": "vector_angle", "atoms": [1, 6, 20, 30]}, []), ("", {"kind": "plane_distance", "atoms": [1, 6, 12, 30]}, []),
    ("", {"kind": "plane_angle", "atoms": [1, 6, 12, 30, 36, 44]}, []),
    ("norm", {"kind": "dipole", "atoms": _g(0, 5)}, []), ("component", {"kind": "dipole", "atoms": _g(0, 5), "component": "x"}, []),
    ("", {"kind": "dihcor", "atoms": [[1, 6, 11, 16, 6, 11, 16, 21]]}, []),
    ("5 atoms", {"kind": "puckering", "atoms": _g(0, 5), "component": "phs"}, []), ("6 atoms", {"kind": "puckering", "atoms": _g(0, 6), "component": "theta"}, []),
    ("", {"kind": "gyration_shape", "atoms": _g(0, 12), "type": "asphericity"}, []), ("", {"kind": "dhenergy", "atoms": [_g(0, 5), _g(30, 36)]}, []),
    ("volume", {"kind": "cell", "atoms": []}, []), ("ax", {"kind": "cell", "atoms": [], "component": "ax"}, []),
    ("", {"kind": "native_q", "atoms": [[1, 20], [6, 30]], "reference": [0.5, 0.7]}, []),
    ("", {"kind": "cylinder_count", "atoms": [1, 12, _g(30, 40)], "radius": 0.5}, []), ("", {"kind": "bridge", "atoms": [[1], [12], _g(30, 40)], "r0": 0.5}, []),
    ("", {"kind": "bridge2", "atoms": [[1], [12], _g(30, 40)], "r_on": 0.3, "r_off": 0.6, "rw_on": 0.3, "rw_off": 0.6}, []),
    ("", {"kind": "cavity_volume", "atoms": [1, 12, 30, _g(40, 50)], "box_min": [-.2] * 3, "box_max": [.2] * 3, "spacing": 0.2, "radius": 0.17}, []),
    ("", {"kind": "pocket_water", "atoms": [1, 12, 30, _g(40, 50), _g(60, 70)], "box_min": [-.2] * 3, "box_max": [.2] * 3, "spacing": 0.2, "radius": 0.17}, []),
    ("", {"kind": "graph_heat_trace", "atoms": [1, 6, 11, 16], "r_on": 0.3, "r_off": 0.8, "t": 2.0}, []), ("", {"kind": "graph_fiedler", "atoms": [1, 6, 11, 16], "r_on": 0.3, "r_off": 0.8}, []),
    ("", {"kind": "piv", "atoms": [[1, 6], [11, 16]], "r_on": 0.3, "r_off": 0.8, "power": 2}, []),
    ("norm", {"kind": "point_distance", "atoms": [5], "point": [1.0, 1.2, 0.4]}, []),
    ("", {"kind": "contactmap_dist", "atoms": [[1, 20], [6, 30]], "r0": 0.5, "reference": [0.6, 0.3], "weights": [2.0, 0.5]}, []),
    ("", {"kind": "hbond_count", "atoms": [[[0, 1], [5, 6]], [20, 30]]}, []),
    ("", {"kind": "pca_projection", "atoms": [1, 6, 11, 16], "reference": R3, "vector": [[0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5], [0.5, 0, 0]]}, []),
    ("min", {"kind": "min_distance", "atoms": [_g(0, 5), _g(30, 36)], "beta": 50.0}, []), ("alt_min", {"kind": "min_distance", "atoms": [_g(0, 5), _g(30, 36)], "beta": 50.0, "type": "alt_min"}, []),
    ("", {"kind": "alphabeta", "atoms": [[1, 6, 11, 16]], "reference": 0.5}, []),
]
G1 = {"grid_min": [0.0], "grid_max": [6.0], "grid_bin": [100]}
BIASES = [
    ("harmonic", {"kappa": 50.0, "at": 0.6}), ("upper_wall", {"kappa": 50.0, "at": 0.6}), ("lower_wall", {"kappa": 50.0, "at": 0.9}), ("linear", {"kappa": 3.0, "at": 0.0}),
    ("abmd", {"kappa": 50.0, "at": 0.6}), ("flat_bottom", {"kappa": 50.0, "at": 0.6, "width": 0.1}), ("funnel", None), ("external", dict(values=[0.0, 1.0, 4.0], grid_min=0.0, grid_max=6.0)),
    ("metad", dict(G1, sigma=[0.05], height=1.0, pace=500, biasfactor=6.0, temperature=300.0)), ("opes_metad", dict(G1, sigma=[0.05], barrier=20.0, pace=500, temperature=300.0)),
    ("opes_explore", dict(G1, sigma=[0.05], barrier=20.0, pace=500, temperature=300.0)), ("pbmetad", dict(G1, sigma=[0.05], height=1.0, pace=500, temperature=300.0, biasfactor=6.0)),
    ("ves", {"basis": ["legendre"], "order": [4], "basis_min": [0.2], "basis_max": [2.0], "grid_bin": [80], "pace": 500, "temperature": 300.0, "stepsize": 0.5, "target": "uniform"}),
    ("opes_expanded", {"sigma": 0.05, "cv_min": 0.3, "cv_max": 0.8, "spacing": 1.0, "barrier": 30.0, "pace": 500, "temperature": 300.0, "observation_steps": 50, **{k: v[0] for k, v in G1.items()}}),
    ("eabf", None), ("lowrank_opes", None), ("opes_kernels", {"sigma": 0.05, "barrier": 20.0, "pace": 500, "temperature": 300.0, "capacity": 64}), ("kernel_table", {"file": "t.npz"}),
]
ADAPTIVE = ("metad", "opes_metad", "opes_explore", "pbmetad", "ves", "opes_expanded", "eabf", "lowrank_opes", "opes_kernels")


def _short(e) -> str:
    return " ".join(str(e).split())[:110].replace("|", "/")


def _read(text, want, name, extra=""):
    """status of parse_plumed on the written lines for the CV or bias `name`"""
    from om_sampling.spec import parse_plumed
    try:
        back = parse_plumed("\n".join(ln for ln in text.splitlines() if not ln.startswith("PRINT")).replace("@@", extra))
    except Exception as e:                                             # noqa: BLE001 (the refusal is the result)
        return "no", _short(e)
    got = [x for x in list(back.cvs) + list(back.biases) if x.name == name]
    if got and got[0].to_dict() == want.to_dict():
        return "same", ""
    return "other form", (f"read as {got[0].kind}" if got else "read under another name")


def cv_row(job) -> dict:
    """one sample of CVS (run in its own process: parse_plumed reads reference files relative to the working directory)"""
    i, workdir = job
    import protein_case
    from om_sampling.cv import resolve
    from om_sampling.cv.reference import evaluate
    from om_sampling.diagnostics.plumed_driver import plumed_input, run_driver
    from om_sampling.spec import config_from_dict
    case = protein_case.load()
    top, m = protein_case.topology(), case.masses
    q = np.random.default_rng(1).normal(0, 0.3, len(m))
    label, cv, need = CVS[i]
    cv = dict({"name": "cv"}, **cv)
    row = {"kind": cv["kind"], "sample": label, "write": "yes", "read": "-", "value": "-", "note": ""}
    if cv["kind"] in ("dipole", "dhenergy"):
        cv["charges"] = [float(q[a]) for g in ([cv["atoms"]] if cv["kind"] == "dipole" else cv["atoms"]) for a in g]
    cvs = resolve(config_from_dict({"cvs": need + [cv], "biases": []}).cvs, top, len(m))
    files, wd = {}, os.path.join(workdir, f"{i}_{cv['kind']}")
    os.makedirs(wd, exist_ok=True)
    try:
        text = plumed_input(cvs, [], files=files, topology=top)
    except Exception as e:                                             # noqa: BLE001
        return dict(row, write="no", note=_short(e))
    for n, body in files.items():
        with open(os.path.join(wd, n), "w") as fh:
            fh.write(body)
    os.chdir(wd)
    row["read"], row["note"] = _read(text, cvs[-1], cv["name"])
    try:
        r = run_driver(wd, case.frames[:2], protein_case.BOX, m, cvs, [], topology=top, charges=q)
        ref = np.array([evaluate(cvs, f, protein_case.BOX, m)[cv["name"]] for f in r["frames"]])
        row["value"] = float(np.abs((r["cv"][:, -1] - ref) / np.maximum(1.0, np.abs(ref))).max())
    except Exception as e:                                             # noqa: BLE001
        row["value"], row["note"] = "not run", _short(e)
    return row


def cv_rows(workdir: str) -> list:
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    with ProcessPoolExecutor(16, mp_context=get_context("spawn")) as pool:
        return list(pool.map(cv_row, [(i, os.path.abspath(workdir)) for i in range(len(CVS))]))


def bias_rows(workdir: str) -> list:
    import yaml
    from om_sampling.diagnostics.to_plumed import export
    from om_sampling.spec import config_from_dict
    rows = []
    for kind, p in BIASES:
        row = {"kind": kind, "write": "yes", "read": "-", "resume": "PLUMED state files: no" if kind in ADAPTIVE else "no state", "note": ""}
        rows.append(row)
        if p is None:
            row.update(write="no", note="no PLUMED action of this form is written")
            continue
        d = dict(name="d", kind="distance", atoms=[1, 18])
        raw = {"system": {"loader": "ala2"}, "cvs": [d], "biases": [dict(p, name="b", kind=kind, cvs=["d"])]}
        if kind in ADAPTIVE or kind == "abmd":
            raw["sidecar"] = {"method": {"opes_metad": "opes"}.get(kind, kind)}
        cp = os.path.join(workdir, f"{kind}.yaml")
        with open(cp, "w") as fh:
            yaml.safe_dump(raw, fh)
        try:
            text = export(cp, os.path.join(workdir, kind, "plumed.dat"))
        except Exception as e:                                         # noqa: BLE001
            row.update(write="no", note=_short(e))
            continue
        if kind in ("opes_metad", "opes_explore", "opes_expanded"):    # our table's grid has no PLUMED keyword
            act = {"opes_metad": "OPES_METAD", "opes_explore": "OPES_METAD_EXPLORE", "opes_expanded": "OPES_EXPANDED"}[kind]
            text = text.replace(f"b: {act} ", f"b: {act} GRID_MIN=0.0 GRID_MAX=6.0 GRID_BIN=100 ")
            row["note"] = "GRID_* must be added to the line for reading (our table; not a PLUMED keyword)"
        s, n = _read(text, config_from_dict(raw).biases[0], "b")
        row["read"], row["note"] = s, "; ".join(x for x in (n, row["note"]) if x)
    return rows


def coverage() -> tuple:
    """kinds without a sample, with the reason"""
    from om_sampling.spec.bias import BIAS_KINDS
    from om_sampling.spec.cv import KINDS
    return sorted(set(KINDS) - {c["kind"] for _, c, _ in CVS}), sorted(set(BIAS_KINDS) - {k for k, _ in BIASES})


STATIC_REASON = {"model": "a TorchScript file; PLUMED has no counterpart", "q4": "as q6", "local_q4": "as local_q6"}


def render(cvr, br) -> str:
    v = lambda x: x if isinstance(x, str) else f"{x:.1e}"                                    # noqa: E731
    out = ["# PLUMED conversion table", "",
           "Generated by `tests/plumed_driver/plumed_table.py` (what the columns mean: its docstring); do not edit by hand. PLUMED 2.10, "
           "`plumed driver` on two frames of the synthetic protein of `tests/protein_case.py`. Conventions that differ from PLUMED "
           "(vector_angle, contactmap_dist): `spec/cv.py`.", "", "## CVs", "", "| kind | sample | write | read back | value vs PLUMED | note |", "|---|---|---|---|---|---|"]
    out += [f"| {r['kind']} | {r['sample']} | {r['write']} | {r['read']} | {v(r['value'])} | {r['note']} |" for r in cvr]
    out += [f"| {k} | not sampled | - | - | - | {why} |" for k, why in STATIC_REASON.items()]
    out += ["", "## Biases", "", "Values of the adaptive biases are compared step by step in `tests/metad`, `tests/opes`, `tests/opes_explore`, `tests/pbmetad`, `tests/ves`, "
            "`tests/opes_expanded`.", "", "| kind | write | read back | continue from PLUMED files | note |", "|---|---|---|---|---|"]
    out += [f"| {r['kind']} | {r['write']} | {r['read']} | {r['resume']} | {r['note']} |" for r in br]
    return "\n".join(out) + "\n"


def statuses(text: str) -> list:
    """the table without the measured numbers"""
    out = []
    for ln in text.splitlines():
        c = [x.strip() for x in ln.split("|")[1:-1]]
        if len(c) in (5, 6) and c[0] not in ("kind", "---"):
            out.append(c[:4] + ([("number" if "e" in c[4] and c[4][0].isdigit() else c[4])] if len(c) == 6 else []))
    return out


def main() -> int:
    from conftest import OUT
    wd = os.path.join(OUT, "plumed_table")
    os.makedirs(wd, exist_ok=True)
    cvr, br = cv_rows(wd), bias_rows(wd)
    with open(DOC, "w", encoding="utf-8") as fh:
        fh.write(render(cvr, br))
    bad = [r for r in cvr if isinstance(r["value"], float) and r["value"] > 1e-8]
    print(json.dumps({"cv samples": len(cvr), "written": sum(r["write"] == "yes" for r in cvr), "read same": sum(r["read"] == "same" for r in cvr),
                      "values > 1e-8": [(r["kind"], r["sample"], r["value"]) for r in bad], "not run": [(r["kind"], r["note"]) for r in cvr if r["value"] == "not run"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
