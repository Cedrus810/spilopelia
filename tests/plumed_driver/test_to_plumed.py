"""diagnostics.to_plumed (2026-12-16, TODOLIST 1215 H122): an ala2 config (torsions, a distance, a harmonic and an
upper wall, and a metad or an opes_metad bias) exported as PLUMED input; parse_plumed reads the export back to the
same CVs and biases (the OPES grid, which PLUMED does not have, is supplied again on the line for the parser); PLUMED
itself (`plumed driver` on one frame) accepts the file and prints the bias."""
import os
import subprocess

import numpy as np
import pytest
import yaml

from conftest import OUT

pytestmark = [pytest.mark.plumed]

CVS = [{"name": "phi", "kind": "torsion", "atoms": [4, 6, 8, 14]},
       {"name": "psi", "kind": "torsion", "atoms": [6, 8, 14, 16]},
       {"name": "d", "kind": "distance", "atoms": [1, 18]}]
STATIC = [{"name": "r", "kind": "harmonic", "cvs": ["d"], "kappa": 50.0, "at": 0.6},
          {"name": "w", "kind": "upper_wall", "cvs": ["d"], "kappa": 100.0, "at": 0.9}]
TABLE = {"metad": {"name": "m", "kind": "metad", "cvs": ["phi", "psi"], "sigma": [0.35, 0.35], "height": 1.2,
                   "pace": 500, "grid_min": ["-pi", "-pi"], "grid_max": ["pi", "pi"], "grid_bin": [100, 100],
                   "biasfactor": 8.0, "temperature": 300.0, "calc_rct": True, "acceleration": True},
         "opes_metad": {"name": "o", "kind": "opes_metad", "cvs": ["phi"], "sigma": [0.3], "barrier": 20.0,
                        "pace": 500, "temperature": 300.0, "grid_min": ["-pi"], "grid_max": ["pi"], "grid_bin": [100],
                        "calc_work": True, "extra_bias": ["r"]},
         "opes_explore": {"name": "e", "kind": "opes_explore", "cvs": ["phi"], "sigma": [0.3], "barrier": 20.0,  # H129
                          "pace": 500, "temperature": 300.0, "grid_min": ["-pi"], "grid_max": ["pi"],
                          "grid_bin": [100]},
         "pbmetad": {"name": "pb", "kind": "pbmetad", "cvs": ["phi", "psi"], "sigma": [0.35, 0.35], "height": 1.2,
                     "pace": 500, "temperature": 300.0, "biasfactor": 8.0, "grid_min": ["-pi", "-pi"],
                     "grid_max": ["pi", "pi"], "grid_bin": [100, 100]},
         "ves": {"name": "v", "kind": "ves", "cvs": ["phi", "d"], "basis": ["fourier", "legendre"],    # H130
                 "order": [6, 4], "basis_min": ["-pi", 0.2], "basis_max": ["pi", 1.0], "grid_bin": [100, 80],
                 "pace": 500, "temperature": 300.0, "stepsize": 0.5, "target": "welltempered", "biasfactor": 8.0,
                 "targetdist_stride": 10},
         "opes_expanded": {"name": "x", "kind": "opes_expanded", "cvs": ["d"], "sigma": 0.05, "cv_min": 0.3,  # H130
                           "cv_max": 0.8, "spacing": 1.0, "barrier": 30.0, "pace": 500, "temperature": 300.0,
                           "observation_steps": 50, "grid_min": 0.2, "grid_max": 1.0, "grid_bin": 100}}


@pytest.mark.parametrize("kind", ["metad", "opes_metad", "opes_explore", "pbmetad"])
def test_export_round_trip_and_plumed_accepts(kind):
    from om_sampling.diagnostics.plumed_driver import PLUMED_ROOT, write_xyz
    from om_sampling.diagnostics.to_plumed import export
    from om_sampling.spec import config_from_dict, parse_plumed
    raw = {"system": {"loader": "ala2"}, "cvs": CVS, "biases": STATIC + [TABLE[kind]],
           "sidecar": {"method": {"metad": "metad", "opes_metad": "opes"}.get(kind, kind)}}
    wd = os.path.join(OUT, "to_plumed", kind)
    os.makedirs(wd, exist_ok=True)
    cp = os.path.join(wd, "config.yaml")
    yaml.safe_dump(raw, open(cp, "w"))
    text = export(cp, os.path.join(wd, "plumed.dat"))
    print("\n" + text)
    back_text = text
    if kind in ("opes_metad", "opes_explore"):                    # our table geometry, not a PLUMED keyword
        lab = TABLE[kind]["name"]
        act = "OPES_METAD_EXPLORE" if kind == "opes_explore" else "OPES_METAD"
        back_text = text.replace(f"{lab}: {act} ", f"{lab}: {act} GRID_MIN=-pi GRID_MAX=pi GRID_BIN=100 ")
    back = parse_plumed("\n".join(l for l in back_text.splitlines() if not l.startswith("PRINT")))
    orig = config_from_dict(raw)
    assert back.cvs == orig.cvs and back.biases == orig.biases
    from om_sampling.runtime.api import _load_system
    import openmm.unit as u
    sb = _load_system(config_from_dict({"system": {"loader": "ala2"}, "cvs": CVS}), None)
    pos = np.asarray(u.Quantity(sb["positions"]).value_in_unit(u.nanometer), dtype=float)[None]
    box = np.array([list(v.value_in_unit(u.nanometer)) for v in sb["system"].getDefaultPeriodicBoxVectors()])
    write_xyz(os.path.join(wd, "frame.xyz"), pos, box)
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(PLUMED_ROOT, "lib"))
    r = subprocess.run([os.path.join(PLUMED_ROOT, "bin", "plumed"), "driver", "--ixyz", "frame.xyz", "--plumed",
                        "plumed.dat", "--length-units", "nm"], cwd=wd, env=env, capture_output=True, text=True)
    open(os.path.join(wd, "driver.log"), "w").write(r.stdout + r.stderr)
    assert r.returncode == 0, f"see {wd}/driver.log"
    col = np.atleast_2d(np.loadtxt(os.path.join(wd, "COLVAR"), comments="#"))
    print(f"  PLUMED COLVAR row: {col[0]}")
    assert col.shape[1] == 1 + 3 + 2 + 1 and np.all(np.isfinite(col))


@pytest.mark.parametrize("kind", ["ves", "opes_expanded"])
def test_export_ves_opes_expanded_plumed_accepts(kind):
    """H130: ves / opes_expanded are exported with the line builders of ves_replay / opes_expanded_replay (their
    numbers are checked against PLUMED in tests/ves, tests/opes_expanded); here PLUMED reads the exported file with
    its helper actions on one ala2 frame and prints a finite bias; parse_plumed reads it back to the same biases (H131)."""
    from om_sampling.diagnostics.plumed_driver import PLUMED_ROOT, write_xyz
    from om_sampling.diagnostics.to_plumed import export
    from om_sampling.spec import config_from_dict, parse_plumed
    raw = {"system": {"loader": "ala2"}, "cvs": CVS, "biases": STATIC + [TABLE[kind]],
           "sidecar": {"method": kind}}
    config_from_dict(raw)
    wd = os.path.join(OUT, "to_plumed", kind)
    os.makedirs(wd, exist_ok=True)
    cp = os.path.join(wd, "config.yaml")
    yaml.safe_dump(raw, open(cp, "w"))
    text = export(cp, os.path.join(wd, "plumed.dat"))
    print("\n" + text)
    lab = TABLE[kind]["name"]
    want = ([f"{lab}_bf0: BF_FOURIER", f"{lab}_bf1: BF_LEGENDRE", f"{lab}_td: TD_WELLTEMPERED BIASFACTOR=8.0",
             f"{lab}: VES_LINEAR_EXPANSION ARG=phi,d BASIS_FUNCTIONS={lab}_bf0,{lab}_bf1",
             f"{lab}_opt: OPT_AVERAGED_SGD BIAS={lab} STRIDE=500 STEPSIZE=0.5", "TARGETDIST_STRIDE=10"]
            if kind == "ves" else
            [f"{lab}_ecv: ECV_UMBRELLAS_LINE ARG=d", "CV_MIN=0.3 CV_MAX=0.8 SIGMA=0.05", "BARRIER=30.0",
             f"{lab}: OPES_EXPANDED ARG={lab}_ecv.* PACE=500 OBSERVATION_STEPS=50 FILE=DELTAFS"])
    for w in want:
        assert w in text, w
    back_text = text if kind == "ves" else text.replace(       # H131: parse_plumed reads the export back
        f"{lab}: OPES_EXPANDED ", f"{lab}: OPES_EXPANDED GRID_MIN=0.2 GRID_MAX=1.0 GRID_BIN=100 ")
    back = parse_plumed("\n".join(l for l in back_text.splitlines() if not l.startswith("PRINT")))
    orig = config_from_dict(raw)
    assert back.cvs == orig.cvs and back.biases == orig.biases and back.extra.get("sidecar") == {"method": kind}
    from om_sampling.runtime.api import _load_system
    import openmm.unit as u
    sb = _load_system(config_from_dict({"system": {"loader": "ala2"}, "cvs": CVS}), None)
    pos = np.asarray(u.Quantity(sb["positions"]).value_in_unit(u.nanometer), dtype=float)[None]
    box = np.array([list(v.value_in_unit(u.nanometer)) for v in sb["system"].getDefaultPeriodicBoxVectors()])
    write_xyz(os.path.join(wd, "frame.xyz"), pos, box)
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(PLUMED_ROOT, "lib"))
    r = subprocess.run([os.path.join(PLUMED_ROOT, "bin", "plumed"), "driver", "--ixyz", "frame.xyz", "--plumed",
                        "plumed.dat", "--length-units", "nm"], cwd=wd, env=env, capture_output=True, text=True)
    open(os.path.join(wd, "driver.log"), "w").write(r.stdout + r.stderr)
    assert r.returncode == 0, f"see {wd}/driver.log"
    col = np.atleast_2d(np.loadtxt(os.path.join(wd, "COLVAR"), comments="#"))
    print(f"  PLUMED COLVAR row: {col[0]}")
    assert col.shape[1] == 1 + 3 + 2 + 1 and np.all(np.isfinite(col))


def test_round_trip_scalar_kinds():
    """H126: the scalar kinds with a PLUMED form (dhenergy one / two groups, bridge, contactmap_dist with non-unit
    weights, contacts, native_q, alphabeta, min_distance, dihcor, vector_angle, gyration_shape incl. gyration_k, dipole,
    cell volume, custom (H133 / H134)) on ala2 atoms, with a harmonic on min_distance and a metad on alphabeta: export, read back with
    parse_plumed, identical CVs and biases; PLUMED accepts the export."""
    from om_sampling.diagnostics.plumed_driver import PLUMED_ROOT, write_xyz
    from om_sampling.diagnostics.to_plumed import export
    from om_sampling.runtime.api import _load_system
    from om_sampling.spec import config_from_dict, parse_plumed
    import openmm.unit as u
    cvs = [{"name": "dha", "kind": "dhenergy", "atoms": [[0, 1, 4]], "ionic_strength": 0.15},
           {"name": "dhb", "kind": "dhenergy", "atoms": [[0, 1], [14, 16]], "temperature": 310.0, "epsilon": 70.0},
           {"name": "br", "kind": "bridge", "atoms": [[4], [14], [22, 25, 28]], "r0_a": 0.45, "r0_b": 0.5},
           {"name": "cm", "kind": "contactmap_dist", "atoms": [[4, 14], [6, 16]], "r0": 0.4,
            "reference": [0.8, 0.3], "weights": [2.0, 0.5]},
           {"name": "ct", "kind": "contacts", "atoms": [[4, 14], [6, 16]], "r0": 0.4, "weights": [1.0, 3.0]},
           {"name": "nq", "kind": "native_q", "atoms": [[4, 14], [6, 16], [1, 18]], "reference": [0.5, 0.6, 0.7],
            "beta": 40.0, "lambda": 1.5},
           {"name": "ab", "kind": "alphabeta", "atoms": [[4, 6, 8, 14], [6, 8, 14, 16]], "reference": [-1.4, 1.2],
            "coefficient": [1.0, 0.5]},
           {"name": "mn", "kind": "min_distance", "atoms": [[4, 6], [14, 16, 18]], "beta": 50.0},
           {"name": "dc", "kind": "dihcor", "atoms": [[4, 6, 8, 14, 6, 8, 14, 16]]},
           {"name": "va", "kind": "vector_angle", "atoms": [4, 6, 14, 16]},
           {"name": "gs", "kind": "gyration_shape", "atoms": [4, 6, 8, 14, 16, 18], "type": "gyration_2",
            "center": "mass"},
           {"name": "mu", "kind": "dipole", "atoms": [4, 5, 6, 7, 8]},
           {"name": "vol", "kind": "cell", "atoms": []},
           {"name": "cu", "kind": "custom", "args": ["mn", "dc"], "var": ["m", "d"],               # H133 / H134
            "func": "exp(-m^2)*cos(d) + max(m, d) - 2**-d + select(step(m-0.3), pi, e)"}]
    biases = [{"name": "r", "kind": "harmonic", "cvs": ["mn"], "kappa": 30.0, "at": 0.3},
              {"name": "rc", "kind": "harmonic", "cvs": ["cu"], "kappa": 5.0, "at": 1.0},
              {"name": "m", "kind": "metad", "cvs": ["ab"], "sigma": [0.05], "height": 1.0, "pace": 500,
               "grid_min": [-0.5], "grid_max": [2.0], "grid_bin": [100], "biasfactor": 6.0, "temperature": 300.0}]
    raw = {"system": {"loader": "ala2"}, "cvs": cvs, "biases": biases, "sidecar": {"method": "metad"}}
    wd = os.path.join(OUT, "to_plumed", "scalar_kinds")
    os.makedirs(wd, exist_ok=True)
    cp = os.path.join(wd, "config.yaml")
    yaml.safe_dump(raw, open(cp, "w"))
    text = export(cp, os.path.join(wd, "plumed.dat"))
    back = parse_plumed("\n".join(l for l in text.splitlines() if not l.startswith("PRINT")))
    orig = config_from_dict(raw)
    import dataclasses
    assert len(back.cvs) == len(orig.cvs)
    for a, b in zip(back.cvs, orig.cvs):
        if a.kind == "contactmap_dist":     # exported as WEIGHT = sqrt(w), read back as WEIGHT^2: two roundings
            assert np.allclose(a.parameters["weights"], b.parameters["weights"], rtol=4 * np.finfo(float).eps, atol=0)
            a = dataclasses.replace(a, parameters={**a.parameters, "weights": b.parameters["weights"]})
        if a.kind == "custom":              # H134: FUNC is written fully parenthesised in Lepton syntax (same tree)
            from om_sampling.spec.expression import to_lepton
            assert to_lepton(a.parameters["func"], a.parameters["var"]) == to_lepton(b.parameters["func"],
                                                                                     b.parameters["var"])
            a = dataclasses.replace(a, parameters={**a.parameters, "func": b.parameters["func"]})
        assert a == b, (a, b)
    assert back.biases == orig.biases
    sb = _load_system(config_from_dict({"system": {"loader": "ala2"}}), None)
    pos = np.asarray(u.Quantity(sb["positions"]).value_in_unit(u.nanometer), dtype=float)[None]
    box = np.array([list(v.value_in_unit(u.nanometer)) for v in sb["system"].getDefaultPeriodicBoxVectors()])
    write_xyz(os.path.join(wd, "frame.xyz"), pos, box)
    with open(os.path.join(wd, "masses.mc"), "w") as fh:        # MASS_WEIGHTED / charges need the System's values
        fh.write("#! FIELDS index mass charge\n")
        for i in range(sb["system"].getNumParticles()):
            fh.write(f"{i} {sb['system'].getParticleMass(i).value_in_unit(u.dalton)!r} 0.1\n")
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(PLUMED_ROOT, "lib"))
    r = subprocess.run([os.path.join(PLUMED_ROOT, "bin", "plumed"), "driver", "--ixyz", "frame.xyz", "--plumed",
                        "plumed.dat", "--length-units", "nm", "--mc", "masses.mc"], cwd=wd, env=env,
                       capture_output=True, text=True)
    open(os.path.join(wd, "driver.log"), "w").write(r.stdout + r.stderr)
    assert r.returncode == 0, f"see {wd}/driver.log"
