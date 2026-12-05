"""Offline numerical oracle: run `plumed driver` on frames for the same CV/bias specs (v0.3 §8; no openmm-plumed).

Translation: groups -> COM (mass) / CENTER (geometric) virtual atoms; distance/angle/torsion -> DISTANCE/ANGLE/TORSION;
combine -> COMBINE ... PERIODIC=NO; rmsd -> RMSD REFERENCE=<pdb> TYPE=...; pathmsd -> PATHMSD (components via an
identity COMBINE); gyrate -> GYRATION_FAST (MASS_WEIGHTED for center=mass); position -> POSITION ATOM=... and the
component label.<x|y|z>; alpharmsd / antibetarmsd -> MOLINFO STRUCTURE=struct.pdb + ALPHARMSD / ANTIBETARMSD (the
pdb is generated from the OpenMM Topology with sequential residue numbers = index + 1, so RESIDUES map directly;
run_driver needs topology= for these CVs); reference PDBs are written by run_driver (Angstrom %8.3f, weights
%6.2f: give pre-rounded references to compare like with like); harmonic -> RESTRAINT; walls -> UPPER_WALLS /
LOWER_WALLS; pbc=False -> NOPBC.
metad -> METAD with GRID_*, replayed on a CV time series with READ (`metad_replay`, v0.3 §8 hill-history replay).
opes_metad -> OPES_METAD (fixed SIGMA, no grid), replayed the same way (`opes_replay`, docs/design_opes.md O-V1).
Atom indices are 0-based in specs and 1-based in PLUMED. Units: nm, kJ/mol (PLUMED defaults).
Frames are written to xyz with 12 decimals and read back, so callers can feed both programs identical coordinates.
"""
from __future__ import annotations

import os
import subprocess

import numpy as np

from ..spec.bias import STATIC_KINDS
from ..spec.cv import DERIVED_KINDS

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PLUMED_ROOT = os.path.join(ROOT, "plumed4dev")


def _topology_pdb(topology) -> str:
    """A MOLINFO structure file: atom serial = atom index + 1, residue number = residue index + 1 (sequential across
    chains), chains A, B, ..., TER after each chain (coordinates are not used by MOLINFO's residue/atom-name lookup).
    Written by hand: OpenMM's PDBFile restarts residue numbers per chain (PLUMED's lookup by number then finds the
    first chain) and gives TER records a serial, which shifts every later atom serial (= PLUMED atom number)."""
    lines = []
    for ci, chain in enumerate(topology.chains()):
        cid = chr(ord("A") + ci % 26)
        res = None
        for res in chain.residues():
            for a in res.atoms():
                name = a.name if len(a.name) >= 4 else f" {a.name}"
                el = a.element.symbol if a.element is not None else ""
                lines.append(f"ATOM  {a.index + 1:5d} {name:<4s} {res.name:>3s} {cid}{res.index + 1:4d}    "
                             f"{0.0:8.3f}{0.0:8.3f}{0.0:8.3f}{1.0:6.2f}{0.0:6.2f}          {el:>2s}")
        if res is not None:
            lines.append(f"TER         {res.name:>3s} {cid}{res.index + 1:4d}")
    return "\n".join(lines + ["END"]) + "\n"


def plumed_input(cvs, biases, params: dict | None = None, use_pbc: bool = True, files: dict | None = None,
                 topology=None) -> str:
    """files: filled with {file name: text} of the reference PDBs that rmsd / pathmsd need (run_driver writes them)."""
    from ..spec.pdb import frames_text
    params = params or {}
    lines, labels, paths = [], {}, {}

    def ref(entry, center, pbc):
        if isinstance(entry, int):
            return str(entry + 1)
        key = (entry, center, pbc)
        if key not in labels:
            labels[key] = f"va{len(labels)}"
            act = "COM" if center == "mass" else "CENTER"
            lines.append(f"{labels[key]}: {act} ATOMS={','.join(str(a + 1) for a in entry)}{'' if pbc else ' NOPBC'}")
        return labels[key]

    # PLUMED argument name per CV: POSITION is one action with components <label>.x/.y/.z
    arg = {c.name: f"{c.name}.{c.parameters['component']}" if c.kind == "position" else c.name for c in cvs}
    # PLUMED needs an action's arguments defined before it: non-combine CVs in declaration order, then the combines in
    # topological order (nested combine, docs/design_cvgraph.md S6); without nesting the action lines keep their order
    # relative to each other except that combines move after the CVs they combine
    from ..cv.selection import combine_order
    for cv in [c for c in cvs if c.kind not in DERIVED_KINDS] + combine_order(cvs):
        if cv.kind in ("coordination", "contacts"):
            # contract §1.1: switch 1 / (1 + (r/r0)^nn) = PLUMED RATIONAL with MM = 2 NN (D_0 = 0), exactly; the
            # optional quintic r^2 taper (cutoff) has no PLUMED form (D_MAX stretches differently) -> refused
            p = cv.parameters
            if p.get("cutoff") is not None:
                raise NotImplementedError("pair CVs with a cutoff use a squared-distance quintic taper; PLUMED D_MAX "
                                          "is a different CV")
            # SWITCH={RATIONAL ...}, not R_0= / NN= keywords: the keyword form gets an automatic D_MAX (switch < 1e-5
            # dropped), measured 6e-3 off on 60 x 10 ala2 pairs; the string form has no cutoff
            sw = f"R_0={p['r0']!r} NN={int(p['nn'])} MM={2 * int(p['nn'])}"
            swk = f"SWITCH={{RATIONAL {sw}}}"
            nopbc = "" if (use_pbc and cv.pbc) else " NOPBC"
            if cv.kind == "coordination":
                a, b = (e if isinstance(e, tuple) else (e,) for e in cv.atoms)
                if set(a) & set(b):
                    raise NotImplementedError(f"CV {cv.name}: overlapping coordination groups (PLUMED would count "
                                              "a shared pair twice)")
                lines.append(f"{cv.name}: COORDINATION GROUPA={','.join(str(i + 1) for i in a)} "
                             f"GROUPB={','.join(str(j + 1) for j in b)} {swk}{nopbc}")
            elif all(w == 1.0 for w in p["weights"]):
                lines.append(f"{cv.name}: COORDINATION PAIR GROUPA={','.join(str(i + 1) for i, _ in cv.atoms)} "
                             f"GROUPB={','.join(str(j + 1) for _, j in cv.atoms)} {swk}{nopbc}")
            else:
                parts = " ".join(f"ATOMS{k + 1}={i + 1},{j + 1} WEIGHT{k + 1}={w!r}"
                                 for k, ((i, j), w) in enumerate(zip(cv.atoms, p["weights"])))
                lines.append(f"{cv.name}: CONTACTMAP {parts} {swk} SUM{nopbc}")
            continue
        if cv.kind == "drmsd":     # docs/design_drmsd.md: what PLUMED's DRMSD shortcut expands to (colvar/DRMSD.cpp:
            p = cv.parameters      # DISTANCE vector, CONSTANT references, CUSTOM (x-y)^2, SUM, CUSTOM /N and sqrt)
            nopbc = "" if (use_pbc and cv.pbc) else " NOPBC"
            atoms = " ".join(f"ATOMS{k + 1}={i + 1},{j + 1}" for k, (i, j) in enumerate(cv.atoms))
            n = len(cv.atoms)
            lines += [f"{cv.name}_d: DISTANCE {atoms}{nopbc}",
                      f"{cv.name}_ref: CONSTANT VALUES={','.join(repr(float(x)) for x in p['reference'])}",
                      f"{cv.name}_diffs: CUSTOM ARG={cv.name}_d,{cv.name}_ref FUNC=(x-y)*(x-y) PERIODIC=NO",
                      f"{cv.name}_u: SUM ARG={cv.name}_diffs PERIODIC=NO",
                      f"{cv.name}: CUSTOM ARG={cv.name}_u FUNC={'x' if p['squared'] else 'sqrt(x'}/{n}"
                      f"{'' if p['squared'] else ')'} PERIODIC=NO"]
            continue
        if cv.kind == "gyrate":
            line = f"{cv.name}: GYRATION_FAST ATOMS={','.join(str(a + 1) for a in cv.atoms)}"
            if cv.parameters.get("center", "geometric") == "mass":
                line += " MASS_WEIGHTED"
            lines.append(line + ("" if use_pbc and cv.pbc else " NOPBC"))
            continue
        if cv.kind == "position":
            pbc = use_pbc and cv.pbc
            atom = ref(cv.atoms[0], cv.parameters.get("center", "mass"), pbc)
            lines.append(f"{cv.name}: POSITION ATOM={atom}{'' if pbc else ' NOPBC'}")
            continue
        if cv.kind in ("alpharmsd", "antibetarmsd"):
            if topology is None:
                raise ValueError(f"CV {cv.name}: {cv.kind} needs a topology (run_driver(..., topology=...))")
            if files is None:
                raise ValueError("secondary-structure CVs need files={} (run_driver does)")
            if "struct.pdb" not in files:
                files["struct.pdb"] = _topology_pdb(topology)
                lines.insert(0, "MOLINFO STRUCTURE=struct.pdb")
            p = cv.parameters
            residues = cv.parameters["residues"]
            residues = "all" if residues == "all" else ",".join(str(r + 1) for r in residues)
            act = "ALPHARMSD" if cv.kind == "alpharmsd" else "ANTIBETARMSD"
            line = (f"{cv.name}: {act} RESIDUES={residues} TYPE={p['type'].upper()} R_0={p['r_0']!r} "
                    f"D_0={p['d_0']!r} NN={p['nn']!r} MM={p['mm']!r}")
            if cv.kind == "antibetarmsd":
                line += f" STYLE={p['style'].upper()}"
                if p.get("strands_cutoff", 0.0) > 0:
                    line += f" STRANDS_CUTOFF={p['strands_cutoff']!r}"
            lines.append(line + ("" if use_pbc and cv.pbc else " NOPBC"))
            continue
        if cv.kind in ("rmsd", "pathmsd"):
            if files is None:
                raise ValueError("rmsd / pathmsd need reference files: pass files={} (run_driver does)")
            p = cv.parameters
            nopbc = "" if (use_pbc and cv.pbc) else " NOPBC"
            if cv.kind == "rmsd":
                files[f"ref_{cv.name}.pdb"] = frames_text(cv.atoms, [p["reference"]], [p["align"]], [p["displace"]])
                lines.append(f"{cv.name}: RMSD REFERENCE=ref_{cv.name}.pdb TYPE={p['type'].upper()}"
                             f"{' SQUARED' if p['squared'] else ''}{nopbc}")
                continue
            key = (cv.atoms, p["frames"], p["align"], p["displace"], p["lambda"], nopbc)
            if key not in paths:
                paths[key] = f"pm{len(paths)}"
                files[f"{paths[key]}.pdb"] = frames_text(cv.atoms, p["frames"], p["align"], p["displace"])
                lines.append(f"{paths[key]}: PATHMSD REFERENCE={paths[key]}.pdb LAMBDA={p['lambda']!r}{nopbc}")
            comp = "sss" if p["component"] == "s" else "zzz"
            lines.append(f"{cv.name}: COMBINE ARG={paths[key]}.{comp} PERIODIC=NO")
            continue
        if cv.kind == "cvpath":    # docs/design_ptp1b_base.md §2: PLUMED FUNCPATHGENERAL, frames in a reference file
            if files is None:
                raise ValueError("cvpath needs reference files: pass files={} (run_driver does)")
            p = cv.parameters
            key = ("cvpath", p["args"], p["frames"], p["coefficients"], p["lambda"])
            if key not in paths:
                paths[key] = f"cp{len(paths)}"
                files[f"{paths[key]}.dat"] = "".join(f"{i} " + " ".join(repr(v) for v in f) + "\n"
                                                    for i, f in enumerate(p["frames"]))
                fmt = lambda xs: ",".join(repr(float(x)) for x in xs)
                lines.append(f"{paths[key]}: FUNCPATHGENERAL ARG={','.join(arg.get(a, a) for a in p['args'])} "
                             f"LAMBDA={p['lambda']!r} COEFFICIENTS={fmt(p['coefficients'])} "
                             f"REFERENCE={paths[key]}.dat")
            lines.append(f"{cv.name}: COMBINE ARG={paths[key]}.{p['component']} PERIODIC=NO")
            continue
        if cv.kind == "trig":      # docs/design_ptp1b_base.md §1: c * cos / sin(n * (x - x0)), PLUMED CUSTOM
            p = cv.parameters
            lines.append(f"{cv.name}: CUSTOM ARG={arg.get(p['args'][0], p['args'][0])} VAR=x "
                         f"FUNC=({p['coefficient']!r})*{p['function']}(({p['multiplier']!r})*(x-({p['offset']!r}))) "
                         "PERIODIC=NO")
            continue
        if cv.kind == "combine":
            p = cv.parameters
            fmt = lambda xs: ",".join(repr(float(x)) for x in xs)
            lines.append(f"{cv.name}: COMBINE ARG={','.join(arg.get(a, a) for a in p['args'])} COEFFICIENTS={fmt(p['coefficients'])} "
                         f"PARAMETERS={fmt(p['offsets'])} POWERS={fmt(p['powers'])} PERIODIC=NO")
            continue
        pbc = use_pbc and cv.pbc
        pts = [ref(e, cv.parameters.get("center", "mass"), pbc) for e in cv.atoms]
        act = {"distance": "DISTANCE", "angle": "ANGLE", "torsion": "TORSION"}[cv.kind]
        lines.append(f"{cv.name}: {act} ATOMS={','.join(pts)}{'' if pbc else ' NOPBC'}")
    biases = [b for b in biases if b.kind in STATIC_KINDS]  # metad: see metad_replay
    for b in biases:
        p = b.parameters
        k = [params.get(b.global_name("kappa", cv), p["kappa"][i]) for i, cv in enumerate(b.cvs)]
        at = [params.get(b.global_name("at", cv), p["at"][i]) for i, cv in enumerate(b.cvs)]
        fmt = lambda xs: ",".join(repr(float(x)) for x in xs)
        line = {"harmonic": "RESTRAINT", "upper_wall": "UPPER_WALLS", "lower_wall": "LOWER_WALLS"}[b.kind]
        line = f"{b.name}: {line} ARG={','.join(arg[c] for c in b.cvs)} AT={fmt(at)} KAPPA={fmt(k)}"
        if b.kind != "harmonic":
            line += f" EXP={fmt(p['exp'])} EPS={fmt(p['eps'])} OFFSET={fmt(p['offset'])}"
        lines.append(line)
    args = [arg[c.name] for c in cvs] + [f"{b.name}.bias" for b in biases]
    lines.append(f"PRINT ARG={','.join(args)} FILE=COLVAR FMT=%.15e")
    return "\n".join(lines) + "\n"


def write_xyz(path: str, frames: np.ndarray, box: np.ndarray | None) -> np.ndarray:
    """Write frames (nm) and return them as re-read from the file."""
    with open(path, "w") as fh:
        for f in frames:
            if box is None:
                bl = ""
            elif np.allclose(box - np.diag(np.diag(box)), 0):
                bl = " ".join(f"{box[i, i]:.12f}" for i in range(3))
            else:
                bl = " ".join(f"{v:.12f}" for v in box.reshape(-1))
            fh.write(f"{len(f)}\n{bl}\n")
            for x in f:
                fh.write(f"X {x[0]:.12f} {x[1]:.12f} {x[2]:.12f}\n")
    return read_xyz(path)


def read_xyz(path: str) -> np.ndarray:
    lines = open(path).read().split("\n")
    out, k = [], 0
    while k < len(lines) and lines[k].strip():
        n = int(lines[k])
        out.append(np.array([[float(v) for v in l.split()[1:4]] for l in lines[k + 2:k + 2 + n]]))
        k += n + 2
    return np.array(out)


def run_driver(workdir: str, frames: np.ndarray, box: np.ndarray | None, masses, cvs, biases,
               params: dict | None = None, use_pbc: bool = True, plumed_root: str = PLUMED_ROOT,
               topology=None) -> dict:
    """Returns {"frames": re-read frames, "cv": (nf, n_cv), "bias": (nf,) total bias, "forces": (nf, N, 3)}.
    topology: the OpenMM Topology (needed by alpharmsd / antibetarmsd, for the MOLINFO structure file)."""
    os.makedirs(workdir, exist_ok=True)
    frames = write_xyz(os.path.join(workdir, "frames.xyz"), frames, box if use_pbc else None)
    with open(os.path.join(workdir, "masses.mc"), "w") as fh:
        fh.write("#! FIELDS index mass charge\n")
        for i, m in enumerate(masses):
            fh.write(f"{i} {float(m):.10f} 0.0\n")
    files = {}
    text = plumed_input(cvs, biases, params, use_pbc, files, topology)
    for name, content in files.items():
        with open(os.path.join(workdir, name), "w") as fh:
            fh.write(content)
    with open(os.path.join(workdir, "plumed.dat"), "w") as fh:
        fh.write(text)
    for f in ("COLVAR", "forces.dat"):
        if os.path.exists(os.path.join(workdir, f)):
            os.remove(os.path.join(workdir, f))
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(plumed_root, "lib")
        + (os.pathsep + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""))
    cmd = [os.path.join(plumed_root, "bin", "plumed"), "driver", "--ixyz", "frames.xyz", "--plumed", "plumed.dat",
           "--mc", "masses.mc", "--dump-forces", "forces.dat", "--dump-forces-fmt", "%.15e"]
    r = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True)
    with open(os.path.join(workdir, "driver.log"), "w") as fh:
        fh.write(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"plumed driver rc={r.returncode}, see {workdir}/driver.log")
    col = np.atleast_2d(np.loadtxt(os.path.join(workdir, "COLVAR"), comments="#"))
    ncv = len(cvs)
    return {"frames": frames, "cv": col[:, 1:1 + ncv], "bias": col[:, 1 + ncv:].sum(1),
            "forces": read_xyz(os.path.join(workdir, "forces.dat"))}


def _plumed_bound(x: float) -> str:
    import math
    if abs(x - math.pi) < 1e-15:
        return "pi"
    if abs(x + math.pi) < 1e-15:
        return "-pi"
    return repr(float(x))


def metad_replay(workdir: str, steps, times, cv, cv_names, periods, bias, stride: int, timestep_ps: float,
                 plumed_root: str = PLUMED_ROOT) -> dict:
    """Feed a CV time series to PLUMED METAD (same parameters, GRID_*) with `plumed driver --noatoms`.

    steps / times / cv: the samples at steps 0, stride, 2 stride, ... (the MD's segment-boundary readouts), float64.
    PLUMED sees step k * stride as `--trajectory-stride stride`, so METAD PACE = bias pace deposits at the same steps.
    Returns {"hills": (n, 1 + 2 d + 1) [time, centers..., sigmas..., height as deposited], "bias": V(s_k) per sample
    (PLUMED's grid with spline, evaluated before the hill of that step is added), "dbias": dV/ds_j at s_k (the bias
    force on the CVs, DUMPDERIVATIVES)}.
    PLUMED writes well-tempered heights scaled by gamma / (gamma - 1) in HILLS; this undoes it.
    """
    os.makedirs(workdir, exist_ok=True)
    steps = list(steps)
    if steps != [k * stride for k in range(len(steps))]:
        raise ValueError(f"samples must be at 0, {stride}, 2*{stride}, ...; got {steps[:4]}...")
    p = bias.parameters
    with open(os.path.join(workdir, "cv.dat"), "w") as fh:
        fh.write("#! FIELDS time " + " ".join(cv_names) + "\n")
        for n, per in zip(cv_names, periods):
            if per > 0:
                fh.write(f"#! SET min_{n} -pi\n#! SET max_{n} pi\n")
        for t, row in zip(times, cv):
            fh.write(f"{t:.17g} " + " ".join(f"{v:.17g}" for v in row) + "\n")
    fmt = lambda xs: ",".join(repr(float(x)) for x in xs)
    lines = [f"{n}: READ FILE=cv.dat VALUES={n} IGNORE_TIME IGNORE_FORCES" for n in cv_names]
    line = (f"{bias.name}: METAD ARG={','.join(cv_names)} SIGMA={fmt(p['sigma'])} HEIGHT={p['height']!r} "
            f"PACE={p['pace']} GRID_MIN={','.join(_plumed_bound(x) for x in p['grid_min'])} "
            f"GRID_MAX={','.join(_plumed_bound(x) for x in p['grid_max'])} "
            f"GRID_BIN={','.join(str(b) for b in p['grid_bin'])} FILE=HILLS FMT=%25.17g")
    if p.get("interval") is not None:
        line += f" INTERVAL={fmt(p['interval'])}"
    if "biasfactor" in p:
        line += f" BIASFACTOR={p['biasfactor']!r} TEMP={p['temperature']!r}"
    elif "temperature" in p:
        line += f" TEMP={p['temperature']!r}"
    lines.append(line)
    lines.append(f"PRINT ARG={','.join(cv_names)},{bias.name}.bias FILE=COLVAR FMT=%25.17g")
    lines.append(f"DUMPDERIVATIVES ARG={bias.name}.bias FILE=DERIV FMT=%25.17g")
    with open(os.path.join(workdir, "plumed.dat"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    for f in ("COLVAR", "HILLS", "DERIV"):
        if os.path.exists(os.path.join(workdir, f)):
            os.remove(os.path.join(workdir, f))
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(plumed_root, "lib")
        + (os.pathsep + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""))
    cmd = [os.path.join(plumed_root, "bin", "plumed"), "driver", "--noatoms", "--plumed", "plumed.dat",
           "--trajectory-stride", str(stride), "--timestep", repr(float(timestep_ps))]
    r = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True)
    with open(os.path.join(workdir, "driver.log"), "w") as fh:
        fh.write(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"plumed driver rc={r.returncode}, see {workdir}/driver.log")
    hills = np.atleast_2d(np.loadtxt(os.path.join(workdir, "HILLS"), comments="#"))
    if "biasfactor" in p and p["biasfactor"] > 1.0:
        g = p["biasfactor"]
        hills[:, 1 + 2 * len(cv_names)] *= (g - 1.0) / g
    col = np.atleast_2d(np.loadtxt(os.path.join(workdir, "COLVAR"), comments="#"))
    der = np.atleast_2d(np.loadtxt(os.path.join(workdir, "DERIV"), comments="#"))[:, 2].reshape(len(col), len(cv_names))
    return {"hills": hills[:, :2 + 2 * len(cv_names)], "bias": col[:, -1], "dbias": der, "colvar": col}


def pbmetad_replay(workdir: str, steps, times, cv, cv_names, periods, bias, stride: int, timestep_ps: float,
                   plumed_root: str = PLUMED_ROOT) -> dict:
    """Feed a CV time series to PLUMED PBMETAD (same SIGMA / HEIGHT / PACE / BIASFACTOR / TEMP / GRID_*, one 1-D bias
    per CV) with `plumed driver --noatoms` (docs/design_pbmetad.md PB-V1). Samples at steps 0, stride, 2 stride, ...
    Returns {"hills": [per family: (n, 4) rows time, centre, sigma, height as deposited], "bias": V_pb(s_k) per sample
    (PBMetaD::calculate before the hills of step k), "dbias": dV_pb/ds_j at s_k (DUMPDERIVATIVES)}.
    PBMetaD::writeGaussian scales well-tempered heights by gamma / (gamma - 1) in the HILLS files; this undoes it."""
    os.makedirs(workdir, exist_ok=True)
    steps = list(steps)
    if steps != [k * stride for k in range(len(steps))]:
        raise ValueError(f"samples must be at 0, {stride}, 2*{stride}, ...; got {steps[:4]}...")
    p = bias.parameters
    with open(os.path.join(workdir, "cv.dat"), "w") as fh:
        fh.write("#! FIELDS time " + " ".join(cv_names) + "\n")
        for n, per in zip(cv_names, periods):
            if per > 0:
                fh.write(f"#! SET min_{n} -pi\n#! SET max_{n} pi\n")
        for t, row in zip(times, cv):
            fh.write(f"{t:.17g} " + " ".join(f"{v:.17g}" for v in row) + "\n")
    fmt = lambda xs: ",".join(repr(float(x)) for x in xs)
    files = [f"HILLS.{i}" for i in range(len(cv_names))]
    lines = [f"{n}: READ FILE=cv.dat VALUES={n} IGNORE_TIME IGNORE_FORCES" for n in cv_names]
    line = (f"{bias.name}: PBMETAD ARG={','.join(cv_names)} SIGMA={fmt(p['sigma'])} HEIGHT={p['height']!r} "
            f"PACE={p['pace']} TEMP={p['temperature']!r} FILE={','.join(files)} FMT=%25.17g "
            f"GRID_MIN={','.join(_plumed_bound(x) for x in p['grid_min'])} "
            f"GRID_MAX={','.join(_plumed_bound(x) for x in p['grid_max'])} "
            f"GRID_BIN={','.join(str(b) for b in p['grid_bin'])}")
    if p.get("biasfactor") is not None:
        line += f" BIASFACTOR={p['biasfactor']!r}"
    lines.append(line)
    lines.append(f"PRINT ARG={','.join(cv_names)},{bias.name}.bias FILE=COLVAR FMT=%25.17g")
    lines.append(f"DUMPDERIVATIVES ARG={bias.name}.bias FILE=DERIV FMT=%25.17g")
    with open(os.path.join(workdir, "plumed.dat"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    for f in ["COLVAR", "DERIV"] + files:
        if os.path.exists(os.path.join(workdir, f)):
            os.remove(os.path.join(workdir, f))
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(plumed_root, "lib")
        + (os.pathsep + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""))
    cmd = [os.path.join(plumed_root, "bin", "plumed"), "driver", "--noatoms", "--plumed", "plumed.dat",
           "--trajectory-stride", str(stride), "--timestep", repr(float(timestep_ps))]
    r = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True)
    with open(os.path.join(workdir, "driver.log"), "w") as fh:
        fh.write(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"plumed driver rc={r.returncode}, see {workdir}/driver.log")
    hills = []
    for f in files:
        h = np.atleast_2d(np.loadtxt(os.path.join(workdir, f), comments="#"))[:, :4].copy()
        if p.get("biasfactor") is not None and p["biasfactor"] > 1.0:
            g = p["biasfactor"]
            h[:, 3] *= (g - 1.0) / g
        hills.append(h)
    col = np.atleast_2d(np.loadtxt(os.path.join(workdir, "COLVAR"), comments="#"))
    der = np.atleast_2d(np.loadtxt(os.path.join(workdir, "DERIV"), comments="#"))[:, 2].reshape(len(col), len(cv_names))
    return {"hills": hills, "bias": col[:, -1], "dbias": der, "colvar": col}


def _ves_blocks(path: str, ncols_tail: int) -> list:
    """PLUMED VES coefficient-style files: one block per iteration ('#! SET iteration n' ... rows). Returns
    [(iteration, array of the value columns)], the value columns being the ncols_tail columns before the trailing
    'index' column."""
    out, it, rows = [], None, []
    for line in open(path):
        if line.startswith("#! SET iteration"):
            if it is not None:
                out.append((it, np.array(rows)))
            it, rows = int(line.split()[-1]), []
        elif line.startswith("#") or not line.strip():
            continue
        else:
            v = line.split()
            rows.append([float(x) for x in v[-1 - ncols_tail:-1]])
    if it is not None:
        out.append((it, np.array(rows)))
    return out


def ves_replay(workdir: str, steps, times, cv, cv_names, periods, bias, stride: int, timestep_ps: float,
               plumed_root: str = PLUMED_ROOT) -> dict:
    """Feed a CV time series to PLUMED VES_LINEAR_EXPANSION + OPT_AVERAGED_SGD (BF_LEGENDRE / BF_FOURIER, TD_UNIFORM /
    TD_WELLTEMPERED; same ORDER / interval / GRID_BINS / TEMP / STRIDE = pace / STEPSIZE) with `plumed driver
    --noatoms` (docs/design_ves.md VE-V1). Samples at steps 0, stride, 2 stride, ...: PLUMED accumulates one sample per
    frame, as our Sidecar does per segment boundary.
    Returns {"coeffs": [(iteration, (nc, 2) [coeffs, aux])], "gradient": [(it, (nc, 1))], "hessian": [(it, (nc, 1))],
    "td_aver": [(it, (nc, 1))], "bias": V(s_k) per sample (before the iteration of step k), "dbias": dV/ds (DUMPDERIVATIVES)}."""
    os.makedirs(workdir, exist_ok=True)
    steps = list(steps)
    if steps != [k * stride for k in range(len(steps))]:
        raise ValueError(f"samples must be at 0, {stride}, 2*{stride}, ...; got {steps[:4]}...")
    p = bias.parameters
    with open(os.path.join(workdir, "cv.dat"), "w") as fh:
        fh.write("#! FIELDS time " + " ".join(cv_names) + "\n")
        for n, per in zip(cv_names, periods):
            if per > 0:
                fh.write(f"#! SET min_{n} -pi\n#! SET max_{n} pi\n")
        for t, row in zip(times, cv):
            fh.write(f"{t:.17g} " + " ".join(f"{v:.17g}" for v in row) + "\n")
    lines = [f"{n}: READ FILE=cv.dat VALUES={n} IGNORE_TIME IGNORE_FORCES" for n in cv_names]
    bfs = []
    for k, n in enumerate(cv_names):
        kind = {"legendre": "BF_LEGENDRE", "fourier": "BF_FOURIER"}[p["basis"][k]]
        lines.append(f"bf{k}: {kind} ORDER={p['order'][k]} MINIMUM={_plumed_bound(p['basis_min'][k])} "
                     f"MAXIMUM={_plumed_bound(p['basis_max'][k])}")
        bfs.append(f"bf{k}")
    td = ""
    if p["target"] == "welltempered":
        lines.append(f"td: TD_WELLTEMPERED BIASFACTOR={p['biasfactor']!r}")
        td = " TARGET_DISTRIBUTION=td"
    lines.append(f"{bias.name}: VES_LINEAR_EXPANSION ARG={','.join(cv_names)} BASIS_FUNCTIONS={','.join(bfs)} "
                 f"TEMP={p['temperature']!r} GRID_BINS={','.join(str(b) for b in p['grid_bin'])}" + td)
    fmt = "%25.17g"
    opt = (f"opt: OPT_AVERAGED_SGD BIAS={bias.name} STRIDE={p['pace']} STEPSIZE={p['stepsize']!r} "
           f"COEFFS_FILE=coeffs.data COEFFS_OUTPUT=1 COEFFS_FMT={fmt} GRADIENT_FILE=gradient.data GRADIENT_OUTPUT=1 "
           f"GRADIENT_FMT={fmt} HESSIAN_FILE=hessian.data HESSIAN_OUTPUT=1 HESSIAN_FMT={fmt} "
           f"TARGETDIST_AVERAGES_FILE=tdaver.data TARGETDIST_AVERAGES_OUTPUT=1 TARGETDIST_AVERAGES_FMT={fmt}")
    if p["target"] == "welltempered":
        opt += f" TARGETDIST_STRIDE={p['targetdist_stride']}"
    lines.append(opt)
    lines.append(f"PRINT ARG={','.join(cv_names)},{bias.name}.bias FILE=COLVAR FMT={fmt}")
    lines.append(f"DUMPDERIVATIVES ARG={bias.name}.bias FILE=DERIV FMT={fmt}")
    with open(os.path.join(workdir, "plumed.dat"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    for f in ("COLVAR", "DERIV", "coeffs.data", "gradient.data", "hessian.data", "tdaver.data"):
        if os.path.exists(os.path.join(workdir, f)):
            os.remove(os.path.join(workdir, f))
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(plumed_root, "lib")
        + (os.pathsep + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""))
    cmd = [os.path.join(plumed_root, "bin", "plumed"), "driver", "--noatoms", "--plumed", "plumed.dat",
           "--trajectory-stride", str(stride), "--timestep", repr(float(timestep_ps))]
    r = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True)
    with open(os.path.join(workdir, "driver.log"), "w") as fh:
        fh.write(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"plumed driver rc={r.returncode}, see {workdir}/driver.log")
    col = np.atleast_2d(np.loadtxt(os.path.join(workdir, "COLVAR"), comments="#"))
    der = np.atleast_2d(np.loadtxt(os.path.join(workdir, "DERIV"), comments="#"))[:, 2].reshape(len(col), len(cv_names))
    j = lambda f, n: _ves_blocks(os.path.join(workdir, f), n)
    return {"coeffs": j("coeffs.data", 2), "gradient": j("gradient.data", 1), "hessian": j("hessian.data", 1),
            "td_aver": j("tdaver.data", 1), "bias": col[:, -1], "dbias": der}


def opes_expanded_replay(workdir: str, steps, times, cv, cv_names, periods, bias, stride: int, timestep_ps: float,
                         plumed_root: str = PLUMED_ROOT) -> dict:
    """Feed a CV time series to PLUMED ECV_UMBRELLAS_LINE + OPES_EXPANDED (same SIGMA / CV_MIN / CV_MAX / SPACING /
    BARRIER / ADD_P0 / TEMP / PACE / OBSERVATION_STEPS; PRINT_STRIDE 1) with `plumed driver --noatoms`
    (docs/design_opes_expanded.md EX-V1). Samples at steps 0, stride, 2 stride, ...
    Returns {"deltafs": (n, 2 + N) rows [time, rct, DeltaF_k...] from the init on, "names": DeltaF field names,
    "bias": V(s_k) per sample (before the update of step k), "dbias": dV/ds_j (DUMPDERIVATIVES on the ECV
    components, which are identity copies of the CVs)}."""
    os.makedirs(workdir, exist_ok=True)
    steps = list(steps)
    if steps != [k * stride for k in range(len(steps))]:
        raise ValueError(f"samples must be at 0, {stride}, 2*{stride}, ...; got {steps[:4]}...")
    p = bias.parameters
    with open(os.path.join(workdir, "cv.dat"), "w") as fh:
        fh.write("#! FIELDS time " + " ".join(cv_names) + "\n")
        for n, per in zip(cv_names, periods):
            if per > 0:
                fh.write(f"#! SET min_{n} -pi\n#! SET max_{n} pi\n")
        for t, row in zip(times, cv):
            fh.write(f"{t:.17g} " + " ".join(f"{v:.17g}" for v in row) + "\n")
    fmt = lambda xs: ",".join(_plumed_bound(x) for x in xs)
    lines = [f"{n}: READ FILE=cv.dat VALUES={n} IGNORE_TIME IGNORE_FORCES" for n in cv_names]
    ecv = (f"ecv: ECV_UMBRELLAS_LINE ARG={','.join(cv_names)} TEMP={p['temperature']!r} CV_MIN={fmt(p['cv_min'])} "
           f"CV_MAX={fmt(p['cv_max'])} SIGMA={p['sigma']!r} SPACING={p['spacing']!r}")
    if p.get("barrier") is not None:
        ecv += f" BARRIER={p['barrier']!r}"
    if p.get("add_p0"):
        ecv += " ADD_P0"
    lines.append(ecv)
    lines.append(f"{bias.name}: OPES_EXPANDED ARG=ecv.* PACE={p['pace']} OBSERVATION_STEPS={p['observation_steps']} "
                 f"PRINT_STRIDE=1 FILE=DELTAFS FMT=%25.17g")
    lines.append(f"PRINT ARG={','.join(cv_names)},{bias.name}.bias FILE=COLVAR FMT=%25.17g")
    lines.append(f"DUMPDERIVATIVES ARG={bias.name}.bias FILE=DERIV FMT=%25.17g")
    with open(os.path.join(workdir, "plumed.dat"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    for f in ("COLVAR", "DERIV", "DELTAFS"):
        if os.path.exists(os.path.join(workdir, f)):
            os.remove(os.path.join(workdir, f))
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(plumed_root, "lib")
        + (os.pathsep + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""))
    cmd = [os.path.join(plumed_root, "bin", "plumed"), "driver", "--noatoms", "--plumed", "plumed.dat",
           "--trajectory-stride", str(stride), "--timestep", repr(float(timestep_ps))]
    r = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True)
    with open(os.path.join(workdir, "driver.log"), "w") as fh:
        fh.write(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"plumed driver rc={r.returncode}, see {workdir}/driver.log")
    names = open(os.path.join(workdir, "DELTAFS")).readline().split()[2:]
    dfs = np.atleast_2d(np.loadtxt(os.path.join(workdir, "DELTAFS"), comments="#"))
    col = np.atleast_2d(np.loadtxt(os.path.join(workdir, "COLVAR"), comments="#"))
    der = np.atleast_2d(np.loadtxt(os.path.join(workdir, "DERIV"), comments="#"))[:, 2].reshape(len(col), len(cv_names))
    return {"deltafs": dfs, "names": names, "bias": col[:, -1], "dbias": der}


def metad_replay_multi(workdir: str, steps, times, cvs_per_walker, cv_names, periods, bias, stride: int,
                       timestep_ps: float, plumed_root: str = PLUMED_ROOT) -> dict:
    """Multiple walkers: `mpirun -np N plumed driver --multi N --noatoms` with METAD ... WALKERS_MPI (PLUMED's shared-
    hills multiple walkers). Replica r reads cv.r.dat through its own plumed.r.dat. cvs_per_walker: list of (n, d)
    arrays, the samples of each walker at the same steps. Returns {"hills": rows [time, centers..., sigmas...,
    height as deposited] in PLUMED's order (round by round, walker 0 first), "bias": [(n,) per walker]}."""
    import shutil as _sh
    os.makedirs(workdir, exist_ok=True)
    nw = len(cvs_per_walker)
    steps = list(steps)
    if steps != [k * stride for k in range(len(steps))]:
        raise ValueError(f"samples must be at 0, {stride}, 2*{stride}, ...; got {steps[:4]}...")
    p = bias.parameters
    fmt = lambda xs: ",".join(repr(float(x)) for x in xs)
    for r, cv in enumerate(cvs_per_walker):
        with open(os.path.join(workdir, f"cv.{r}.dat"), "w") as fh:
            fh.write("#! FIELDS time " + " ".join(cv_names) + "\n")
            for n, per in zip(cv_names, periods):
                if per > 0:
                    fh.write(f"#! SET min_{n} -pi\n#! SET max_{n} pi\n")
            for t, row in zip(times, cv):
                fh.write(f"{t:.17g} " + " ".join(f"{v:.17g}" for v in row) + "\n")
        lines = [f"{n}: READ FILE=cv.{r}.dat VALUES={n} IGNORE_TIME IGNORE_FORCES" for n in cv_names]
        line = (f"{bias.name}: METAD ARG={','.join(cv_names)} SIGMA={fmt(p['sigma'])} HEIGHT={p['height']!r} "
                f"PACE={p['pace']} GRID_MIN={','.join(_plumed_bound(x) for x in p['grid_min'])} "
                f"GRID_MAX={','.join(_plumed_bound(x) for x in p['grid_max'])} "
                f"GRID_BIN={','.join(str(b) for b in p['grid_bin'])} WALKERS_MPI FILE=HILLS FMT=%25.17g")
        if p.get("interval") is not None:
            line += f" INTERVAL={fmt(p['interval'])}"
        if "biasfactor" in p:
            line += f" BIASFACTOR={p['biasfactor']!r} TEMP={p['temperature']!r}"
        lines += [line, f"PRINT ARG={','.join(cv_names)},{bias.name}.bias FILE=COLVAR FMT=%25.17g"]
        with open(os.path.join(workdir, f"plumed.{r}.dat"), "w") as fh:
            fh.write("\n".join(lines) + "\n")
    for f in ["HILLS"] + [f"COLVAR.{r}" for r in range(nw)]:
        if os.path.exists(os.path.join(workdir, f)):
            os.remove(os.path.join(workdir, f))
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(plumed_root, "lib")
        + (os.pathsep + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""))
    cmd = [_sh.which("mpirun") or "mpirun", "--oversubscribe", "-np", str(nw),
           os.path.join(plumed_root, "bin", "plumed"), "driver", "--multi", str(nw), "--noatoms", "--plumed", "plumed.dat",
           "--trajectory-stride", str(stride), "--timestep", repr(float(timestep_ps))]
    r = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True)
    with open(os.path.join(workdir, "driver.log"), "w") as fh:
        fh.write(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"mpirun plumed driver rc={r.returncode}, see {workdir}/driver.log")
    hills = np.atleast_2d(np.loadtxt(os.path.join(workdir, "HILLS"), comments="#"))
    if "biasfactor" in p and p["biasfactor"] > 1.0:
        g = p["biasfactor"]
        hills[:, 1 + 2 * len(cv_names)] *= (g - 1.0) / g
    bias_w = [np.atleast_2d(np.loadtxt(os.path.join(workdir, f"COLVAR.{r}"), comments="#"))[:, -1] for r in range(nw)]
    return {"hills": hills[:, :2 + 2 * len(cv_names)], "bias": bias_w}


OPES_FLAGS = (("fixed_sigma", "FIXED_SIGMA"), ("no_zed", "NO_ZED"), ("recursive_merge_off", "RECURSIVE_MERGE_OFF"))


def _opes_line(bias, cv_names, last_step: int, explore: bool = False) -> str:
    """The OPES_METAD(_EXPLORE) action line of opes_replay / opes_replay_multi (same parameters, fixed SIGMA)."""
    p = bias.parameters
    fmt = lambda xs: ",".join(repr(float(x)) for x in xs)
    action = "OPES_METAD_EXPLORE" if explore else "OPES_METAD"
    line = (f"{bias.name}: {action} ARG={','.join(cv_names)} PACE={p['pace']} BARRIER={p['barrier']!r} "
            f"TEMP={p['temperature']!r} SIGMA={fmt(p['sigma'])} FILE=KERNELS FMT=%25.17g "
            f"STATE_WFILE=STATE STATE_WSTRIDE={last_step}")
    if explore:
        # our opes_explore is fixed-sigma by definition (OE3); PLUMED's EXPLORE without FIXED_SIGMA rescales sigma
        # by (counter (d+2)/4)^(-1/(4+d)) at every PACE (:1081-1089), which is a different algorithm
        line += " FIXED_SIGMA"
    if p.get("biasfactor") is not None:
        line += f" BIASFACTOR={'inf' if p['biasfactor'] == 'inf' else repr(float(p['biasfactor']))}"
    for key, kw in (("epsilon", "EPSILON"), ("kernel_cutoff", "KERNEL_CUTOFF"),
                    ("compression_threshold", "COMPRESSION_THRESHOLD")):
        if p.get(key) is not None:
            line += f" {kw}={float(p[key])!r}"
    if p.get("sigma_min") is not None:
        line += f" SIGMA_MIN={fmt(p['sigma_min'])}"
    for key, kw in OPES_FLAGS:
        if p.get(key):
            line += f" {kw}"
    return line


def opes_replay(workdir: str, steps, times, cv, cv_names, periods, bias, stride: int, timestep_ps: float,
                plumed_root: str = PLUMED_ROOT, explore: bool = False) -> dict:
    """Feed a CV time series to PLUMED OPES_METAD (same parameters, fixed SIGMA) with `plumed driver --noatoms`
    (docs/design_opes.md O-V1). The grid parameters of the bias are ours (path B table) and are not passed: PLUMED's
    OPES sums the kernels directly. explore=True drives OPES_METAD_EXPLORE instead (docs/design_opes_explore.md
    OE-V1): same KERNELS/STATE format, unweighted kernels (height = prod(sigma0/sigma) with the user SIGMA scaled by
    sqrt(gamma) inside PLUMED), KDEnorm = counter.

    steps / times / cv as in metad_replay. Returns
      "kernels": (n - 1, 1 + 2 d + 2) KERNELS rows [time, centres..., sigmas..., height, logweight] as deposited;
      "colvar": rows [time, cv..., bias, rct, zed, neff, nker]; bias is V(s_k) before the kernel of step k, the other
                components are set in update(), i.e. after it;
      "dbias": (n, d) dV/ds at s_k (DUMPDERIVATIVES of the bias = -PLUMED's output force);
      "state": the STATE file at the last step: {"zed", "sum_weights", "sum_weights2", "counter", "kernels":
               rows [centres..., sigmas..., height]}.
    """
    os.makedirs(workdir, exist_ok=True)
    steps = list(steps)
    if steps != [k * stride for k in range(len(steps))]:
        raise ValueError(f"samples must be at 0, {stride}, 2*{stride}, ...; got {steps[:4]}...")
    p = bias.parameters
    with open(os.path.join(workdir, "cv.dat"), "w") as fh:
        fh.write("#! FIELDS time " + " ".join(cv_names) + "\n")
        for n, per in zip(cv_names, periods):
            if per > 0:
                fh.write(f"#! SET min_{n} -pi\n#! SET max_{n} pi\n")
        for t, row in zip(times, cv):
            fh.write(f"{t:.17g} " + " ".join(f"{v:.17g}" for v in row) + "\n")
    lines = [f"{n}: READ FILE=cv.dat VALUES={n} IGNORE_TIME IGNORE_FORCES" for n in cv_names]
    line = _opes_line(bias, cv_names, steps[-1], explore)
    lines.append(line)
    comps = ",".join(f"{bias.name}.{c}" for c in ("bias", "rct", "zed", "neff", "nker"))
    lines.append(f"PRINT ARG={','.join(cv_names)},{comps} FILE=COLVAR FMT=%25.17g")
    lines.append(f"DUMPDERIVATIVES ARG={bias.name}.bias FILE=DERIV FMT=%25.17g")
    with open(os.path.join(workdir, "plumed.dat"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    for f in ("COLVAR", "KERNELS", "DERIV", "STATE"):
        if os.path.exists(os.path.join(workdir, f)):
            os.remove(os.path.join(workdir, f))
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(plumed_root, "lib")
        + (os.pathsep + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""),
             PLUMED_NUM_THREADS="1")
    cmd = [os.path.join(plumed_root, "bin", "plumed"), "driver", "--noatoms", "--plumed", "plumed.dat",
           "--trajectory-stride", str(stride), "--timestep", repr(float(timestep_ps))]
    r = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True)
    with open(os.path.join(workdir, "driver.log"), "w") as fh:
        fh.write(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"plumed driver rc={r.returncode}, see {workdir}/driver.log")
    d = len(cv_names)
    kernels = np.atleast_2d(np.loadtxt(os.path.join(workdir, "KERNELS"), comments="#"))
    col = np.atleast_2d(np.loadtxt(os.path.join(workdir, "COLVAR"), comments="#"))
    der = np.atleast_2d(np.loadtxt(os.path.join(workdir, "DERIV"), comments="#"))[:, 2].reshape(len(col), d)
    state, rows = {}, []
    with open(os.path.join(workdir, "STATE")) as fh:
        for ln in fh:
            t = ln.split()
            if not t:
                continue
            if t[0] == "#!":
                if t[1] == "SET" and t[2] in ("zed", "sum_weights", "sum_weights2", "counter"):
                    state[t[2]] = float(t[3])
            else:
                rows.append([float(v) for v in t[1:2 + 2 * d]])  # drop time; centres, sigmas, height
    state["kernels"] = np.array(rows).reshape(len(rows), 2 * d + 1)
    return {"kernels": kernels, "colvar": col, "dbias": der, "state": state}


def _read_opes_state(path: str, d: int) -> dict:
    state, rows = {}, []
    with open(path) as fh:
        for ln in fh:
            t = ln.split()
            if not t:
                continue
            if t[0] == "#!":
                if t[1] == "SET" and t[2] in ("zed", "sum_weights", "sum_weights2", "counter"):
                    state[t[2]] = float(t[3])
            else:
                rows.append([float(v) for v in t[1:2 + 2 * d]])  # drop time; centres, sigmas, height
    state["kernels"] = np.array(rows).reshape(len(rows), 2 * d + 1)
    return state


def opes_replay_multi(workdir: str, steps, times, cvs_per_walker, cv_names, periods, bias, stride: int,
                      timestep_ps: float, plumed_root: str = PLUMED_ROOT) -> dict:
    """Multiple walkers sharing one OPES_METAD (docs/design_multibias.md §3): `mpirun -np N plumed driver --multi N
    --noatoms` with OPES_METAD ... WALKERS_MPI, replica r reading cv.r.dat (as metad_replay_multi). Only walker 0
    writes KERNELS / STATE (OPESmetad.cpp:767-801). Returns
      "kernels": KERNELS rows [time, centres..., sigmas..., height, logweight] in PLUMED's order (round by round,
                 walker 0 first, as added by addKernel);
      "colvar": [rows per walker] [time, cv..., bias, rct, zed, neff, nker];
      "state": the STATE file at the last step (as opes_replay)."""
    import shutil as _sh
    os.makedirs(workdir, exist_ok=True)
    nw = len(cvs_per_walker)
    steps = list(steps)
    if steps != [k * stride for k in range(len(steps))]:
        raise ValueError(f"samples must be at 0, {stride}, 2*{stride}, ...; got {steps[:4]}...")
    line = _opes_line(bias, cv_names, steps[-1]) + " WALKERS_MPI"
    comps = ",".join(f"{bias.name}.{c}" for c in ("bias", "rct", "zed", "neff", "nker"))
    for r, cv in enumerate(cvs_per_walker):
        with open(os.path.join(workdir, f"cv.{r}.dat"), "w") as fh:
            fh.write("#! FIELDS time " + " ".join(cv_names) + "\n")
            for n, per in zip(cv_names, periods):
                if per > 0:
                    fh.write(f"#! SET min_{n} -pi\n#! SET max_{n} pi\n")
            for t, row in zip(times, cv):
                fh.write(f"{t:.17g} " + " ".join(f"{v:.17g}" for v in row) + "\n")
        lines = [f"{n}: READ FILE=cv.{r}.dat VALUES={n} IGNORE_TIME IGNORE_FORCES" for n in cv_names]
        lines += [line, f"PRINT ARG={','.join(cv_names)},{comps} FILE=COLVAR FMT=%25.17g"]
        with open(os.path.join(workdir, f"plumed.{r}.dat"), "w") as fh:
            fh.write("\n".join(lines) + "\n")
    for f in ["KERNELS", "STATE"] + [f"COLVAR.{r}" for r in range(nw)]:
        if os.path.exists(os.path.join(workdir, f)):
            os.remove(os.path.join(workdir, f))
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(plumed_root, "lib")
        + (os.pathsep + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""),
             PLUMED_NUM_THREADS="1")
    cmd = [_sh.which("mpirun") or "mpirun", "--oversubscribe", "-np", str(nw),
           os.path.join(plumed_root, "bin", "plumed"), "driver", "--multi", str(nw), "--noatoms", "--plumed", "plumed.dat",
           "--trajectory-stride", str(stride), "--timestep", repr(float(timestep_ps))]
    r = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True)
    with open(os.path.join(workdir, "driver.log"), "w") as fh:
        fh.write(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"mpirun plumed driver rc={r.returncode}, see {workdir}/driver.log")
    d = len(cv_names)
    kernels = np.atleast_2d(np.loadtxt(os.path.join(workdir, "KERNELS"), comments="#"))
    cols = [np.atleast_2d(np.loadtxt(os.path.join(workdir, f"COLVAR.{r}"), comments="#")) for r in range(nw)]
    return {"kernels": kernels, "colvar": cols, "state": _read_opes_state(os.path.join(workdir, "STATE"), d)}
