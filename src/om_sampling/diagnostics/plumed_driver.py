"""Offline numerical oracle: run `plumed driver` on frames for the same CV/bias specs (v0.3 §8; no openmm-plumed).

Translation: groups -> COM (mass) / CENTER (geometric) virtual atoms; distance/angle/torsion -> DISTANCE/ANGLE/TORSION;
combine -> COMBINE ... PERIODIC=NO; harmonic -> RESTRAINT; walls -> UPPER_WALLS / LOWER_WALLS; pbc=False -> NOPBC.
metad -> METAD with GRID_*, replayed on a CV time series with READ (`metad_replay`, v0.3 §8 hill-history replay).
Atom indices are 0-based in specs and 1-based in PLUMED. Units: nm, kJ/mol (PLUMED defaults).
Frames are written to xyz with 12 decimals and read back, so callers can feed both programs identical coordinates.
"""
from __future__ import annotations

import os
import subprocess

import numpy as np

from ..spec.bias import STATIC_KINDS

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PLUMED_ROOT = os.path.join(ROOT, "plumed4dev")


def plumed_input(cvs, biases, params: dict | None = None, use_pbc: bool = True) -> str:
    params = params or {}
    lines, labels = [], {}

    def ref(entry, center, pbc):
        if isinstance(entry, int):
            return str(entry + 1)
        key = (entry, center, pbc)
        if key not in labels:
            labels[key] = f"va{len(labels)}"
            act = "COM" if center == "mass" else "CENTER"
            lines.append(f"{labels[key]}: {act} ATOMS={','.join(str(a + 1) for a in entry)}{'' if pbc else ' NOPBC'}")
        return labels[key]

    for cv in cvs:
        if cv.kind == "combine":
            p = cv.parameters
            fmt = lambda xs: ",".join(repr(float(x)) for x in xs)
            lines.append(f"{cv.name}: COMBINE ARG={','.join(p['args'])} COEFFICIENTS={fmt(p['coefficients'])} "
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
        line = f"{b.name}: {line} ARG={','.join(b.cvs)} AT={fmt(at)} KAPPA={fmt(k)}"
        if b.kind != "harmonic":
            line += f" EXP={fmt(p['exp'])} EPS={fmt(p['eps'])} OFFSET={fmt(p['offset'])}"
        lines.append(line)
    args = [c.name for c in cvs] + [f"{b.name}.bias" for b in biases]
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
               params: dict | None = None, use_pbc: bool = True, plumed_root: str = PLUMED_ROOT) -> dict:
    """Returns {"frames": re-read frames, "cv": (nf, n_cv), "bias": (nf,) total bias, "forces": (nf, N, 3)}."""
    os.makedirs(workdir, exist_ok=True)
    frames = write_xyz(os.path.join(workdir, "frames.xyz"), frames, box if use_pbc else None)
    with open(os.path.join(workdir, "masses.mc"), "w") as fh:
        fh.write("#! FIELDS index mass charge\n")
        for i, m in enumerate(masses):
            fh.write(f"{i} {float(m):.10f} 0.0\n")
    with open(os.path.join(workdir, "plumed.dat"), "w") as fh:
        fh.write(plumed_input(cvs, biases, params, use_pbc))
    for f in ("COLVAR", "forces.dat"):
        if os.path.exists(os.path.join(workdir, f)):
            os.remove(os.path.join(workdir, f))
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(plumed_root, "lib"))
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
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(plumed_root, "lib"))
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
        if "biasfactor" in p:
            line += f" BIASFACTOR={p['biasfactor']!r} TEMP={p['temperature']!r}"
        lines += [line, f"PRINT ARG={','.join(cv_names)},{bias.name}.bias FILE=COLVAR FMT=%25.17g"]
        with open(os.path.join(workdir, f"plumed.{r}.dat"), "w") as fh:
            fh.write("\n".join(lines) + "\n")
    for f in ["HILLS"] + [f"COLVAR.{r}" for r in range(nw)]:
        if os.path.exists(os.path.join(workdir, f)):
            os.remove(os.path.join(workdir, f))
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(plumed_root, "lib"))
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
