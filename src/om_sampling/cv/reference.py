"""Reference semantics of the CVs in numpy float64 (written independently of backends/torch; used by tests and as the
definition that every backend must reproduce). Conventions: see om_sampling.spec.cv."""
from __future__ import annotations

import numpy as np


def mic(d: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Minimum image for OpenMM reduced (triclinic) box vectors (rows a, b, c); d has shape (..., 3)."""
    d = np.array(d, dtype=np.float64)
    for k in (2, 1, 0):
        d = d - np.floor(d[..., k:k + 1] / box[k, k] + 0.5) * box[k]
    return d


def point(entry, positions, box, masses, center: str, pbc: bool) -> np.ndarray:
    if isinstance(entry, int):
        return positions[entry].astype(np.float64)
    idx = list(entry)
    x = positions[idx].astype(np.float64)
    if pbc:
        x = x[0] + mic(x - x[0], box)
    w = np.ones(len(idx)) if center == "geometric" else np.array([masses[i] for i in idx], dtype=np.float64)
    return (w[:, None] * x).sum(0) / w.sum()


def periodic_diff(a, b, period: float):
    """a - b, wrapped into [-period/2, period/2) if period > 0."""
    d = a - b
    if period > 0:
        d = np.remainder(d + period / 2, period) - period / 2
    return d


def make_whole(x: np.ndarray, box) -> np.ndarray:
    """PLUMED ActionAtomistic::makeWhole: chain the atoms in the given order, x[i+1] <- x[i] + pbc(x[i+1] - x[i])."""
    y = np.array(x, dtype=np.float64)
    for i in range(1, len(y)):
        y[i] = y[i - 1] + mic(y[i] - y[i - 1], box)
    return y


def _norm_w(w) -> np.ndarray:
    """PLUMED RMSD::setAlign / setDisplace: weights normalised to sum 1; uniform if the sum is <= epsilon."""
    w = np.asarray(w, dtype=np.float64)
    return w / w.sum() if w.sum() > np.finfo(np.float64).eps else np.full(len(w), 1.0 / len(w))


def msd(x, ref, align, displace, kind: str) -> float:
    """Mean squared displacement of x from ref (PLUMED RMSD semantics, docs/rmsd_path.md), written independently of
    PLUMED's quaternion route: the optimal rotation is the weighted Kabsch solution from an SVD."""
    wa, wd = _norm_w(align), _norm_w(displace)
    x, ref = np.asarray(x, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    X = x - wa @ x
    Y = ref - wa @ ref
    if kind == "optimal":
        M = (wa[:, None] * Y).T @ X                    # sum_i w'_i y_i x_i^T; maximise tr(R M) over rotations
        U, _, Vt = np.linalg.svd(M)
        D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ D @ U.T
        Y = Y @ R.T
    d = X - Y
    return float(wd @ (d * d).sum(1))


def path_sz(x, frames, align, displace, lam: float) -> tuple:
    """PLUMED PATHMSD: (s, z) from the OPTIMAL MSDs to frames 1..N."""
    d = np.array([msd(x, f, a, w, "optimal") for f, a, w in zip(frames, align, displace)])
    e = np.exp(-lam * (d - d.min()))
    return float((np.arange(1, len(d) + 1) * e).sum() / e.sum()), float(-np.log(e.sum()) / lam + d.min())


def evaluate(cvs, positions, box, masses, use_pbc: bool = True) -> dict:
    """{name: value} for resolved CVSpecs. use_pbc=False: System not periodic, pbc flags ignored."""
    positions = np.asarray(positions, dtype=np.float64)
    box = None if box is None else np.asarray(box, dtype=np.float64)
    out = {}
    for cv in cvs:
        if cv.kind == "combine":
            continue
        pbc = use_pbc and cv.pbc
        if cv.kind in ("coordination", "contacts"):
            if cv.kind == "coordination":
                a, b = (e if isinstance(e, tuple) else (e,) for e in cv.atoms)
                pairs = sorted({(min(i, j), max(i, j)) for i in a for j in b if i != j})
                weights = [1.0] * len(pairs)
            else:
                pairs, weights = cv.atoms, cv.parameters["weights"]
            value, p = 0.0, cv.parameters
            for (i, j), w in zip(pairs, weights):
                d = positions[j] - positions[i]
                r = np.linalg.norm(mic(d, box) if pbc else d)
                if "cutoff" in p and r >= p["cutoff"]:
                    continue
                sw = 1.0 / (1.0 + (r / p["r0"]) ** p["nn"])
                if "cutoff" in p and r > p["cutoff_start"]:
                    t = (r*r - p["cutoff_start"]**2) / (p["cutoff"]**2 - p["cutoff_start"]**2)
                    sw *= 1 - 10*t**3 + 15*t**4 - 6*t**5
                value += w * sw
            out[cv.name] = float(value)
            continue
        if cv.kind in ("rmsd", "pathmsd"):
            p = cv.parameters
            x = positions[list(cv.atoms)]
            if pbc:
                x = make_whole(x, box)
            if cv.kind == "rmsd":
                m = msd(x, p["reference"], p["align"], p["displace"], p["type"])
                out[cv.name] = m if p["squared"] else float(np.sqrt(m))
            else:
                sv, zv = path_sz(x, p["frames"], p["align"], p["displace"], p["lambda"])
                out[cv.name] = sv if p["component"] == "s" else zv
            continue
        P = [point(e, positions, box, masses, cv.parameters.get("center", "mass"), pbc) for e in cv.atoms]
        v = (lambda a, b: mic(b - a, box)) if pbc else (lambda a, b: b - a)
        if cv.kind == "distance":
            out[cv.name] = float(np.linalg.norm(v(P[0], P[1])))
        elif cv.kind == "angle":
            r1, r2 = v(P[1], P[0]), v(P[1], P[2])
            out[cv.name] = float(np.arctan2(np.linalg.norm(np.cross(r1, r2)), np.dot(r1, r2)))
        elif cv.kind == "torsion":
            b0, b1, b2 = v(P[0], P[1]), v(P[1], P[2]), v(P[2], P[3])
            n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
            out[cv.name] = float(np.arctan2(np.linalg.norm(b1) * np.dot(b0, n2), np.dot(n1, n2)))
    period = {c.name: c.period for c in cvs}
    for cv in cvs:
        if cv.kind == "combine":
            p = cv.parameters
            out[cv.name] = float(sum(c * periodic_diff(out[a], o, period[a]) ** n
                                     for a, c, o, n in zip(p["args"], p["coefficients"], p["offsets"], p["powers"])))
    return {c.name: out[c.name] for c in cvs}
