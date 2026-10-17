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


def evaluate(cvs, positions, box, masses, use_pbc: bool = True) -> dict:
    """{name: value} for resolved CVSpecs. use_pbc=False: System not periodic, pbc flags ignored."""
    positions = np.asarray(positions, dtype=np.float64)
    box = None if box is None else np.asarray(box, dtype=np.float64)
    out = {}
    for cv in cvs:
        if cv.kind == "combine":
            continue
        pbc = use_pbc and cv.pbc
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
