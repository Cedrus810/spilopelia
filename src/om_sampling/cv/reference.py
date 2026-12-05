"""Reference semantics of the CVs in numpy float64 (written independently of backends/torch; used by tests and as the
definition that every backend must reproduce). Conventions: see om_sampling.spec.cv."""
from __future__ import annotations

import math

import numpy as np

from ..spec.cv import DERIVED_KINDS
from .selection import combine_order, cvpath_value, derived_rows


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
    if pbc:                             # contract §1 (user 2026-11-15 "A"): PLUMED's chaining in the given order
        x = make_whole(x, box)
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


def pair_switch(r2, r0: float, nn: int, start: float, end: float):
    """Contract §1.1 switch on squared distances: 1 / (1 + (r/r0)^nn) times the quintic taper (start < end)."""
    r2 = np.asarray(r2, dtype=np.float64)
    sw = 1.0 / (1.0 + (r2 / r0 ** 2) ** (nn // 2))
    t = np.clip((r2 - start ** 2) / (end ** 2 - start ** 2), 0.0, 1.0)
    return sw * (1.0 - t) ** 3 * (1.0 + 3.0 * t + 6.0 * t * t)


def steinhardt_vectors(cv, positions, box, pbc: bool):
    """Per centre atom: (q~(i) as a complex (2l+1)-vector, m = -l..l; n_i) of a q4 / q6 / local_q* CV (contract §1.5).
    Independent of the module / TorchScript route: scipy.special.sph_harm_y (Condon-Shortley phase, orthonormal)."""
    from scipy.special import sph_harm_y
    groups = cv.atoms
    A, B = list(groups[0]), list(groups[-1])
    p = cv.parameters
    l = int(cv.kind[-1])
    qs, ns = [], []
    for i in A:
        js = [j for j in B if j != i]
        d = positions[js].astype(np.float64) - positions[i].astype(np.float64)
        if pbc:
            d = mic(d, box)
        r2 = (d * d).sum(1)
        sig = pair_switch(r2, p["r0"], p["nn"], p["cutoff_start"], p["cutoff"])
        keep = sig > 0
        d, sig = d[keep], sig[keep]
        r = np.sqrt((d * d).sum(1))
        theta = np.arccos(np.clip(d[:, 2] / r, -1.0, 1.0))
        phi = np.arctan2(d[:, 1], d[:, 0])
        qs.append(np.array([(sig * sph_harm_y(l, m, theta, phi)).sum() for m in range(-l, l + 1)]))
        ns.append(float(sig.sum()))
    return np.array(qs).reshape(len(A), 2 * l + 1), np.array(ns)


def steinhardt_atoms(cv, positions, box, pbc: bool):
    """Per centre atom: (|q~(i)|, n_i) of a q4 / q6 CV (contract §1.5)."""
    qs, ns = steinhardt_vectors(cv, positions, box, pbc)
    return np.sqrt((np.abs(qs) ** 2).sum(1)), ns


def local_q_value(cv, positions, box, pbc: bool) -> float:
    """local_q4 / local_q6 (docs/design_steinhardt.md §6, user decision S2 = (c)): sum_{i!=j} s'_ij Re<q~(i), q~(j)> /
    sum_{i!=j} s'_ij |q~(i)| |q~(j)| over centre pairs (by atom index), s' = the LOCAL switch; 0 if every weight is 0."""
    qs, _ = steinhardt_vectors(cv, positions, box, pbc)
    norms = np.sqrt((np.abs(qs) ** 2).sum(1))
    A = list(cv.atoms[0])
    p = cv.parameters
    x = positions[A].astype(np.float64)
    d = x[None, :, :] - x[:, None, :]                     # d[a, b] = x_b - x_a, ordered pairs a != b
    if pbc:
        d = mic(d, box)
    s = pair_switch((d * d).sum(-1), p["local_r0"], p["local_nn"], p["local_cutoff_start"], p["local_cutoff"])
    np.fill_diagonal(s, 0.0)
    num = float((s * np.real(qs.conj() @ qs.T)).sum())
    den = float((s * np.outer(norms, norms)).sum())
    return num / den if den > 0 else 0.0


def steinhardt_value(cv, positions, box, pbc: bool) -> float:
    """Q = sum_i |q~(i)| / sum_i n_i (user decision S1 = (b)); 0 if every centre is isolated."""
    norms, ns = steinhardt_atoms(cv, positions, box, pbc)
    return float(norms.sum() / ns.sum()) if ns.sum() > 0 else 0.0


def rational_switch(r, r0: float, d0: float, nn: int, mm: int):
    """PLUMED RATIONAL s(q) = (1 - q^nn)/(1 - q^mm), q = (r - d0)/r0, with the removable singularity at q = 1
    replaced by PLUMED's second-order series (tools/SwitchingFunction.cpp doRational)."""
    q = (np.asarray(r, dtype=np.float64) - d0) / r0
    x1 = q - 1.0
    pre_d = 0.5 * nn * (nn - mm) / mm
    pre_dd = (nn * (mm * mm - 3.0 * mm * (nn - 1.0) + nn * (-3.0 + 2.0 * nn))) / (6.0 * mm)
    series = nn / mm + x1 * (pre_d + 0.5 * x1 * pre_dd)
    closed = (1.0 - q ** nn) / (1.0 - q ** mm)
    return float(np.where(np.abs(x1) < 1e-6, series, closed))


def secondary_value(cv, positions, box, pbc: bool) -> float:
    """One alpharmsd / antibetarmsd CV (docs/cv_gyrate_position_secondary.md), written independently of
    backends/torch/secondary.py: the optimal rotation goes through msd()'s SVD route."""
    from .protein import ALPHA_REFERENCE_NM, ANTIBETA_REFERENCE_NM

    p = cv.parameters
    alpha = cv.kind == "alpharmsd"
    ref = ALPHA_REFERENCE_NM if alpha else ANTIBETA_REFERENCE_NM
    dref = np.linalg.norm(ref[:, None] - ref[None, :], axis=-1)
    pairs = [(i, j) for i in range(30) for j in range(i + 1, 30) if dref[i, j] > p["bondlength"]]
    ones = np.ones(30)
    value, cut2 = 0.0, p.get("strands_cutoff", 0.0) ** 2
    for seg in p["segments"]:
        x = positions[list(seg)].astype(np.float64)
        dca = x[21] - x[6]          # PLUMED CUTOFF_ATOMS=6,21, 0-based: the strands' central CAs
        if alpha:
            if pbc:
                x = make_whole(x, box)
        else:                       # always, unlike PLUMED (only with STRANDS_CUTOFF): backends/torch/secondary.py
            if pbc:                 # see backends/torch/secondary.py: the image needs pbc on (PLUMED always has a box)
                dca = mic(dca, box)
            x[15:] += x[6] + dca - x[21]
        if p["type"] == "drmsd":
            r = np.array([np.linalg.norm(x[j] - x[i]) for i, j in pairs])
            val = float(np.sqrt(((r - np.array([dref[i, j] for i, j in pairs])) ** 2).mean()))
        else:
            val = float(np.sqrt(msd(x, ref, ones, ones, p["type"])))
        if not alpha and cut2 > 0.0 and (dca * dca).sum() >= cut2:
            continue
        value += rational_switch(val, p["r_0"], p["d_0"], p["nn"], p["mm"])
    return value


def evaluate(cvs, positions, box, masses, use_pbc: bool = True) -> dict:
    """{name: value} for resolved CVSpecs. use_pbc=False: System not periodic, pbc flags ignored."""
    positions = np.asarray(positions, dtype=np.float64)
    box = None if box is None else np.asarray(box, dtype=np.float64)
    out = {}
    for cv in cvs:
        if cv.kind in DERIVED_KINDS:
            continue
        pbc = use_pbc and cv.pbc
        if cv.kind == "drmsd":                     # docs/design_drmsd.md: sqrt(mean (r - d0)^2)
            mean_sq = 0.0                          # not "msd": that name is this module's MSD function
            for (i, j), d0 in zip(cv.atoms, cv.parameters["reference"]):
                d = positions[j] - positions[i]
                r = np.linalg.norm(mic(d, box) if pbc else d)
                mean_sq += (r - d0) ** 2
            mean_sq /= len(cv.atoms)
            out[cv.name] = float(mean_sq if cv.parameters["squared"] else math.sqrt(mean_sq))
            continue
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
        if cv.kind in ("alpharmsd", "antibetarmsd"):
            out[cv.name] = secondary_value(cv, positions, box, pbc)
            continue
        if cv.kind in ("q4", "q6"):
            out[cv.name] = steinhardt_value(cv, positions, box, pbc)
        if cv.kind in ("local_q4", "local_q6"):
            out[cv.name] = local_q_value(cv, positions, box, pbc)
            continue
        if cv.kind == "hydration":
            solvent, solute = cv.atoms
            on2, off2 = cv.parameters["r_on"] ** 2, cv.parameters["r_off"] ** 2
            value = 0.0
            for i in solvent:
                d = positions[list(solute)] - positions[i]
                if pbc:
                    d = mic(d, box)
                t = np.clip(((d * d).sum(1) - on2) / (off2 - on2), 0.0, 1.0)
                switch = 1.0 - (10 * t**3 - 15 * t**4 + 6 * t**5)
                value += 1.0 - np.prod(1.0 - switch)
            out[cv.name] = float(value)
            continue
        if cv.kind == "gyrate":
            x = positions[list(cv.atoms)].astype(np.float64)
            if pbc:                     # contract §1: chaining (PLUMED GYRATION makeWhole)
                x = make_whole(x, box)
            w = np.ones(len(x)) if cv.parameters.get("center", "geometric") == "geometric" \
                else np.array([masses[i] for i in cv.atoms], dtype=np.float64)
            d = x - (w[:, None] * x).sum(0) / w.sum()
            out[cv.name] = float(np.sqrt((w * (d * d).sum(1)).sum() / w.sum()))
            continue
        if cv.kind == "position":
            p3 = point(cv.atoms[0], positions, box, masses,
                       cv.parameters.get("center", "mass"), pbc)
            if pbc:                       # PLUMED POSITION: minimum image against the origin
                p3 = mic(p3, box)
            out[cv.name] = float(p3["xyz".index(cv.parameters["component"])])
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
    for cv in combine_order(cvs):                       # nested combine: arguments first (docs/design_cvgraph.md S6)
        if cv.kind == "cvpath":
            out[cv.name] = cvpath_value(cv, [out[a] for a in cv.parameters["args"]],
                                        [period[a] for a in cv.parameters["args"]])[0]
            continue
        val = 0.0
        for a, c, o, n, fn in derived_rows(cv):          # combine rows (fn 0) / the trig row (fn 1 cos, 2 sin)
            d = periodic_diff(out[a], o, period[a])
            val += c * (d ** n if fn == 0 else (math.cos(n * d) if fn == 1 else math.sin(n * d)))
        out[cv.name] = float(val)
    return {c.name: out[c.name] for c in cvs}
