"""Reference semantics of the CVs in numpy float64 (written independently of backends/torch; used by tests and as the
definition that every backend must reproduce). Conventions: see om_sampling.spec.cv."""
from __future__ import annotations

import math

import numpy as np

from ..spec.cv import DERIVED_KINDS, MODEL_KINDS, TERMINAL_KINDS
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
    from .protein import ss_references

    p = cv.parameters
    alpha = cv.kind == "alpharmsd"
    refs = ss_references(cv.kind)               # parabetarmsd: two, the lower RMSD counts (PLUMED LOWEST)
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
        vals = []
        for ref in refs:
            if p["type"] == "drmsd":
                dref = np.linalg.norm(ref[:, None] - ref[None, :], axis=-1)
                pairs = [(i, j) for i in range(30) for j in range(i + 1, 30) if dref[i, j] > p["bondlength"]]
                r = np.array([np.linalg.norm(x[j] - x[i]) for i, j in pairs])
                vals.append(float(np.sqrt(((r - np.array([dref[i, j] for i, j in pairs])) ** 2).mean())))
            else:
                vals.append(float(np.sqrt(msd(x, ref, ones, ones, p["type"]))))
        val = min(vals)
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
        if cv.kind in DERIVED_KINDS or cv.kind in TERMINAL_KINDS:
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
        if cv.kind in ("alpharmsd", "antibetarmsd", "parabetarmsd"):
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
        if cv.kind == "gyration_shape":               # PLUMED GYRATION types (spec/cv.py), eigvalsh here
            x = positions[list(cv.atoms)].astype(np.float64)
            if pbc:
                x = make_whole(x, box)
            w = np.ones(len(x)) if cv.parameters.get("center", "geometric") == "geometric" \
                else np.array([masses[i] for i in cv.atoms], dtype=np.float64)
            d = x - (w[:, None] * x).sum(0) / w.sum()
            T = np.einsum("i,ij,ik->jk", w, d, d) / w.sum()
            l0, l1, l2 = np.sort(np.linalg.eigvalsh(T))[::-1]
            t = cv.parameters["type"]
            tr = l0 + l1 + l2
            out[cv.name] = float({"trace": 2 * w.sum() * tr, "kappa2": 1 - 3 * (l0 * l1 + l1 * l2 + l0 * l2) / tr ** 2,
                                  "asphericity": math.sqrt(max(l0 - 0.5 * (l1 + l2), 0.0)),
                                  "acylindricity": math.sqrt(max(l1 - l2, 0.0)), "gtpc_1": math.sqrt(l0),
                                  "gtpc_2": math.sqrt(max(l1, 0.0)), "gtpc_3": math.sqrt(max(l2, 0.0)),
                                  "gyration_1": math.sqrt(l1 + l2), "gyration_2": math.sqrt(l0 + l2),
                                  "gyration_3": math.sqrt(l0 + l1)}[t])
            continue
        if cv.kind == "puckering":                    # PLUMED PUCKERING (spec/cv.py)
            x = positions[list(cv.atoms)].astype(np.float64)
            if pbc:
                x = make_whole(x, box)
            out[cv.name] = float(pucker_values(x)[cv.parameters["component"]])
            continue
        if cv.kind == "alphabeta":                    # PLUMED ALPHABETA (spec/cv.py)
            v = (lambda a, b: mic(positions[b] - positions[a], box)) if pbc else (lambda a, b: positions[b] - positions[a])
            val = 0.0
            for t, ref, cf in zip(cv.atoms, cv.parameters["reference"], cv.parameters["coefficient"]):
                b0, b1, b2 = v(t[0], t[1]), v(t[1], t[2]), v(t[2], t[3])
                n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
                phi = np.arctan2(np.linalg.norm(b1) * np.dot(b0, n2), np.dot(n1, n2))
                val += cf * (0.5 + 0.5 * math.cos(phi - ref))
            out[cv.name] = float(val)
            continue
        if cv.kind == "dihcor":                       # PLUMED DIHCOR (spec/cv.py)
            v = (lambda a, b: mic(positions[b] - positions[a], box)) if pbc else (lambda a, b: positions[b] - positions[a])

            def tors(a):
                b0, b1, b2 = v(a[0], a[1]), v(a[1], a[2]), v(a[2], a[3])
                n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
                return np.arctan2(np.linalg.norm(b1) * np.dot(b0, n2), np.dot(n1, n2))
            out[cv.name] = float(sum(0.5 * (1 + math.cos(tors(t[:4]) - tors(t[4:]))) for t in cv.atoms))
            continue
        if cv.kind == "point_distance":               # spec/cv.py point_distance
            pnt = point(cv.atoms[0], positions, box, masses, cv.parameters.get("center", "mass"), pbc)
            d = pnt - np.asarray(cv.parameters["point"])
            d = mic(d, box) if pbc else d
            comp = cv.parameters["component"]
            out[cv.name] = float(np.linalg.norm(d) if comp == "norm" else d["xyz".index(comp)])
            continue
        if cv.kind in ("cavity_volume", "pocket_water", "graph_heat_trace", "graph_fiedler", "piv", "site_match", "sprint", "water_wire", "ligand_pose"):
            from .reference_blocks import value
            out[cv.name] = value(cv, positions, box, mic if pbc else (lambda d, _: d))
            continue
        if cv.kind == "bridge2":                      # spec/cv.py bridge2: the plain sum over ordered pairs k != l
            p = cv.parameters
            A, B, K = cv.atoms

            def qs(i, j, on, off):
                if i == j:
                    return 0.0
                d = positions[j] - positions[i]
                d = mic(d, box) if pbc else d
                t = min(max((float(np.dot(d, d)) - on * on) / (off * off - on * on), 0.0), 1.0)
                return 1.0 - t ** 3 * (10.0 - 15.0 * t + 6.0 * t * t)
            uk = [sum(qs(a, k, p["r_on"], p["r_off"]) for a in A) for k in K]
            vk = [sum(qs(b, k, p["r_on"], p["r_off"]) for b in B) for k in K]
            out[cv.name] = float(sum(uk[i] * qs(K[i], K[j], p["rw_on"], p["rw_off"]) * vk[j]
                                     for i in range(len(K)) if uk[i] > 0 for j in range(len(K)) if i != j and vk[j] > 0))
            continue
        if cv.kind == "bridge":                       # PLUMED BRIDGE (spec/cv.py)
            p = cv.parameters
            A, B, K = cv.atoms

            def sw(i, j, r0):
                if i == j:
                    return 0.0
                d = positions[j] - positions[i]
                r = float(np.linalg.norm(mic(d, box) if pbc else d))
                return 1.0 / (1.0 + (r / r0) ** p["nn"])
            out[cv.name] = float(sum(sw(a, k, p["r0_a"]) * sw(k, b, p["r0_b"]) for a in A for b in B for k in K))
            continue
        if cv.kind == "cylinder_count":               # spec/cv.py cylinder_count
            p = cv.parameters
            cen = p.get("center", "mass")
            a = point(cv.atoms[0], positions, box, masses, cen, pbc)
            b = point(cv.atoms[1], positions, box, masses, cen, pbc)
            ax = mic(b - a, box) if pbc else b - a
            L = float(np.linalg.norm(ax))
            u = ax / L
            sig = lambda t: 1.0 / (1.0 + math.exp(-t))          # noqa: E731
            n = 0.0
            for s_ in cv.atoms[2]:
                d = positions[s_] - a
                d = mic(d, box) if pbc else d
                z = float(d @ u)
                rho = float(np.linalg.norm(d - z * u))
                w = p["width"]
                n += sig((p["radius"] - rho) / w) * sig(z / w) * sig((L - z) / w)
            out[cv.name] = n
            continue
        if cv.kind == "hbond_count":                  # spec/cv.py hbond_count
            p = cv.parameters
            vv = (lambda a, b: mic(positions[b] - positions[a], box)) if pbc else (lambda a, b: positions[b] - positions[a])
            n = 0.0
            for d_, h_ in cv.atoms[0]:
                for a_ in cv.atoms[1]:
                    if a_ == d_ or a_ == h_:
                        continue
                    r_ha, r_hd = vv(h_, a_), vv(h_, d_)
                    r = float(np.linalg.norm(r_ha))
                    th = float(np.arctan2(np.linalg.norm(np.cross(r_hd, r_ha)), np.dot(r_hd, r_ha)))
                    n += 1.0 / (1.0 + (r / p["r0"]) ** p["nn"]) / (1.0 + math.exp(-(th - p["theta0"]) / p["width"]))
            out[cv.name] = n
            continue
        if cv.kind == "contactmap_dist":              # PLUMED CONTACTMAP CMDIST (spec/cv.py)
            p = cv.parameters
            val = 0.0
            for (a, b), ref, w in zip(cv.atoms, p["reference"], p["weights"]):
                d = positions[b] - positions[a]
                r = float(np.linalg.norm(mic(d, box) if pbc else d))
                val += w * (1.0 / (1.0 + (r / p["r0"]) ** p["nn"]) - ref) ** 2
            out[cv.name] = val
            continue
        if cv.kind == "min_distance":                 # spec/cv.py min_distance: PLUMED's formulas, direct sums
            b, ty = cv.parameters["beta"], cv.parameters["type"]
            rs = np.array([np.linalg.norm(mic(positions[j] - positions[i], box) if pbc else positions[j] - positions[i])
                           for i in cv.atoms[0] for j in cv.atoms[1]])
            if ty == "min":
                z = b / rs
                out[cv.name] = float(b / (z.max() + np.log(np.exp(z - z.max()).sum())))
            elif ty == "alt_min":
                out[cv.name] = float(-np.log(np.exp(-b * rs).sum()) / b)
            else:
                out[cv.name] = float(rs.max() + b * np.log(np.exp((rs - rs.max()) / b).sum()))
            continue
        if cv.kind == "pca_projection":               # spec/cv.py pca_projection: Kabsch by SVD (independent of
            x = positions[list(cv.atoms)]             # the torch quaternion route)
            if pbc and len(x) > 1:
                x = make_whole(x, box)
            ref = np.asarray(cv.parameters["reference"], dtype=np.float64)
            ref = ref - ref.mean(0)
            xc = x - x.mean(0)
            u, _, vt = np.linalg.svd(xc.T @ ref)
            dd = np.sign(np.linalg.det(vt.T @ u.T))
            rot = vt.T @ np.diag([1.0, 1.0, dd]) @ u.T          # rot x_c,a ~ ref_a
            out[cv.name] = float(((xc @ rot.T - ref) * np.asarray(cv.parameters["vector"])).sum())
            continue
        if cv.kind == "native_q":                     # spec/cv.py native_q
            p = cv.parameters
            q = 0.0
            for (a, b), r0 in zip(cv.atoms, p["reference"]):
                d = positions[b] - positions[a]
                r = float(np.linalg.norm(mic(d, box) if pbc else d))
                q += 1.0 / (1.0 + math.exp(p["beta"] * (r - p["lambda"] * r0)))
            out[cv.name] = q / len(cv.atoms)
            continue
        if cv.kind == "cell":                         # PLUMED VOLUME / CELL (spec/cv.py)
            if box is None:
                raise ValueError(f"CV {cv.name}: cell needs a box")
            bx = np.asarray(box, dtype=np.float64)
            comp = cv.parameters["component"]
            out[cv.name] = float(bx[0, 0] * bx[1, 1] * bx[2, 2] if comp == "volume" else
                                 {"ax": bx[0, 0], "by": bx[1, 1], "cz": bx[2, 2], "bx": bx[1, 0], "cx": bx[2, 0],
                                  "cy": bx[2, 1]}[comp])
            continue
        if cv.kind == "dhenergy":                     # PLUMED DHENERGY (spec/cv.py)
            from .selection import dh_constants, dh_pairs
            C, k = dh_constants(cv)
            q = cv.parameters["charges"]
            e = 0.0
            for a, b, i, j in dh_pairs(cv):
                d = positions[b] - positions[a]
                r = float(np.linalg.norm(mic(d, box) if pbc else d))
                e += C * q[i] * q[j] * math.exp(-k * r) / r
            out[cv.name] = e
            continue
        if cv.kind == "dipole":                       # PLUMED DIPOLE (spec/cv.py): neutralized charges, made whole
            x = positions[list(cv.atoms)].astype(np.float64)
            if pbc:
                x = make_whole(x, box)
            q = np.asarray(cv.parameters["charges"], dtype=np.float64)
            mu = ((q - q.mean())[:, None] * x).sum(0)
            comp = cv.parameters["component"]
            out[cv.name] = float(np.linalg.norm(mu) if comp == "norm" else mu["xyz".index(comp)])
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
        elif cv.kind == "vector_angle":              # TODOLIST 1215 H25
            r1, r2 = v(P[0], P[1]), v(P[2], P[3])
            out[cv.name] = float(np.arctan2(np.linalg.norm(np.cross(r1, r2)), np.dot(r1, r2)))
        elif cv.kind == "plane_angle":               # TODOLIST 1215 H68
            n1 = np.cross(v(P[0], P[1]), v(P[0], P[2]))
            n2 = np.cross(v(P[3], P[4]), v(P[3], P[5]))
            ang = float(np.arctan2(np.linalg.norm(np.cross(n1, n2)), np.dot(n1, n2)))
            out[cv.name] = min(ang, math.pi - ang) if cv.parameters["component"] == "acute" else ang
        elif cv.kind == "plane_distance":            # TODOLIST 1215 H40
            n = np.cross(v(P[0], P[1]), v(P[0], P[2]))
            val = float(v(P[0], P[3]) @ (n / np.linalg.norm(n)))
            out[cv.name] = abs(val) if cv.parameters["component"] == "abs" else val
        elif cv.kind == "displacement":              # TODOLIST 1215 H3
            out[cv.name] = float(v(P[0], P[1])["xyz".index(cv.parameters["component"])])
        elif cv.kind == "axis_projection":
            u, w = v(P[0], P[1]), v(P[0], P[2])
            un = u / np.linalg.norm(u)
            proj = float(w @ un)
            out[cv.name] = proj if cv.parameters["component"] == "proj" else float(np.linalg.norm(w - proj * un))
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
    for cv in cvs:                                      # model CVs (TODOLIST 1215 H2): terminal, last
        if cv.kind in MODEL_KINDS:
            out[cv.name] = model_value(cv, [out[a] for a in cv.parameters["args"]])
        elif cv.kind == "custom":                       # H132: the parsed tree with Python's math
            from ..spec.expression import evaluate as expr_value
            p = cv.parameters
            out[cv.name] = expr_value(p["func"], p["var"], [out[a] for a in p["args"]])
    return {c.name: out[c.name] for c in cvs}


def model_value(cv, args) -> float:
    """model CV on the host: the same TorchScript module, on the CPU, in the CV's dtype."""
    import torch
    from ..backends.torch.model_cv import load_model
    p = cv.parameters
    x = torch.tensor(np.asarray(args, dtype=np.float64), dtype=torch.float64 if p["dtype"] == "float64" else torch.float32)
    with torch.no_grad():
        return float(load_model(p["file"])(x).reshape(-1)[p["output"]])


def _tors(b0, b1, b2) -> float:
    n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
    return float(np.arctan2(np.linalg.norm(b1) * np.dot(b0, n2), np.dot(n1, n2)))


def pucker_values(x: np.ndarray) -> dict:
    """All PLUMED PUCKERING components of a whole ring x (5 or 6, 3) (spec/cv.py puckering)."""
    if len(x) == 5:
        v1 = _tors(x[2] - x[1], x[3] - x[2], x[4] - x[3])
        v3 = _tors(x[4] - x[3], x[0] - x[4], x[1] - x[0])
        zx = (v1 + v3) / (2 * math.cos(4 * math.pi / 5))
        zy = (v1 - v3) / (2 * math.sin(4 * math.pi / 5))
        return {"Zx": zx, "Zy": zy, "phs": math.atan2(zy, zx), "amp": math.hypot(zx, zy)}
    R = x - x.mean(0)
    j = np.arange(6)
    Rp = (R * np.sin(2 * math.pi * j / 6)[:, None]).sum(0)
    Rpp = (R * np.cos(2 * math.pi * j / 6)[:, None]).sum(0)
    n = np.cross(Rp, Rpp)
    z = R @ (n / np.linalg.norm(n))
    A = float((z * np.sin(4 * math.pi * j / 6)).sum())
    B = float((z * np.cos(4 * math.pi * j / 6)).sum())
    C = float((z * (-1.0) ** j).sum())
    return {"qx": -A / math.sqrt(3), "qy": B / math.sqrt(3), "qz": C / math.sqrt(6), "phi": math.atan2(-A, B),
            "theta": math.atan2(math.sqrt(2 * (A * A + B * B)), C), "amplitude": math.sqrt((2 * (A * A + B * B) + C * C) / 6)}
