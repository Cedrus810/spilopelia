"""Numpy reference values of cavity_volume, pocket_water, graph_heat_trace, graph_fiedler, piv, site_match, sprint, water_wire and ligand_pose (spec/cv.py;
2026-12-22, plan 12-16 T143 / T144): plain loops over the definitions, eigen-decomposition for the graph kinds."""
import math

import numpy as np


def _s(r2: float, lo: float, hi: float) -> float:
    t = min(max((r2 - lo * lo) / (hi * hi - lo * lo), 0.0), 1.0)
    return 1.0 - t ** 3 * (10.0 - 15.0 * t + 6.0 * t * t)


def value(cv, x, box, mic) -> float:
    """mic(d, box) = minimum image of one vector, or the identity without pbc"""
    p = cv.parameters
    d2 = lambda a, b: float(np.sum(mic(b - a, box) ** 2))                                 # noqa: E731

    def centre(g):
        g = (g,) if isinstance(g, int) else g
        return x[g[0]] + np.mean([mic(x[a] - x[g[0]], box) for a in g], axis=0)
    if cv.kind == "piv":
        A, B = cv.atoms
        v = [_s(d2(x[i], x[j]), p["r_on"], p["r_off"]) for i, j in {(min(i, j), max(i, j)) for i in A for j in B if i != j}]
        return sorted(v)[-p["rank"]] if "rank" in p else float(sum(s ** p["power"] for s in v))
    if cv.kind in ("graph_heat_trace", "graph_fiedler"):
        c = [centre(g) for g in cv.atoms]
        n = len(c)
        A = np.array([[_s(d2(c[i], c[j]), p["r_on"], p["r_off"]) if i != j else 0.0 for j in range(n)] for i in range(n)])
        w = np.linalg.eigvalsh(np.diag(A.sum(1)) - A)
        return float(np.exp(-p["t"] * w).sum()) if cv.kind == "graph_heat_trace" else float(w[1])
    if cv.kind == "water_wire":                      # the sum over chains in plain (extended-precision) numbers, all waters
        a = centre(cv.atoms[0])
        ab = mic(centre(cv.atoms[1]) - a, box)
        w = [mic(x[j] - (a + 0.5 * ab), box) for j in cv.atoms[2]]

        def gone(v):
            t = min(max(float(v @ ab / (ab @ ab)), -0.5), 0.5)
            return _s(float(np.sum((v - t * ab) ** 2)), p["r_on"], p["r_off"])
        S = np.array([gone(v) for v in w], dtype=np.longdouble)

        def f(u, v):
            q = (np.linalg.norm(u - v) - p["r0"]) / p["smooth"]
            return np.exp(np.longdouble(-p["beta"] * (p["hop"] + p["smooth"] * float(np.logaddexp(0.0, q)))))
        T = np.array([[0.0 if i == j else S[j] * f(w[i], w[j]) for j in range(len(w))] for i in range(len(w))], dtype=np.longdouble)
        at = np.array([S[j] * f(-0.5 * ab, w[j]) for j in range(len(w))], dtype=np.longdouble)
        end = np.array([f(v, 0.5 * ab) for v in w], dtype=np.longdouble)
        z = f(-0.5 * ab, 0.5 * ab)
        for _ in range(p["max_links"] - 1):
            z = z + at @ end
            at = at @ T
        return float(-np.log(z) / p["beta"])
    if cv.kind == "ligand_pose":
        from .pose import local
        pts, lig = [centre(g) for g in cv.atoms[:3]], x[list(cv.atoms[3])]
        y, c = local(pts, lig, box, mic), p["component"]
        if c == "axial":
            return float(y[:, 0].mean())
        if c == "radial":
            return float(np.hypot(y[:, 1].mean(), y[:, 2].mean()))
        if c in ("cosine", "cosine2"):
            i, j = p["vector"]
            q = float((y[j] - y[i])[0] / np.linalg.norm(y[j] - y[i]))
            return q if c == "cosine" else q * q
        ref = np.array(p["reference"])
        m = np.array([np.mean(np.sum((y - ref[list(q)]) ** 2, axis=1)) for q in p.get("permutations", (range(len(y)),))])
        e = np.exp(-p["sharpness"] * (m - m.min()))
        m = float((e * m).sum() / e.sum())
        return m if c == "msd" else math.sqrt(m)
    if cv.kind == "sprint":
        c = [centre(g) for g in cv.atoms]
        n = len(c)
        A = np.array([[_s(d2(c[i], c[j]), p["r_on"], p["r_off"]) if i != j else 0.0 for j in range(n)] for i in range(n)])
        w, v = np.linalg.eigh(A)
        s = math.sqrt(n) * w[-1] * np.abs(v[:, -1])
        k = p.get("index", 1) - 1
        return float({"lambda": lambda: w[-1], "total": s.sum, "node": lambda: s[k], "rank": lambda: np.sort(s)[k]}[p["component"]]())
    if cv.kind == "site_match":                      # the convex problem of backends/torch/match.py by damped Newton on all atoms
        K = p["strength"] * np.array([[_s(d2(centre(g), x[j]), p["r_on"], p["r_off"]) for j in cv.atoms[-1]] for g in cv.atoms[:-1]])
        f = lambda u: float(np.sum(np.exp(u) - u) + np.log1p(np.exp(u) @ K).sum())        # noqa: E731
        u = np.zeros(len(K))
        for _ in range(200):
            a = np.exp(u)
            q = a[:, None] * K / (1.0 + a @ K)
            step = np.linalg.solve(np.diag(a + q.sum(1)) - q @ q.T, a - 1.0 + q.sum(1))
            h = min(1.0, 2.0 / max(np.abs(step).max(), 1e-300))
            while f(u - h * step) > f(u) + 1e-13 * abs(f(u)) and h > 1e-10:
                h *= 0.5
            u = u - h * step
            if np.abs(step).max() < 1e-15:
                break
        return float(len(K) - np.exp(u).sum())
    a, b, c = (centre(g) for g in cv.atoms[:3])
    e1 = mic(b - a, box)
    e1 = e1 / np.linalg.norm(e1)
    v = mic(c - a, box)
    e2 = v - v.dot(e1) * e1
    e2 = e2 / np.linalg.norm(e2)
    R = np.array([e1, e2, np.cross(e1, e2)])
    lo, hi = np.array(p["box_min"]), np.array(p["box_max"])
    n = [max(1, int(np.rint((hi[k] - lo[k]) / p["spacing"]))) for k in range(3)]
    h = (hi - lo) / n
    P = cv.atoms[3]
    W = cv.atoms[4] if cv.kind == "pocket_water" else ()
    r = p["radius"] if isinstance(p["radius"], tuple) else (p["radius"],) * len(P)
    tot = 0.0
    for i in range(n[0]):
        for j in range(n[1]):
            for k in range(n[2]):
                g = a + (lo + (np.array([i, j, k]) + 0.5) * h) @ R
                v = math.exp(-p["alpha"] * sum(_s(d2(g, x[q]), rq - p["smooth"], rq + p["smooth"]) for q, rq in zip(P, r)))
                if W:
                    v *= 1.0 - math.exp(-p["alpha"] * sum(_s(d2(g, x[q]), p["water_radius"] - p["smooth"],
                                                             p["water_radius"] + p["smooth"]) for q in W))
                tot += v
    return float(tot * np.prod(h))
