"""Reference bias energies in numpy float64 (PLUMED RESTRAINT / UPPER_WALLS / LOWER_WALLS semantics, see
om_sampling.spec.bias)."""
from __future__ import annotations

import math

from ..cv.reference import periodic_diff


def external_grid(b, periods: dict) -> dict:
    """The external bias's grid (spec/bias.py external): {"values" (n_0[, n_1]) float64, "lo", "dx", "n", "periodic"}
    per axis; checks the shape and that a periodic axis spans its period."""
    import numpy as np
    p = b.parameters
    v = np.load(p["file"]) if "file" in p else np.asarray(p["values"], dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if v.ndim != len(b.cvs) or min(v.shape) < 2 or not np.isfinite(v).all():
        raise ValueError(f"bias {b.name}: the grid must be a finite {len(b.cvs)}-D array with >= 2 nodes per axis, "
                         f"got shape {v.shape}")
    lo, dx, per = [], [], []
    for i, cv in enumerate(b.cvs):
        a, z, P, n = p["grid_min"][i], p["grid_max"][i], float(periods[cv]), v.shape[i]
        if P > 0:
            if abs((z - a) - P) > 1e-9 * P:
                raise ValueError(f"bias {b.name}: periodic CV {cv} needs a grid spanning its period {P}, got [{a}, {z}]")
            dx.append(P / n)
        else:
            dx.append((z - a) / (n - 1))
        lo.append(a)
        per.append(P > 0)
    return {"values": v, "lo": lo, "dx": dx, "n": list(v.shape), "periodic": per}


def _cr_weights(t: float):
    return (0.5 * (-t + 2 * t * t - t ** 3), 0.5 * (2 - 5 * t * t + 3 * t ** 3), 0.5 * (t + 4 * t * t - 3 * t ** 3),
            0.5 * (-t * t + t ** 3))


def external_value(g: dict, x) -> float:
    """Catmull-Rom (tensor product) value of the grid at CV values x (spec/bias.py external)."""
    import numpy as np
    axes = []
    for k, xv in enumerate(x):
        n = g["n"][k]
        u = (float(xv) - g["lo"][k]) / g["dx"][k]
        if g["periodic"][k]:
            i = math.floor(u)
            t = u - i
            idx = [(i + o) % n for o in (-1, 0, 1, 2)]
        else:
            u = min(max(u, 0.0), n - 1.0)
            i = min(int(math.floor(u)), n - 2)
            t = u - i
            idx = [min(max(i + o, 0), n - 1) for o in (-1, 0, 1, 2)]
        axes.append((idx, _cr_weights(t)))
    v = g["values"]
    if len(axes) == 1:
        (ia, wa), = axes
        return float(sum(w * v[i] for i, w in zip(ia, wa)))
    (ia, wa), (ib, wb) = axes
    return float(sum(w1 * w2 * v[i, j] for i, w1 in zip(ia, wa) for j, w2 in zip(ib, wb)))


def energy(biases, cv_values: dict, periods: dict, params: dict | None = None) -> float:
    """Total bias energy. params: {global name: value} overriding the specs' kappa/at (current Context values)."""
    params = params or {}
    e = 0.0
    for b in biases:
        p = b.parameters
        if b.kind == "abmd":                           # spec/bias.py abmd (rhomin from params, default 1e30)
            for i, cv in enumerate(b.cvs):
                k = params.get(b.global_name("kappa", cv), p["kappa"][i])
                at = params.get(b.global_name("at", cv), p["at"][i])
                rm = params.get(b.global_name("rhomin", cv), b.global_parameters()[b.global_name("rhomin", cv)])
                rho = periodic_diff(cv_values[cv], at, periods[cv]) ** 2
                e += 0.5 * k * (rho - rm) ** 2 if rho > rm else 0.0
            continue
        if b.kind == "external":                       # spec/bias.py external: kappa * V(s)
            k = params.get(b.global_name("kappa", b.cvs[0]), p["kappa"])
            e += k * external_value(external_grid(b, periods), [cv_values[cv] for cv in b.cvs])
            continue
        if b.kind == "funnel":                         # spec/bias.py funnel: cvs (z, r)
            k = params.get(b.global_name("kappa", b.cvs[1]), p["kappa"])
            z, r = cv_values[b.cvs[0]], cv_values[b.cvs[1]]
            R = p["r_cyl"] + max(p["z_cc"] - z, 0.0) * math.tan(p["alpha"])
            e += 0.5 * k * (r - R) ** 2 if r > R else 0.0
            continue
        for i, cv in enumerate(b.cvs):
            k = params.get(b.global_name("kappa", cv), p["kappa"][i])
            at = params.get(b.global_name("at", cv), p["at"][i])
            d = periodic_diff(cv_values[cv], at, periods[cv])
            if b.kind == "harmonic":
                e += 0.5 * k * d * d
            elif b.kind == "linear":
                e += k * d
            elif b.kind == "flat_bottom":
                ex = abs(d) - p["width"][i]
                e += 0.5 * k * ex * ex if ex > 0 else 0.0
            elif b.kind == "upper_wall":
                u = (d + p["offset"][i]) / p["eps"][i]
                e += k * u ** p["exp"][i] if u > 0 else 0.0
            else:
                lw = (d - p["offset"][i]) / p["eps"][i]
                e += k * (-lw) ** p["exp"][i] if lw < 0 else 0.0
    return float(e)
