"""Reference bias energies in numpy float64 (PLUMED RESTRAINT / UPPER_WALLS / LOWER_WALLS semantics, see
om_sampling.spec.bias)."""
from __future__ import annotations

from ..cv.reference import periodic_diff


def energy(biases, cv_values: dict, periods: dict, params: dict | None = None) -> float:
    """Total bias energy. params: {global name: value} overriding the specs' kappa/at (current Context values)."""
    params = params or {}
    e = 0.0
    for b in biases:
        p = b.parameters
        for i, cv in enumerate(b.cvs):
            k = params.get(b.global_name("kappa", cv), p["kappa"][i])
            at = params.get(b.global_name("at", cv), p["at"][i])
            d = periodic_diff(cv_values[cv], at, periods[cv])
            if b.kind == "harmonic":
                e += 0.5 * k * d * d
            elif b.kind == "upper_wall":
                u = (d + p["offset"][i]) / p["eps"][i]
                e += k * u ** p["exp"][i] if u > 0 else 0.0
            else:
                lw = (d - p["offset"][i]) / p["eps"][i]
                e += k * (-lw) ** p["exp"][i] if lw < 0 else 0.0
    return float(e)
