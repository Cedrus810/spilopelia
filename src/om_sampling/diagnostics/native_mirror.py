"""The same CV/bias config as native OpenMM forces: one CustomCVForce whose CVs are CustomBond/Angle/TorsionForce
(single atoms) or CustomCentroidBondForce (groups), with the same global parameter names as PathABias.

Uses: the float32 noise scale for mixed-precision checks (native mixed vs native double, v0.3 §11) and the T_native
performance baseline (v0.3 §12). Limitation: OpenMM computes group centers from the stored positions without unwrapping,
so groups must lie within one molecule (CUDA keeps molecules whole); cross-molecule groups are not mirrored.
Precision: in CUDA double precision its forces differ from `plumed driver` by up to ~3e-7 kJ/mol/nm on ala2 (TorchForce:
<= 9.3e-9), consistent with inner-CV forces quantized at 2^-32 and multiplied by dV/ds (not further verified;
experiments/2026-10-15_phase1/diag_native_double.log). Do not use it as a double-precision reference.
"""
from __future__ import annotations

import math

import openmm as mm

from ..cv.pairs import pair_indices

TWO_PI = repr(2 * math.pi)
PI = repr(math.pi)


def _num(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else repr(float(x))


def _wrap(expr: str, period: float) -> str:
    if period <= 0:
        return f"({expr})"
    return f"(({expr}) - {TWO_PI}*floor((({expr}) + {PI})/{TWO_PI}))" if period == 2 * math.pi else \
        f"(({expr}) - {period!r}*floor((({expr}) + {period / 2!r})/{period!r}))"


def native_force(cvs, biases, masses, use_pbc: bool = True) -> mm.CustomCVForce:
    terms, defs = [], []
    cv_forces = {}
    for cv in cvs:
        if cv.kind == "cvpath":
            raise NotImplementedError(f"CV {cv.name}: native_mirror has no cvpath (no CustomCVForce expression yet)")
        if cv.kind in ("combine", "trig"):
            continue
        pbc = use_pbc and cv.pbc
        if cv.kind in ("coordination", "contacts"):
            p = cv.parameters
            expr = f"w/(1+(r/{p['r0']!r})^{p['nn']})"
            if "cutoff" in p:
                start2, end2 = p["cutoff_start"]**2, p["cutoff"]**2
                expr += f"*(1-t)^3*(1+3*t+6*t^2);t=min(1,max(0,(r*r-{start2!r})/{end2-start2!r}))"
            f = mm.CustomBondForce(expr)
            f.addPerBondParameter("w")
            for i, (a, b) in enumerate(pair_indices(cv)):
                f.addBond(a, b, [p["weights"][i] if cv.kind == "contacts" else 1.0])
        elif all(isinstance(e, int) for e in cv.atoms):
            if cv.kind == "distance":
                f = mm.CustomBondForce("r"); f.addBond(*cv.atoms, [])
            elif cv.kind == "angle":
                f = mm.CustomAngleForce("theta"); f.addAngle(*cv.atoms, [])
            else:
                f = mm.CustomTorsionForce("theta"); f.addTorsion(*cv.atoms, [])
        else:
            n = len(cv.atoms)
            fn = {"distance": "distance", "angle": "angle", "torsion": "dihedral"}[cv.kind]
            f = mm.CustomCentroidBondForce(n, f"{fn}({','.join(f'g{i + 1}' for i in range(n))})")
            for e in cv.atoms:
                g = list(e) if isinstance(e, tuple) else [e]
                w = [1.0] * len(g) if cv.parameters.get("center", "mass") == "geometric" else [float(masses[a]) for a in g]
                f.addGroup(g, w)
            f.addBond(list(range(n)), [])
        f.setUsesPeriodicBoundaryConditions(pbc)
        cv_forces[cv.name] = f
    period = {c.name: c.period for c in cvs}
    for cv in cvs:
        if cv.kind == "combine":
            p = cv.parameters
            parts = [f"{_num(c)}*{_wrap(f'{a} - {_num(o)}', period[a])}^{_num(n)}"
                     for a, c, o, n in zip(p["args"], p["coefficients"], p["offsets"], p["powers"])]
            defs.append(f"{cv.name} = {' + '.join(parts)}")
        elif cv.kind == "trig":
            p = cv.parameters
            defs.append(f"{cv.name} = {_num(p['coefficient'])}*{p['function']}({_num(p['multiplier'])}*"
                        f"{_wrap(p['args'][0] + ' - ' + _num(p['offset']), period[p['args'][0]])})")
    globals_ = {}
    for b in biases:
        for i, cv in enumerate(b.cvs):
            k, at = b.global_name("kappa", cv), b.global_name("at", cv)
            globals_.update({k: b.parameters["kappa"][i], at: b.parameters["at"][i]})
            d = _wrap(f"{cv} - {at}", period[cv])
            if b.kind == "harmonic":
                terms.append(f"0.5*{k}*{d}^2")
            else:
                exp, eps, off = (b.parameters[x][i] for x in ("exp", "eps", "offset"))
                u = f"(({d} + {_num(off)})/{_num(eps)})" if b.kind == "upper_wall" else f"(({_num(off)} - {d})/{_num(eps)})"
                terms.append(f"{k}*step({u})*abs({u})^{_num(exp)}")
    expr = " + ".join(terms) if terms else "0"
    if defs:
        expr += "; " + "; ".join(reversed(defs))
    force = mm.CustomCVForce(expr)
    for name, f in cv_forces.items():
        force.addCollectiveVariable(name, f)
    for g, v in globals_.items():
        force.addGlobalParameter(g, v)
    return force
