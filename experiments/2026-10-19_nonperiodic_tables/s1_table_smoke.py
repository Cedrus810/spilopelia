"""S1 (docs/design_nonperiodic_tables.md §6): what OpenMM 8.5.2 non-periodic Continuous{1,2}DFunction tables really do.

Questions (design §3.2, unverified header claims):
  Q1 node values are reproduced;
  Q2 1D interpolation = natural cubic spline (independent: scipy CubicSpline(bc_type="natural"));
  Q3 outside [min, max]: value and force (header: "assumed to be zero");
  Q4 clamped argument table(min(max(s, a), b)): value = V(clamp(s)), force = V'(s) inside, 0 outside;
  Q5 2D non-periodic: on node lines y = y_j the bicubic reduces to the 1D natural spline in x of that row
     (cubic Hermite with the natural-spline node derivatives is the spline itself); outside zero; clamp works.

Setup: one particle, no PBC, CV s = x via CustomExternalForce("x") inside CustomCVForce (the path B structure with a
trivial CV instead of TorchForce, so torch is not imported). Reports raw errors; float32 / float64 scale noted.
Run: python s1_table_smoke.py  (openmm_dev; writes s1_results.json next to this file)
"""
import json
import sys
from pathlib import Path

import numpy as np
import openmm as mm
from scipy.interpolate import CubicSpline

OUT = Path(__file__).resolve().parent
A, B, N = -0.7, 1.3, 12                       # grid [A, B], N + 1 nodes (PLUMED non-periodic layout)
rng = np.random.default_rng(20261019)
XN = np.linspace(A, B, N + 1)
VAL = 3.0 * np.sin(2.1 * XN) + 0.5 * XN ** 2 + rng.normal(0, 0.2, N + 1)   # kJ/mol, arbitrary smooth-ish


def make_context(expr, table, platform, precision, ndim):
    system = mm.System()
    system.addParticle(1.0)
    cv = mm.CustomCVForce(expr)
    for name in ["x", "y"][:ndim]:
        ext = mm.CustomExternalForce(name)
        ext.addParticle(0, [])
        cv.addCollectiveVariable("s" + name, ext)
    cv.addTabulatedFunction("tab", table)
    system.addForce(cv)
    integ = mm.VerletIntegrator(0.001)
    plat = mm.Platform.getPlatformByName(platform)
    props = {"Precision": precision} if platform == "CUDA" else {}
    return mm.Context(system, integ, plat, props)


def evaluate(ctx, pts):
    e, f = [], []
    for p in pts:
        ctx.setPositions([mm.Vec3(float(p[0]), float(p[1]) if len(p) > 1 else 0.0, 0.0)])
        st = ctx.getState(getEnergy=True, getForces=True)
        e.append(st.getPotentialEnergy()._value)
        fr = st.getForces(asNumpy=True)._value[0]
        f.append(fr[: len(p)])
    return np.array(e), np.array(f)


def run_1d(platform, precision):
    spl = CubicSpline(XN, VAL, bc_type="natural")
    xs_in = np.concatenate([XN, rng.uniform(A, B, 200), A + np.array([1e-3, 1e-2, 0.05]), B - np.array([1e-3, 1e-2, 0.05])])
    xs_out = np.array([A - 0.3, A - 1e-3, B + 1e-3, B + 0.3])
    res = {}
    # plain table
    ctx = make_context("tab(sx)", mm.Continuous1DFunction(list(VAL), A, B, False), platform, precision, 1)
    e, f = evaluate(ctx, xs_in[:, None])
    res["Q1_node_value_maxabs"] = float(np.max(np.abs(e[: N + 1] - VAL)))
    res["Q2_value_vs_natural_maxabs"] = float(np.max(np.abs(e - spl(xs_in))))
    res["Q2_force_vs_natural_maxabs"] = float(np.max(np.abs(f[:, 0] + spl(xs_in, 1))))
    # a not-a-knot spline as a negative control: Q2 must distinguish natural from another boundary condition
    nak = CubicSpline(XN, VAL, bc_type="not-a-knot")
    res["Q2_neg_value_vs_notaknot_maxabs"] = float(np.max(np.abs(e - nak(xs_in))))
    eo, fo = evaluate(ctx, xs_out[:, None])
    res["Q3_outside_x"] = xs_out.tolist()
    res["Q3_outside_energy"] = eo.tolist()
    res["Q3_outside_force"] = fo[:, 0].tolist()
    res["Q3_boundary_values_V(A),V(B)"] = [float(VAL[0]), float(VAL[-1])]
    del ctx
    # clamped argument
    ctx = make_context(f"tab(min(max(sx, {A!r}), {B!r}))", mm.Continuous1DFunction(list(VAL), A, B, False),
                       platform, precision, 1)
    xs = np.concatenate([xs_in, xs_out])
    e, f = evaluate(ctx, xs[:, None])
    xc = np.clip(xs, A, B)
    dref = np.where((xs > A) & (xs < B), spl(xc, 1), 0.0)
    res["Q4_clamp_value_maxabs"] = float(np.max(np.abs(e - spl(xc))))
    # exactly at A or B the min/max tie may take either one-sided derivative (the force is discontinuous there);
    # compare everywhere else, and record the tie separately
    tie = (xs == A) | (xs == B)
    res["Q4_clamp_force_maxabs_excl_ends"] = float(np.max(np.abs(f[~tie, 0] + dref[~tie])))
    res["Q4_clamp_force_at_A,B"] = [float(f[xs == A, 0][0]), float(f[xs == B, 0][0])]
    res["Q4_minus_dV_at_A,B"] = [float(-spl(A, 1)), float(-spl(B, 1))]
    eo, fo = evaluate(ctx, xs_out[:, None])
    res["Q4_clamp_outside_energy"] = eo.tolist()
    res["Q4_clamp_outside_force"] = fo[:, 0].tolist()
    del ctx
    return res


def run_2d(platform, precision):
    ay, by, ny = -1.0, 0.5, 9
    yn = np.linspace(ay, by, ny + 1)
    V2 = (np.sin(1.7 * XN)[:, None] * np.cos(2.3 * yn)[None, :] + 0.3 * XN[:, None] * yn[None, :]
          + rng.normal(0, 0.05, (N + 1, ny + 1)))                 # V2[i, j] = V(x_i, y_j)
    flat = list(V2.T.ravel())                                      # OpenMM: x fastest
    res = {}
    ctx = make_context("tab(sx, sy)", mm.Continuous2DFunction(N + 1, ny + 1, flat, A, B, ay, by, False),
                       platform, precision, 2)
    # Q1 nodes
    nodes = np.array([(XN[i], yn[j]) for j in range(ny + 1) for i in range(N + 1)])
    e, _ = evaluate(ctx, nodes)
    res["Q1_node_value_maxabs"] = float(np.max(np.abs(e - V2.T.ravel())))
    # Q5 along node rows y = y_j: equals the 1D natural spline of that row, value and dV/dx
    errs_v, errs_f = [], []
    xs = rng.uniform(A, B, 40)
    for j in [0, 3, ny]:
        spl = CubicSpline(XN, V2[:, j], bc_type="natural")
        pts = np.stack([xs, np.full_like(xs, yn[j])], axis=1)
        e, f = evaluate(ctx, pts)
        errs_v.append(np.max(np.abs(e - spl(xs))))
        errs_f.append(np.max(np.abs(f[:, 0] + spl(xs, 1))))
    res["Q5_row_value_vs_natural_maxabs"] = float(max(errs_v))
    res["Q5_row_dVdx_vs_natural_maxabs"] = float(max(errs_f))
    out_pts = np.array([[A - 0.2, 0.0], [B + 0.2, 0.0], [0.3, ay - 0.2], [0.3, by + 0.2], [B + 0.01, by + 0.01]])
    eo, fo = evaluate(ctx, out_pts)
    res["Q3_outside_points"] = out_pts.tolist()
    res["Q3_outside_energy"] = eo.tolist()
    res["Q3_outside_force"] = fo.tolist()
    del ctx
    ctx = make_context(f"tab(min(max(sx, {A!r}), {B!r}), min(max(sy, {ay!r}), {by!r}))",
                       mm.Continuous2DFunction(N + 1, ny + 1, flat, A, B, ay, by, False), platform, precision, 2)
    pts = np.array([[A - 0.2, yn[3]], [B + 0.2, yn[3]]])
    e, f = evaluate(ctx, pts)
    res["Q4_clamp_outside_energy"] = e.tolist()
    res["Q4_clamp_outside_expected_V(A,y3),V(B,y3)"] = [float(V2[0, 3]), float(V2[-1, 3])]
    res["Q4_clamp_outside_force"] = f.tolist()
    del ctx
    return res


def main():
    cases = [("Reference", "double"), ("CUDA", "double"), ("CUDA", "mixed")]
    out = {"openmm": mm.__version__, "grid_1d": [A, B, N], "cases": {}}
    for plat, prec in cases:
        key = f"{plat}-{prec}"
        out["cases"][key] = {"1d": run_1d(plat, prec), "2d": run_2d(plat, prec)}
        print(key, json.dumps(out["cases"][key], indent=1))
        sys.stdout.flush()
    (OUT / "s1_results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
