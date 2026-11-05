"""M2 / K2 (a) probe 2 (2026-11-05): with build/molink/libost_spline_host.so (OpenMM's SplineFitter):
  1. 1D: the cubic-spline formula with y and y'' vs SplineFitter::evaluateSpline (natural, periodic);
  2. 3D: which coefficient order matches SplineFitter::evaluate3DSpline;
  3. OpenMM CUDA (double / mixed) CustomCVForce tables (Continuous1D/2D/3DFunction, CVs = a particle's x, y, z) vs the
     host evaluation of the same coefficients, inside the range and, for periodic tables, outside it (wrapping).
"""
import ctypes as C
import itertools
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
lib = C.CDLL(os.path.join(ROOT, "build", "molink", "libost_spline_host.so"))
D = C.POINTER(C.c_double)
lib.ost_spline1d_eval.restype = lib.ost_spline2d_eval.restype = lib.ost_spline3d_eval.restype = C.c_double
I, Dd = C.c_int, C.c_double
lib.ost_spline1d_eval.argtypes = [I, D, D, D, Dd]
lib.ost_spline2d_eval.argtypes = [I, I, D, D, D, D, Dd, Dd]
lib.ost_spline3d_eval.argtypes = [I, I, I, D, D, D, D, D, Dd, Dd, Dd]
p = lambda a: np.ascontiguousarray(a, dtype=np.float64).ctypes.data_as(D)


def coeff1(x, y, per):
    d = np.zeros(len(x))
    assert lib.ost_spline1d(len(x), p(x), p(y), int(per), p(d)) == 0
    return d


def f1(x, y, d, t):
    i = min(max(int(np.searchsorted(x, t, side="right")) - 1, 0), len(x) - 2)
    h = x[i + 1] - x[i]
    a, b = (x[i + 1] - t) / h, (t - x[i]) / h
    return a * y[i] + b * y[i + 1] + ((a ** 3 - a) * d[i] + (b ** 3 - b) * d[i + 1]) * h * h / 6


def coeff3(x, y, z, v, per):
    c = np.zeros((len(x) - 1) * (len(y) - 1) * (len(z) - 1) * 64)
    assert lib.ost_spline3d(len(x), len(y), len(z), p(x), p(y), p(z), p(v), int(per), p(c)) == 0
    return c


def f3(x, y, z, c, u, v, w, order):
    idx = [min(max(int(np.searchsorted(g, q, side="right")) - 1, 0), len(g) - 2) for g, q in ((x, u), (y, v), (z, w))]
    t = [(q - g[i]) / (g[i + 1] - g[i]) for g, q, i in zip((x, y, z), (u, v, w), idx)]
    cell = idx[0] + (len(x) - 1) * (idx[1] + (len(y) - 1) * idx[2])
    cc = c[64 * cell:64 * cell + 64]
    f = 0.0
    for a, b, k in itertools.product(range(4), repeat=3):
        coef = cc[order(a, b, k)]
        f += coef * t[0] ** a * t[1] ** b * t[2] ** k
    return f


rng = np.random.default_rng(1)
print("1D:")
for per in (0, 1):
    x = np.linspace(-1, 2, 11)
    y = np.sin(2 * x) + 0.2 * x
    if per:
        y[-1] = y[0]
    d = coeff1(x, y, per)
    ts = rng.uniform(-1, 2, 2000)
    err = max(abs(f1(x, y, d, t) - lib.ost_spline1d_eval(len(x), p(x), p(y), p(d), t)) for t in ts)
    print(f"  {'periodic' if per else 'natural'}: formula vs evaluateSpline max {err:.2e}")
print("3D:")
orders = {"a+4b+16k": lambda a, b, k: a + 4 * b + 16 * k, "16a+4b+k": lambda a, b, k: 16 * a + 4 * b + k}
for per in (0, 1):
    x, y, z = np.linspace(0, 1, 5), np.linspace(-1, 1, 6), np.linspace(0.5, 2, 4)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    V = np.sin(2 * X) * np.cos(Y) + 0.3 * Z * X
    if per:
        V[-1], V[:, -1], V[:, :, -1] = V[0], V[:, 0], V[:, :, 0]
    v = V.flatten(order="F")
    c = coeff3(x, y, z, v, per)
    pts = rng.uniform([0, -1, 0.5], [1, 1, 2], (500, 3))
    ref = np.array([lib.ost_spline3d_eval(5, 6, 4, p(x), p(y), p(z), p(v), p(c), *q) for q in pts])
    for name, o in orders.items():
        err = max(abs(f3(x, y, z, c, *q, o) - r) for q, r in zip(pts, ref))
        print(f"  {'periodic' if per else 'natural'} order {name}: max |candidate - evaluate3DSpline| {err:.2e}")

# 3. OpenMM CUDA tables vs host evaluation
import openmm as mm
import openmm.unit as u


def cuda_energies(dim, values, lims, shape, per, pts, prec):
    s = mm.System()
    s.addParticle(1.0)
    names = "xyz"[:dim]
    cv = mm.CustomCVForce(f"tab({', '.join('c' + n for n in names)})")
    for n in names:
        e = mm.CustomExternalForce(n)
        e.addParticle(0, [])
        cv.addCollectiveVariable("c" + n, e)
    vals = list(values)
    if dim == 1:
        fn = mm.Continuous1DFunction(vals, *lims, per)
    elif dim == 2:
        fn = mm.Continuous2DFunction(*shape, vals, *lims, per)
    else:
        fn = mm.Continuous3DFunction(*shape, vals, *lims, per)
    cv.addTabulatedFunction("tab", fn)
    s.addForce(cv)
    ctx = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": prec})
    out = []
    for q in pts:
        pos = [0.0, 0.0, 0.0]
        pos[:dim] = q
        ctx.setPositions([mm.Vec3(*pos)])
        out.append(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
    return np.array(out)


print("OpenMM CUDA tables vs host evaluation of SplineFitter coefficients:")
for per in (False, True):
    # 1D
    x = np.linspace(-1, 2, 21)
    y = np.sin(2 * x) + 0.2 * x
    if per:
        y[-1] = y[0]
    d = coeff1(x, y, per)
    pts = rng.uniform(-1, 2, (300, 1)) if not per else rng.uniform(-4, 5, (300, 1))
    wrap = lambda t: -1 + np.mod(t + 1, 3.0) if per else t
    ref = np.array([f1(x, y, d, wrap(q[0])) for q in pts])
    for prec in ("double", "mixed"):
        e = cuda_energies(1, y, (-1, 2), None, per, pts, prec)
        print(f"  1D {'periodic' if per else 'natural'} {prec}: max |CUDA - host| {np.abs(e - ref).max():.2e} "
              f"(|f| <= {np.abs(ref).max():.2f}{', arguments outside the range, wrapped' if per else ''})")
    # 2D
    gx, gy = np.linspace(-1, 1, 13), np.linspace(0, 2, 9)
    GX, GY = np.meshgrid(gx, gy, indexing="ij")
    V = np.sin(3 * GX) * np.cos(2 * GY) + 0.3 * GX * GY
    if per:
        V[-1], V[:, -1] = V[0], V[:, 0]
    v = V.flatten(order="F")
    c = np.zeros((len(gx) - 1) * (len(gy) - 1) * 16)
    assert lib.ost_spline2d(len(gx), len(gy), p(gx), p(gy), p(v), int(per), p(c)) == 0
    pts = rng.uniform([-1, 0], [1, 2], (300, 2)) if not per else rng.uniform([-3, -2], [3, 4], (300, 2))
    w2 = (lambda q: (-1 + np.mod(q[0] + 1, 2.0), np.mod(q[1], 2.0))) if per else (lambda q: q)
    ref = np.array([lib.ost_spline2d_eval(len(gx), len(gy), p(gx), p(gy), p(v), p(c), *w2(q)) for q in pts])
    for prec in ("double", "mixed"):
        e = cuda_energies(2, v, (-1, 1, 0, 2), (len(gx), len(gy)), per, pts, prec)
        print(f"  2D {'periodic' if per else 'natural'} {prec}: max |CUDA - host| {np.abs(e - ref).max():.2e} "
              f"(|f| <= {np.abs(ref).max():.2f})")
