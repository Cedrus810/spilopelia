"""ost_spline2d_mt (multithreaded, same arithmetic) vs ost_spline2d (OpenMM SplineFitter::create2DSpline): bitwise
(uint64 view, so -0.0 vs 0.0 counts as different) on random tables, periodic and natural, uniform and non-uniform axes,
several shapes and thread counts; then wall time (median of 20) per thread count."""
import ctypes, math, sys, time
import numpy as np
lib = ctypes.CDLL(sys.argv[1])
D = ctypes.POINTER(ctypes.c_double)
lib.ost_spline2d.argtypes = [ctypes.c_int, ctypes.c_int, D, D, D, ctypes.c_int, D]
lib.ost_spline2d_mt.argtypes = [ctypes.c_int, ctypes.c_int, D, D, D, ctypes.c_int, D, ctypes.c_int]
p = lambda a: a.ctypes.data_as(D)
rng = np.random.default_rng(20261105)

def case(nx, ny, periodic, uniform):
    if uniform:
        x, y = np.linspace(-math.pi, math.pi, nx), np.linspace(-math.pi, math.pi, ny)
    else:
        x, y = np.cumsum(rng.random(nx) + 0.1), np.cumsum(rng.random(ny) + 0.1)
    v = rng.standard_normal((ny, nx)) * 10 ** rng.uniform(-3, 3)
    v[rng.random((ny, nx)) < 0.05] = 0.0          # exact zeros (signed-zero paths)
    if periodic:
        v[:, -1], v[-1, :] = v[:, 0], v[0, :]
    return x, y, np.ascontiguousarray(v.reshape(-1))

def ref(nx, ny, x, y, v, per):
    out = np.zeros(16 * (nx - 1) * (ny - 1)); assert lib.ost_spline2d(nx, ny, p(x), p(y), p(v), per, p(out)) == 0; return out

def mt(nx, ny, x, y, v, per, nt):
    out = np.full(16 * (nx - 1) * (ny - 1), np.nan); assert lib.ost_spline2d_mt(nx, ny, p(x), p(y), p(v), per, p(out), nt) == 0; return out

n_cases = n_cmp = 0
for nx, ny in [(3, 3), (4, 7), (21, 13), (61, 51), (101, 101), (211, 111), (2, 5)]:
    for per in (0, 1):
        if per and (nx < 3 or ny < 3):
            continue
        for uniform in (True, False):
            for rep in range(3):
                x, y, v = case(nx, ny, per, uniform)
                r = ref(nx, ny, x, y, v, per)
                for nt in (1, 2, 3, 8, 32):
                    m = mt(nx, ny, x, y, v, per, nt)
                    if not np.array_equal(r.view(np.uint64), m.view(np.uint64)):
                        k = np.flatnonzero(r.view(np.uint64) != m.view(np.uint64))
                        raise SystemExit(f"MISMATCH {nx}x{ny} per={per} uniform={uniform} nt={nt}: {k.size} coeffs, e.g. {r[k[0]]!r} vs {m[k[0]]!r}")
                    n_cmp += 1
                n_cases += 1
print(f"bitwise: {n_cases} tables x 5 thread counts = {n_cmp} comparisons, all identical (uint64 view)")
# bad input: periodic ends differ -> OpenMM throws -> -2
x, y, v = case(5, 5, 1, True); v[0] += 1.0
out = np.zeros(16 * 16)
print("periodic ends differ ->", lib.ost_spline2d_mt(5, 5, p(x), p(y), p(v), 1, p(out), 4))
for nx, ny in [(101, 101), (211, 111)]:
    x, y, v = case(nx, ny, 1, True)
    ts = []
    for _ in range(20):
        t = time.perf_counter(); ref(nx, ny, x, y, v, 1); ts.append(time.perf_counter() - t)
    line = f"{nx}x{ny} periodic: OpenMM create2DSpline {1e3*np.median(ts):.2f} ms"
    for nt in (1, 2, 4, 8, 16):
        ts = []
        for _ in range(20):
            t = time.perf_counter(); mt(nx, ny, x, y, v, 1, nt); ts.append(time.perf_counter() - t)
        line += f" | mt{nt} {1e3*np.median(ts):.2f}"
    print(line)
