"""The B-V6 v2 test surface (2026-11-04; chosen in candidates2.py): a curved double well rotated by 30 degrees,
  U(x, y) = B ((u/a)^2 - 1)^2 + 0.5 k (v - c u^2)^2 + 0.5 kz z^2,  u = cos t x + sin t y,  v = -sin t x + cos t y,
B 10 kJ/mol, a 0.7 nm, k 100 kJ/mol/nm^2, c 0.4 /nm, t 30 deg, kz 60. Non-separable in (x, y); with CVs = the
particle's x, y, F(x, y) = U(x, y) + C exactly (z separable). Minima at u = +-a on the valley v = c u^2; the barrier
along the valley is B at u = 0."""
import math

import numpy as np

B, A, K, C, THETA, KZ = 10.0, 0.7, 100.0, 0.4, math.radians(30.0), 60.0
CT, ST = math.cos(THETA), math.sin(THETA)



def energy_xy(x, y):
    u, v = CT * x + ST * y, -ST * x + CT * y
    return B * ((u / A) ** 2 - 1) ** 2 + 0.5 * K * (v - C * u * u) ** 2


def gradient_xy(x, y):
    u, v = CT * x + ST * y, -ST * x + CT * y
    du = 4 * B * u / A ** 2 * ((u / A) ** 2 - 1) + K * (v - C * u * u) * (-2 * C * u)
    dv = K * (v - C * u * u)
    return CT * du - ST * dv, ST * du + CT * dv


def expression():
    return (f"{B!r}*((u/{A!r})^2-1)^2 + 0.5*{K!r}*(v-{C!r}*u^2)^2 + 0.5*{KZ!r}*z^2; "
            f"u = {CT!r}*x + {ST!r}*y; v = {-ST!r}*x + {CT!r}*y")


def create_system(mass=1.0):
    import openmm as mm
    system = mm.System()
    system.addParticle(float(mass))
    f = mm.CustomExternalForce(expression())
    f.addParticle(0, [])
    system.addForce(f)
    return system


def grid(w=0.06, umax=12.0, kt=0.0083144621 * 300.0):
    """The box containing U <= umax + 3 kT, rounded out to whole bins of width w (as candidates.evaluate)."""
    xs = np.linspace(-3, 3, 1201)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    m = energy_xy(X, Y) <= umax + 3 * kt
    lo = [math.floor(X[m].min() / w) * w, math.floor(Y[m].min() / w) * w]
    hi = [math.ceil(X[m].max() / w) * w, math.ceil(Y[m].max() / w) * w]
    n = [int(round((h - l) / w)) for l, h in zip(lo, hi)]
    r = lambda v: round(v, 9)
    return (r(lo[0]), r(hi[0]), n[0]), (r(lo[1]), r(hi[1]), n[1])
