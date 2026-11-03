"""Check the analytic dihedral gradient used in the CUDA kernel against central finite differences (numpy float64).
phi = atan2(|b1| b0.(b1 x b2), (b0 x b1).(b1 x b2)), b0 = p1-p0, b1 = p2-p1, b2 = p3-p2 (= cv/reference.py, CVSet)."""
import numpy as np


def phi(p):
    b0, b1, b2 = p[1] - p[0], p[2] - p[1], p[3] - p[2]
    n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
    return np.arctan2(np.linalg.norm(b1) * np.dot(b0, n2), np.dot(n1, n2))


def grad(p):
    # Blondel & Karplus 1996 with F = p0-p1, G = p1-p2, H = p3-p2, A = F x G, B = H x G
    F, G, H = p[0] - p[1], p[1] - p[2], p[3] - p[2]
    A, B = np.cross(F, G), np.cross(H, G)
    A2, B2, Gn = A @ A, B @ B, np.linalg.norm(G)
    g0 = -Gn / A2 * A
    g3 = Gn / B2 * B
    fg, hg = F @ G, H @ G
    g1 = Gn / A2 * A + fg / (A2 * Gn) * A - hg / (B2 * Gn) * B
    g2 = -Gn / B2 * B - fg / (A2 * Gn) * A + hg / (B2 * Gn) * B
    return np.array([g0, g1, g2, g3])


rng = np.random.default_rng(0)
worst = 0.0
for _ in range(200):
    p = rng.normal(size=(4, 3))
    g = grad(p)
    h = 1e-6
    fd = np.zeros((4, 3))
    for a in range(4):
        for d in range(3):
            pp, pm = p.copy(), p.copy()
            pp[a, d] += h
            pm[a, d] -= h
            fd[a, d] = (np.remainder(phi(pp) - phi(pm) + np.pi, 2 * np.pi) - np.pi) / (2 * h)
    worst = max(worst, np.abs(g - fd).max() / max(1.0, np.abs(fd).max()))
print(f"200 random dihedrals: max |analytic - FD| / max(1, |FD|) = {worst:.2e} (central FD, h = 1e-6)")
