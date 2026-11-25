"""CPU check of the 0.8.12 qcp_q0 algorithm (same steps as the CUDA code, numpy float64) against numpy.linalg.eigh:
random RMSD key matrices from random structures (n = 20 atoms) and constructed near-degenerate lowest pairs (gap
ratio 1e-1 .. 1e-9). Reports, for the matrices that QCP accepts, the eigenvector error min |q -+ v_eigh| and the
accept / fallback split."""
import numpy as np


def det3(a, b, c, d, e, f, g, h, i):
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def qcp_q0(m):
    p1 = np.trace(m); p2 = float((m * m.T).sum()); M2 = m @ m; p3 = float(np.trace(M2 @ m))
    if not p2 > 0:
        return np.array([1.0, 0, 0, 0]), True
    det = (m[0, 0] * det3(*m[1:, [1, 2, 3]].ravel()) - m[0, 1] * det3(*m[1:, [0, 2, 3]].ravel())
           + m[0, 2] * det3(*m[1:, [0, 1, 3]].ravel()) - m[0, 3] * det3(*m[1:, [0, 1, 2]].ravel()))
    c3, c2, c1, c0 = -p1, 0.5 * (p1 * p1 - p2), -(p1 ** 3 - 3 * p1 * p2 + 2 * p3) / 6.0, det
    fro = np.sqrt(p2); lam = -fro - abs(p1)
    for _ in range(100):
        P = (((lam + c3) * lam + c2) * lam + c1) * lam + c0
        dP = ((4 * lam + 3 * c3) * lam + 2 * c2) * lam + c1
        if not dP != 0:
            break
        step = P / dP; nl = lam - step
        if nl == lam or abs(step) <= 1e-15 * fro:
            lam = nl; break
        lam = nl
    A = m - lam * np.eye(4)
    best, v = -1.0, None
    for k in range(4):
        rows = [r for r in range(4) if r != k]
        col = np.array([(-1) ** (k + i) * np.linalg.det(A[np.ix_(rows, [c for c in range(4) if c != i])]) for i in range(4)])
        n2 = float(col @ col)
        if n2 > best:
            best, v = n2, col
    if not best >= 1e-4 * p2 ** 3:
        return None, False
    return v / np.sqrt(best), True


def key(r):
    m = np.empty((4, 4))
    m[0, 0] = 2 * (-r[0] - r[4] - r[8]); m[1, 1] = 2 * (-r[0] + r[4] + r[8]); m[2, 2] = 2 * (r[0] - r[4] + r[8]); m[3, 3] = 2 * (r[0] + r[4] - r[8])
    m[0, 1] = m[1, 0] = 2 * (-r[5] + r[7]); m[0, 2] = m[2, 0] = 2 * (r[2] - r[6]); m[0, 3] = m[3, 0] = 2 * (-r[1] + r[3])
    m[1, 2] = m[2, 1] = 2 * (-r[1] - r[3]); m[1, 3] = m[3, 1] = 2 * (-r[2] - r[6]); m[2, 3] = m[3, 2] = 2 * (-r[5] - r[7])
    return m


rng = np.random.default_rng(11)
errs, fb = [], 0
for t in range(20000):
    x = rng.normal(size=(20, 3)); x -= x.mean(0)
    y = x + rng.normal(scale=10 ** rng.uniform(-3, 0), size=x.shape) if t % 2 else rng.normal(size=(20, 3))
    y -= y.mean(0)
    m = key((x.T @ y).ravel() / 20)
    q, ok = qcp_q0(m)
    w, V = np.linalg.eigh(m)
    if ok:
        errs.append(min(np.linalg.norm(q - V[:, 0]), np.linalg.norm(q + V[:, 0])))
    else:
        fb += 1
print(f"random structures: accepted {len(errs)}, fallback {fb}, max eigvec err {max(errs):.2e}, median {np.median(errs):.2e}")
for gap in [1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-9]:
    acc, fbk, e = 0, 0, []
    for t in range(2000):
        Q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
        lam = np.array([-1.0, -1.0 + gap, rng.uniform(0, 1), rng.uniform(1, 2)])
        lam -= lam.mean()                              # traceless as the key matrix
        m = Q @ np.diag(lam) @ Q.T
        q, ok = qcp_q0(m)
        if ok:
            acc += 1; e.append(min(np.linalg.norm(q - Q[:, 0]), np.linalg.norm(q + Q[:, 0])))
        else:
            fbk += 1
    print(f"lowest gap {gap:g}: accepted {acc}, fallback {fbk}, max err of accepted {max(e) if e else float('nan'):.2e}")
