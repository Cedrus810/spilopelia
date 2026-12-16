"""Cartesian PCA of a trajectory -> the input of the pca_projection CV (2026-12-16, TODOLIST 1215 H101). MDTraj.

    PYTHONPATH=src python -m om_sampling.analysis.cart_pca TRAJ --top PDB --sel "sel:protein name=CA" \
        [--n 5] [--stride 1] [--out pca.npz]

Selected atoms (cv.selection "sel:"): iterative mean structure (superpose every frame on frame 0, average, superpose on
the average, until the average moves < 1e-6 nm RMS or 50 rounds); covariance C of the aligned centred coordinates
(3n x 3n); eigenvectors by descending eigenvalue (each a unit vector over 3n, sign: largest component positive).
pca.npz: reference (n, 3) = the centred mean, eigenvectors (K, n, 3), eigenvalues (K, nm^2), atoms (n,), and the
projections of the frames (frames, K) = sum_a (R x_c,a - ref_a) . v_a with the same optimal superposition as the CV
(so a pca_projection CV {file: pca.npz, component: k} reproduces column k on these frames). A summary (eigenvalues,
explained fractions) goes to stdout. No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def _kabsch_onto(x, ref):
    """Centred x rotated onto centred ref (both (n, 3))."""
    u, _, vt = np.linalg.svd(x.T @ ref)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return x @ (vt.T @ np.diag([1.0, 1.0, d]) @ u.T).T


def aligned(xyz, ref):
    c = xyz - xyz.mean(axis=1, keepdims=True)
    return np.array([_kabsch_onto(f, ref) for f in c])


def pca(xyz, n_vec=5, tol=1e-6, max_rounds=50) -> dict:
    """xyz (frames, n, 3) float64."""
    ref = xyz[0] - xyz[0].mean(0)
    for _ in range(max_rounds):
        al = aligned(xyz, ref)
        new = al.mean(0)
        new -= new.mean(0)
        move = np.sqrt(((new - ref) ** 2).sum(1).mean())
        ref = new
        if move < tol:
            break
    al = aligned(xyz, ref)
    d = (al - ref).reshape(len(xyz), -1)
    cov = d.T @ d / len(xyz)
    w, v = np.linalg.eigh(cov)
    order = np.argsort(w)[::-1][:n_vec]
    w, v = w[order], v[:, order]
    for k in range(v.shape[1]):
        if v[np.argmax(np.abs(v[:, k])), k] < 0:
            v[:, k] = -v[:, k]
    vec = v.T.reshape(-1, xyz.shape[1], 3)
    return {"reference": ref, "eigenvectors": vec, "eigenvalues": w, "projections": d @ v,
            "explained": w / np.trace(cov)}


def run(traj, top, sel, n_vec=5, stride=1, out="pca.npz") -> dict:
    import mdtraj as md
    from ..cv.selection import resolve_entry
    t = md.load(traj, top=top, stride=stride)
    g = resolve_entry(sel, t.topology.to_openmm())
    idx = np.array(list(g) if isinstance(g, tuple) else [g])
    r = pca(t.xyz[:, idx].astype(np.float64), n_vec)
    np.savez(out, reference=r["reference"], eigenvectors=r["eigenvectors"], eigenvalues=r["eigenvalues"],
             atoms=idx, projections=r["projections"])
    return {"frames": int(t.n_frames), "atoms": int(len(idx)), "eigenvalues_nm2": r["eigenvalues"].tolist(),
            "explained": r["explained"].tolist(), "out": out}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("traj")
    ap.add_argument("--top", required=True)
    ap.add_argument("--sel", required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out", default="pca.npz")
    a = ap.parse_args(argv)
    print(json.dumps(run(a.traj, a.top, a.sel, a.n, a.stride, a.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
