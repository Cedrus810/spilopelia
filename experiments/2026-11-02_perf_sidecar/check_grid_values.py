"""Check the cutoff-box OPES table (opes.py grid_values, 2026-11-02) against the previous full nodes x kernels sum
(copied below verbatim) and against the direct kernel sum (bias_and_derivatives, PLUMED's V) on real states:
  A: ala2 2D phi/psi, periodic, 211 x 111 (run_timing, this directory)
  B: hydration x d(N,CG) 2D, non-periodic, 211 x 111 (2026-11-02_hydration_chi1_opes/run_smoke)
Quantity: V at the grid nodes (kJ/mol). Reference values: the old code (same formula, other summation order) and
the direct sum. Also timing of both implementations (median of 7)."""
import copy
import json
import os
import statistics
import time

import numpy as np

from om_sampling.sidecar.methods import make_method
from om_sampling.sidecar.methods.opes import TABLE_CHUNK
from om_sampling.spec.config import load_config

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = {"A ala2 periodic": os.path.join(HERE, "run_timing"),
         "B hydration non-periodic": os.path.join(HERE, "..", "2026-11-02_hydration_chi1_opes", "run_smoke")}


def old_grid_values(self):
    g = self.grid
    mesh = np.meshgrid(*g.axes, indexing="ij")
    pts = np.stack([m.transpose(*range(g.d)[::-1]).ravel() for m in mesh], axis=1)
    p = np.zeros(len(pts))
    if self.kernels:
        H = np.array([k[0] for k in self.kernels])
        C = np.array([k[1] for k in self.kernels])
        S = np.array([k[2] for k in self.kernels])
        step = max(1, TABLE_CHUNK // len(self.kernels))
        for a in range(0, len(pts), step):
            x = pts[a:a + step]
            norm2 = np.zeros((len(x), len(H)))
            for i in range(self.d):
                di = g.difference(i, C[None, :, i], x[:, None, i]) / S[None, :, i]
                norm2 += di * di
            val = H[None, :] * (np.exp(-0.5 * norm2) - self.val_at_cutoff)
            p[a:a + step] = np.where(norm2 < self.cutoff2, val, 0.0).sum(axis=1)
    prob = p / self.kdenorm
    return self.kbt * self.prefactor * np.log(prob / self.zed + self.epsilon), pts


def timed(fn, reps=7):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


for name, run in CASES.items():
    cfg = load_config(os.path.join(run, "sidecar", "config.yaml"))
    st = json.load(open(os.path.join(run, "state.json")))
    m = make_method("opes", cfg, {})
    m.load(copy.deepcopy(st["sidecar"]["state"]["lanes"]["method"]["method"]))
    new = m.grid_values()
    old, pts = old_grid_values(m)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(pts), 3000, replace=False)
    direct = np.array([m.bias_and_derivatives(list(pts[j]))[0] for j in pick])
    # noise scale of V: |V| * eps64 times the number of summed terms (rounding of a sum of <= nker positive terms)
    scale = float(np.abs(old).max()) * np.finfo(float).eps
    print(f"{name}: nodes {len(new)}  kernels {len(m.kernels)}  max|V| {np.abs(old).max():.3f} kJ/mol  "
          f"(|V|max*eps64 = {scale:.1e})")
    print(f"  new vs old (all nodes):    max |dV| {np.abs(new - old).max():.2e}  identical nodes {np.mean(new == old):.4f}")
    print(f"  new vs direct (3000 nodes): max |dV| {np.abs(new[pick] - direct).max():.2e}")
    print(f"  old vs direct (3000 nodes): max |dV| {np.abs(old[pick] - direct).max():.2e}")
    print(f"  time: old {timed(lambda: old_grid_values(m))*1e3:.2f} ms  new {timed(m.grid_values)*1e3:.2f} ms")
