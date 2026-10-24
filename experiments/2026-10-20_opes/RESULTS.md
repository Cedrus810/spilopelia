# OPES_METAD on path B (2026-10-20, 181, openmm_dev)

Design: `docs/design_opes.md` (user decisions P1–P4, 2026-10-19). Plan step: design §7.6 P2 / §10 Phase 4 "OPES_METAD".
Correctness only. O-V4 (FES) was run separately: `../2026-10-20_opes_fes/RESULTS.md`.

## Summary

| Check | Result | Evidence |
|---|---|---|
| O-V1 Sidecar vs `plumed driver` OPES_METAD (7 parameter sets: 1D/2D, periodic/non-periodic, BIASFACTOR inf, FIXED_SIGMA, SIGMA_MIN, NO_ZED, RECURSIVE_MERGE_OFF, EPSILON, KERNEL_CUTOFF, no compression) | every deposited kernel, V, dV/ds, rct, zed, neff, nker and the final STATE agree within 10× the measured rounding noise; 4 of 7 sets bit-identical (p2, np2, options, nocompress); nker (every merge decision) identical at every step | `o_v1.log`, `tests/opes/test_opes_replay.py` |
| O-V1 negative controls (kB, no cutoff shift, no σ rescaling, Zed = 1, kernel one sample late) | each moves the heights by 7.5e-7 … 4e2 relative, ≥ 1.7e5× the tolerance | `o_v1.log` |
| O-V2 table vs direct kernel sum | nodes = direct sum (4.4e-16); table = independent natural spline (E 5e-14, F 1.2e-12); **stated difference** to PLUMED's V and force, large in unexplored tails (below) | `o_v2_v3.log`, `o_v2_*.log` |
| O-V3 runner (Reference, analytic double well) | strict Sidecar == local lag-1 reference bitwise; lag-0 control diverges at the first boundary after the first kernel (75 vs 50); run's kernels vs PLUMED replay bit-identical; MD crash with pending commit + resume bitwise; CV outside the grid stops cleanly; wrong method refused | `o_v2_v3.log`, `tests/opes/test_opes_runner.py` |
| GPU smoke (ala2 φ/ψ, CUDA mixed, graphs, 2080 Ti) | strict 4000 steps: 80 kernels → 36, vs PLUMED centres identical, heights ≤ 3.2e-15 rel, nker equal; async 2000 steps: every kernel once | `gpu_smoke.log`, `gpu_smoke_opes.py` |
| regression | `tests/spec`, `tests/protocol`, `tests/metad` nonperiodic + runner: 58 passed; full `tests/metad` before the change: 45 passed | `regress.log`, `../2026-10-19_rmsd_path/regress_tests_metad_2026-10-20.log` |

Commands (project root, openmm_dev): `PYTHONPATH=src python -m pytest tests/opes -s -p no:cacheprovider` (replay ~45 s,
runner ~3.3 min); `PYTHONPATH=src:tests python experiments/2026-10-20_opes/gpu_smoke_opes.py` (~1.5 min);
`PYTHONPATH=src python experiments/2026-10-20_opes/o_v2_{diag,kink,conv,where}.py`.

## O-V1: tolerance

Both sides run the same operations in the same order (scalar loops in PLUMED's kernel order, `math.exp` / `log` /
`pow` from the same libm), so they differ only by rounding (e.g. FMA contraction in the compiled PLUMED). The noise is
measured: the same method with the kernel sum of P(s) in reverse order. Tolerance = 10 × that noise (floor 64 eps of the
quantity's scale). Final scalars (zed, sum_weights) take the noise of the whole series of the same quantity (a first
version used the single final value as its own noise sample, which underestimated it: np1 final zed 4.9e-14 vs 2.4e-14;
the series noise of zed there is 1.1e-13). Largest relative differences seen: heights 3.3e-13, zed 7.5e-14.
Smallest merge-decision margin over all runs 5.3e-4 of threshold² (no decision near a rounding flip).

## O-V2: table vs PLUMED's direct sum (stated difference)

State: 150 deposits on the double well (σ0 0.05, barrier 20, 10 kernels after compression, max |dV/dx| 215 kJ/mol/nm).

Two separate effects, both confirmed:
1. **PLUMED's force is not −dV/ds.** It differentiates the shifted kernel h(e^{−d²/2} − e^{−c²/2}) as −d/σ·(shifted
   value). The difference to the exact derivative of its own V is kT(1−1/γ)/(q Z KDEnorm)·Σ_k h_k e^{−c²/2} d_k/σ_k
   (q = P/Z + ε): checked point by point against the measured difference, max |d| 9.9e-14 (`o_v2_kink.log`). With the
   default cutoff e^{−c²/2} = ε exactly, so in an unexplored region (q ~ ε) this is of the order of the force itself:
   up to 60 kJ/mol/nm here. **The design's earlier "~1e-8 relative" (§1) was wrong; corrected.**
2. **V has a derivative jump at every kernel cutoff** (same term, amplified by 1/q). The table is a spline of V, so it
   cannot follow it: near cutoffs the table's dV/dx error does not converge with the grid (45 → 12 kJ/mol/nm from 80 to
   1280 bins); away from them it falls slowly (3.6 → 1.1) (`o_v2_conv.log`).

Where it matters (80 bins, `o_v2_where.log`):

| region (q = P/Z + ε) | points | table dV/dx − exact | PLUMED force − exact | table V − exact |
|---|---|---|---|---|
| q < 10 ε (unexplored tail) | 2862 | ≤ 45 | ≤ 60 | ≤ 0.25 |
| 10 ε … 1e3 ε | 484 | ≤ 22 | ≤ 5.1 | ≤ 0.12 |
| q > 1e3 ε (sampled) | 654 | ≤ 6.8 | ≤ 0.58 | ≤ 0.055 |

So the MD force differs from PLUMED's mostly where the system has not been, and both differ from −dV/ds there in
different ways. In the sampled region the table error is ≤ 3 % of max |dV/dx| at this grid. The FES-level effect is
what O-V4 would measure.

## O-V4

Run on 2026-10-20 (183, 32 × 8 ns): `../2026-10-20_opes_fes/RESULTS.md` (plan `PLAN.md` there).

## Not done

- performance (the Sidecar's table build is O(nodes × kernels), measured 0.2 ms for 61 nodes × 24 kernels;
  3D grids untested); multiple walkers, adaptive σ, EXPLORE, NLIST (P1/P2).
