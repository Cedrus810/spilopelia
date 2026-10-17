# Phase 0 path A: zero bias, harmonic distance, torsion restraint (2026-10-15)

**Basis:** `OpenMM_ES_Plan_v0.3.md` §10, Phase 0. This covers the numerical-correctness items for path A, native Custom*Force, `plumed driver` and `setParameter` + CUDA Graphs. The performance items are not done yet; see the last section.

**Verdict: all pass.**

- **Machine:** 181 (2080 Ti), openmm_dev, CUDA.
- **System:** ala2.
- **Frames:** the 21 G0 frames (`../2026-10-15_G0/frames.npy`). They were written to xyz with 12 decimal places and then **read back**, so that OpenMM and PLUMED get bit-identical coordinates. The rounding is 5e-13 nm.
- **Files:**
  - script `pathA.py`, log `pathA.log`, results `pathA_results.json`;
  - PLUMED input and output in `plumed/`;
  - diagnostics `diagB.py` / `diagB2.py` (and their logs);
  - the first run, whose B test was flawed, is in `pathA_run1_asymB.log`.

## Bias definition

One TorchForce module. Its global parameters `k1 r1 k2 r2 kt t0` are passed to `forward` in that order, together with the box.

| Term | Definition | Notes |
|---|---|---|
| d1 | \|CA(8) − water O(1408)\| | Cross-molecule; minimum image in TorchScript, see smoke test 4. Range 0.35–1.14 nm |
| d2 | \|ACE.CH3(1) − NME.C(18)\| | Within one molecule |
| φ | torsion(4, 6, 8, 14) | `remainder` wrapping, harmonic |

## Results

Tolerances use the same rule as G0:
- mixed: 10 × (native mixed − native double);
- double: floor 1e4·eps64·max|Q|.

| Check | Result |
|---|---|
| **A**: per-term and combined vs native (`CustomBondForce` with PBC / `CustomTorsionForce`) | Mixed: every term is 10–100× inside tolerance. For example, φ gives dF 1.5e-3 against a tolerance of 1.2e-1, with \|F\| up to 7655. Double: per-term forces **exactly equal**; combined dF 2.3e-10 |
| **A**: combined vs `plumed driver` (DISTANCE/TORSION + RESTRAINT, `--dump-forces` per-atom forces, double) | Torch dE 1.1e-10, dF 2.5e-9; native vs PLUMED is the same (tolerance 1.1e-9 / 1.7e-8). PLUMED's RESTRAINT convention (0.5·κ·(x−AT)²) and its periodic torsion difference agree with ours |
| **B**: zero-bias TorchForce does not disturb the dynamics | E = 0, F = 0. With DeterministicForces, the trajectory after 500 steps is **bit-for-bit** identical to the one without the TorchForce (graphs on and off) |
| **C**: `setParameter` under CUDA Graphs | After three parameter switches (one with t0 = 2.9, near the branch cut), each followed by 200 steps, torch and native differ by dE ≤ 4.3e-7 and dF ≤ 1.2e-4 (tolerance 7.9e-3 / 1.2e-1). In the step-level timeline, X (graphs on) and Y (graphs off) **are not bit-identical**: they already differ by 3.2e-8 nm in segment 0, before any switch, and then diverge chaotically. But the one-step-late control Ylag differs from X by 1.3e-2 nm at the first boundary, while X − Y is only 5.4e-7 there. The two are 2.4e4 apart, so the new parameters take effect from the first step after the boundary, with no lag under graphs |

## Side finding (affects restart and reproducibility design)

- **Calling `setPositions` again with the same coordinates changes a DeterministicForces trajectory** (`diagB2.py`, plain OpenMM, no TorchForce):
  - after 1 step the difference is 2.3e-7 nm (float32 rounding);
  - it grows chaotically to 0.32 nm by step 500;
  - an extra `getState` alone has no effect.
- The specific internal cause (for example re-wrapping into the box, or changes to internal ordering) was not investigated.
- Consequences:
  - In tests that compare trajectories, every context must get exactly the same sequence of API calls. The first run of B broke this, which made it look as if the zero-bias TorchForce changed the trajectory; `diagB.py` ruled that out (bit-identical under the symmetric setup).
  - **Restart in Phase 3 should use `Context.createCheckpoint` / `loadCheckpoint`.** Calling `setState` / `setPositions` cannot be assumed to reproduce the trajectory step for step (to be verified when restart is built).

## Not done yet (performance items)

- The Phase 0 performance ledger (ns/day for `T_base`, `T_native`, `T_torchA`, `T_torchB`) and the nsys profile.
- They need the GPU to ourselves. During this work the GPU on 181 was occupied by another window's long job (PID 6479, `long_run_1aki.py`). Also, per §12, performance conclusions are to be measured on a 4090/5090.
