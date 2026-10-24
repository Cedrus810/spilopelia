# RMSD and path CVs (PLUMED RMSD / PATHMSD) — 2026-10-19, 181 (2080 Ti)

Design: `docs/rmsd_path.md`. Plan step: design §7.6 P2 / §10 Phase 4 "RMSD / path CV". Correctness only.

## Summary

| Step | Result |
|---|---|
| S0 `torch.linalg.eigh` inside TorchForce | breaks CUDA-graph capture (`cudaErrorStreamCaptureInvalidated`); graphs off: 6.5 ms/step on a 30-atom toy → own batched Jacobi |
| S1 `torch.jit.freeze` (applied by openmm-torch) | **strips `.detach()`** (gradient leaks), keeps `torch.no_grad()` — on CPU and CUDA |
| backend vs numpy (independent SVD Kabsch) | values ≤ 2.2e-15; gradients within the Richardson FD bound for OPTIMAL (w′ = w and ≠), SIMPLE, path s / z, with lattice-shifted atoms (PLUMED whole-molecule chaining) |
| Jacobi vs numpy eigh | 222 matrices incl. near / exact degeneracy: eigenvalues ≤ 1.2e-15·‖a‖, residual ≤ 9.7e-16, orthogonality ≤ 2.4e-15; converged after 5 sweeps (10 used) |
| negative control | w′ ≠ w with the rotation frozen: gradient off by 3.3e-2 (bound 2.7e-8) → the perturbation term is needed and the check sees it |
| frozen module | same values and gradients as the plain module (would have caught the `.detach()` bug) |
| vs `plumed driver` (ala2, 21 frames, CUDA double, CUDA Graphs on) | CVs ≤ 1e-14, energy 3.9e-12, forces ≤ 2.4e-10 except frame 0 (see below) |
| GPU smoke: WT-MetaD on path s (CUDA mixed, graphs, strict) | 2000 steps, 40 hills identical to PLUMED replay (heights 1.3e-16) |
| regression | `tests/torch_backend`, `plumed_driver`, `finite_difference`, `spec`, `restart`, `metad` grid + nonperiodic: 82 passed; full `tests/metad` (incl. runner, multiwalker) re-run 2026-10-20 on 181: 45 passed in 12 min 46 s (`regress_tests_metad_2026-10-20.log`) |

## S0: eigh and CUDA graphs (`s0_eigh_graphs.py`, `s0.log`)

A TorchForce whose energy is the lowest eigenvalue of a 4×4 matrix from 30 positions: graphs off runs (6.5 ms/step,
2080 Ti, toy; not a performance number); graphs on fails at capture. cuSOLVER's info check is a host sync. Hence the
fixed-sweep Jacobi in `backends/torch/rmsd.py`.

## S1: freeze strips detach (`s1_freeze_detach.py`, `s1.log`)

`strings libOpenMMTorchCUDA.so` shows `torch::jit::freeze`. grad of (stop(x)·x).sum():

| stop | plain | frozen |
|---|---|---|
| `x.detach()` | x (holds) | **2x (leaks)**, CPU and CUDA |
| `with torch.no_grad()` | x | x |

The first version of `MSDBlock` froze the rotation with `.detach()`. Inside TorchForce the gradient then flowed through
the converged Jacobi iterations, where θ = (a_qq − a_pp)/(2a_pq) overflows; every OPTIMAL force was NaN on CUDA
(OpenMM showed −2³¹ = NaN in fixed point), while the same module in plain PyTorch was fine. Reproduced by freezing the
module in Python (CUDA: NaN; CPU: finite but through the wrong path). Fixed: the eigen-solve runs under `torch.no_grad`
(`eig_no_grad`); a test now compares frozen and plain modules. **Rule for every TorchForce module in this project: never
rely on `.detach()`; use `torch.no_grad()`.** No other module used `.detach()` (grep of `src/`).

## Backend tests (`tests/torch_backend/test_rmsd.py`)

Three random configurations of a compact 10-atom molecule, rotated, moved and each atom shifted by random lattice
vectors of a triclinic box; CVs: OPTIMAL uniform, OPTIMAL with align ≠ displace, SIMPLE squared with weights, two paths
(uniform / weighted, 4 frames, λ 40). Results above. Also: rigid motion leaves OPTIMAL and the paths unchanged
(1e4 eps) and changes SIMPLE; spec validation; PLUMED-format PDB write / read; dumped config round trip.

## vs PLUMED (`tests/plumed_driver/test_rmsd_plumed.py`)

ala2 solute (22 atoms), references = frames rounded to PLUMED's PDB precision. CVs: OPTIMAL uniform (`ro`), OPTIMAL with
mass-like align and heavy-atom displace weights (`rw`), SIMPLE squared (`rs`), PATHMSD over frames 0/6/12/18 with
λ = 16.4 nm⁻² (`ps`, `pz`); a harmonic restraint on each.

| | max difference | bound |
|---|---|---|
| CV values (readout and numpy) | ≤ 9.8e-15 | 2.2e-12 – 5.7e-12 |
| restraint energy | 3.9e-12 | 1.7e-10 |
| forces, frames 1–20 | 2.4e-10 | ≤ 8.0e-10 (1e4 eps max\|F\| + 2⁻³¹ CUDA fixed point) |
| forces, frame 0 (d = 4.3e-5 nm) | 1.3e-7 | 4.5e-5 |

**Frame 0.** Its reference is the frame itself (rounded), d → 0. PLUMED (`tools/RMSD.cpp`, safe, align = displace)
normalises the derivative with 1/√dist taken from the eigenvalue, dist = λ₀ + rr00 + rr11, which cancels for small d
(error ~ eps·(rr00 + rr11) ≈ 2e-17 nm² against dist = 1.9e-9 nm²: ~1e-8 relative, ~1e-7 kJ/mol/nm here). Our force is
the Hellmann–Feynman form from the rotated displacements, without that cancellation. `s2_plumed_prefactor.py`
(`s2.log`): a numpy rebuild of PLUMED's formula scatters by the same 1.9e-7 at frame 0 and agrees with PLUMED to 1.7e-12
on frames 1 and 7. This supports the explanation by magnitude; the rebuild does not reproduce PLUMED bit for bit
(different eigen-solvers), so it is **not a bitwise proof**. The test's per-frame bound adds |F|·100·eps·(rr00 + rr11)/dist;
at frame 0 this is loose (4.5e-5 against 1.3e-7), elsewhere it is below 1e-13.

CUDA fixed point: the same forces from CPU autograd agree with PLUMED to 1e-11 where OpenMM CUDA shows 2.4e-10, the
2⁻³² step of OpenMM's force accumulation.

## GPU smoke (`gpu_smoke_path_metad.py`, `gpu_smoke.log`, `gpu_smoke/`)

WT-MetaD on `ps` (grid [0.5, 4.5]/160, σ 0.05, walls at 1 and 4), with `pz` and an OPTIMAL rmsd in the same CVSet,
CUDA mixed, CUDA Graphs, strict, 2000 steps: 40 hills, centres identical to the PLUMED replay, heights 1.3e-16, no
relaunch. ps stayed 2.44–2.54 (2 ps is far too short to move along the path; plumbing only).

**Speed was 38 steps/s — not a performance number:** the GPU was at 100 % from another user's job (pid 2630606,
`OpenMMML-DPA4C nve.py`). The Jacobi solver launches several hundred small kernels per evaluation (10 sweeps × 6
rotations); with CUDA graphs the launch cost is reduced but not measured. To be measured on a free 4090/5090 (§12);
possible reductions: 6 sweeps (converged at 5), row/column updates instead of 4×4 batched products.

## Not done

- Performance (above).
- RMSD on very large atom sets (proteins); PBC chaining over molecules that span more than half a box between
  consecutive atoms (PLUMED's condition too).
- PLUMED's `NEIGH_SIZE` / `EPSILON` approximations (not supported by design).
