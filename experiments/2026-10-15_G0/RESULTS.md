# G0 Results: Path B (`TorchForce → CustomCVForce → table`), 2026-10-15

**Basis:** `OpenMM_ES_Plan_v0.3.md` §10 G0 (four items) and §11 (tolerance principles).
**Verdict: G0 passes.** All four items pass on every configuration tested. **Phase 3 MetaD is no longer blocked.**

- **Machine and environment:** 181 (RTX 2080 Ti); openmm_dev (OpenMM 8.5.2, torch 2.12.0, openmm-torch 1.5.1); CUDA platform. Test date: after today's system maintenance, which updated glibc and other core libraries.
- **System:** ala2 explicit solvent (2269 atoms, PME 0.9 nm, HBonds, LangevinMiddle 2 fs).
- **CVs:** three torsions (TorchScript), with atom names checked against the topology:
  - φ = ACE.C–ALA.N–ALA.CA–ALA.C (4, 6, 8, 14)
  - ψ = ALA.N–CA–C–NME.N (6, 8, 14, 16)
  - ω = ALA.CA–C–NME.N–NME.C (8, 14, 16, 18)
- **Tables:** periodic `Continuous{1,2,3}DFunction` on [−π, π]; grid points 121 / 121² / 41³. The bias is a multi-harmonic function with cross terms, in three versions v0 / v1 / v2.
- **Frames:** 21 frames, saved in `frames.npy`. Seven each from unbiased MD, MD restrained at φ = +1.0, and MD restrained at φ = π. Coverage: φ ∈ [−3.13, 3.13], ψ ∈ [−2.93, 3.10], ω ∈ [−3.14, 3.10]. The frames include the ±π branch cut.
- **Files:**
  - script `g0.py`;
  - log `g0.log` and data `g0_results.json`;
  - the first run, `g0_run1_badgrad.*`, is kept for the record: its numpy torsion gradient had the wrong sign (see the last section).
- **Configurations:** TorchForce in mixed and double precision × CUDA Graphs on/off (4 configurations); native reference in mixed and double precision.

## How tolerances were set (§11 / global rule §8)

- **mixed:**
  - noise = max |Q_native(mixed) − Q_native(double)|, i.e. the float32 rounding of this quantity in this system;
  - tolerance = 10 × noise.
- **double:**
  - noise = max |Q_native(double) − Q_numpy/scipy| (only CV values and the 1D bias have an independent reference);
  - where there is no independent reference, a floor of 1e4·eps64·max|Q| is used instead.
- **Why a factor of 10:**
  - two float32 implementations can each be off by about the noise, so their difference can reach about 2× noise;
  - the maximum over a finite set of frames underestimates the tail.

  A real defect (wrong sign, index, chain rule, or a stale table) shows up at O(|Q|), many orders of magnitude above the tolerance.
- **FD criterion:**
  - |F − FD(h/2)| ≤ 10·|FD(h) − FD(h/2)| + 1e3·eps64·max(|E|,1)/(h/2), with h = 1e-4 nm, in double precision;
  - the first term is a Richardson estimate of the truncation error, the second is the rounding floor;
  - for an exact force, Richardson theory gives a ratio |F − FD(h/2)| / (10·est) of 1/30 ≈ 0.033.

Measured noise (mixed; the three dimensionalities are close to each other):

| Quantity | Scale | Noise (mixed) | Tolerance |
|---|---|---|---|
| CV s | rad | 1.84e-6 | 1.8e-5 |
| Bias energy E | \|E\| ≤ 26 kJ/mol | ≤ 5.3e-5 | ~5e-4 |
| Bias force F | \|F\| ≤ 480 kJ/mol/nm | ≤ 9.5e-4 | ~9e-3 |

## The four items

| Item | Content | Result |
|---|---|---|
| 1 | Context builds and integrates | 1D, 2D, 3D × 4 configurations = 12 groups. Each ran 2000 steps; energies are finite and CVs stay in range |
| 2 | CV readout = standalone TorchForce = numpy (also compared with native) | **mixed:** s_cv − numpy 1.84e-6, standalone − numpy 1.84e-6, s_cv − native ≤ 7.2e-7 (tolerance 1.8e-5 / 3.7e-5). **double:** 4.4e-16 / 4.4e-16 / 1.3e-15. `plumed driver` TORSION vs numpy: 1.2e-11 rad, which matches rounding coordinates to 12 decimal places in the xyz file (1e-12 nm × ∂s/∂R ≈ 17 rad/nm) |
| 3 | Force = −(∂V/∂s)·∂s/∂R | **Vs. native path B** (CustomTorsionForce CVs, same table): mixed E ≤ 5.0e-6, F ≤ 1.3e-4 (tolerance ~5e-4 / ~9e-3); double **F difference exactly 0**, E ~2e-14. **1D vs. independent numpy + scipy periodic cubic spline** (double): E 1.8e-14, F 6.6e-9 (relative 1.4e-11). This confirms that OpenMM's periodic 1D table is the same as the scipy periodic spline, and that the chain rule is right. **FD:** worst ratio 0.034 in 1D, 2D and 3D, matching the Richardson value of 1/30 for an exact force; worst relative error 3.4e-4 / 2.0e-6 / 1.8e-6. **Force on non-CV atoms: exactly 0** |
| 4a | First evaluation right after a commit uses the new table | After committing v1 with no step in between, items 2 and 3 all pass again against v1. v0 → v1 changes energy by 14–16 kJ/mol and force by 80–134 kJ/mol/nm, ≥ 1e4 × the tolerance. Graphs on or off makes no difference |
| 4b | Which bias version each step uses is well defined | Run with DeterministicForces, mixed precision, 50 steps per segment, 6 segments (v0 → v1 → v2 → v0 …), 1D/2D × graphs on/off. **X (update the table with `updateParametersInContext`) and Y (switch weights with `setParameter`, w_k·t_k) agree bit for bit at every segment boundary (max\|ΔR\| = 0).** X = X2 bit for bit (determinism control). **Ylag (switches one step late, the negative control) already differs from X at the first boundary after the switch: 2.2e-4 nm (1D) / 3.7e-4 nm (2D), growing to 1.8e-2 / 1.3e-1 by step 300.** So the version committed at a boundary takes effect from the first step after that boundary. Version k governs steps (k·n, (k+1)·n], with no one-step lag |

## Recorded but not gating

**`updateParametersInContext` time**, including one energy evaluation for that group; median of 10 calls:

| Table | Points | Time |
|---|---|---|
| 1D, 121–1441 points | 121–1441 | ≤ 0.6 ms |
| 2D, 61² | 3721 | 2.9 ms |
| 2D, 121² | 14641 | 12 ms |
| 2D, 241² | 58081 | 31 ms |
| 3D, 21³ | 9261 | 17 ms |
| 3D, 41³ | 68921 | 58 ms |
| 3D, 61³ | 226981 | 141 ms |

- Time grows roughly linearly with the number of grid points.
- Example: a 2D 121² table committed every 500 steps (PACE = 500) adds about 0.024 ms per step.

**ms/step: not usable this time.**
- Another window's long job was running on the same GPU: PID 6479, `long_run_1aki.py vsite 2500000`, user kasuga, started about 11 minutes before I checked.
- Base ms/step varied between the two runs (0.31 vs 0.15), and the earlier smoke test measured 0.114.
- In this run, native path B with 3 CVs (0.21) was even faster than base in the first run (0.31).
- These numbers do not support any conclusion. They need remeasuring with the GPU to ourselves (or on a 4090/5090 per §12).
- The only stable pattern was that "graphs off" is several times slower than "graphs on", consistent with smoke tests 1 and 2.

## Scope (what G0 covers)

- Covered: ala2, torsion CVs (within one molecule), 1–3D periodic tables, CUDA mixed/double, graphs on/off, NVT.
- Not covered:
  - path B with non-periodic tables (distances and similar);
  - cross-molecule CVs (they need minimum image; for the TorchScript implementation see `experiments/2026-10-15_ala2_smoke` smoke test 4);
  - NPT on path B;
  - large systems.

  Each of these will be tested when the corresponding method is built.

## Bug in my own reference (found and fixed during this run)

- In the first run, the numpy torsion gradient (Blondel–Karplus form) had the signs of both of its end-point terms flipped.
- The self-check in the script (against numpy FD) caught it: max error 22.9 against a gradient magnitude of about 17.
- As a result, the first run's 1D double tolerance for "F vs numpy" was inflated to 9.7e3, so that one comparison was meaningless. The TorchForce vs native comparison was not affected; it was exactly 0 in that run too.
- After fixing the sign, the self-check error is 1.6e-9. All results in this file come from the second run.
