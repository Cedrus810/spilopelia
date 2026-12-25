# Spilopelia Technical Report

**GPU-resident collective variables and bias forces for enhanced sampling in OpenMM**

Technical report, 6 December 2026 · native module `ost_geom_bias` **0.8.22** · Python package `om_sampling`

Addendum, 12 December 2026: [§11](#11-december-2026-addendum) records the 6–12 December work (modules 0.8.23–0.8.25, 4 fs hydrogen mass repartitioning, low-rank OPES on both force legs, readout-subspace modes, kernel-sum OPES tables). Sections 1–10 are the 0.8.22 baseline and are unchanged.

---

## Summary

Spilopelia evaluates collective variables (CVs), their derivatives and bias forces inside OpenMM's CUDA context, and commits history-dependent bias updates through a checkpointable Sidecar process. Two interchangeable force backends share one runtime: a TorchScript/`TorchForce` backend (differentiable reference) and a native CUDA C-ABI module (`ost_geom_bias`) executed through `MOLINKForce`. PLUMED is used only as an independent numerical and performance reference.

Main measured results (CUDA mixed precision, RTX 5090 unless stated):

| Result | Value | Scope |
|---|---|---|
| PTP1B static complexity ladder, C1 → C4 (2 → 28 CVs), 48,652 atoms | native 0.226–0.272 ms/step vs fastest `openmm-plumed` 0.404–0.768 ms/step; **1.79× → 2.82×** | module 0.8.15, median of three 10,000-step rounds |
| PTP1B C3 contact layer + adaptive OPES, integration loop | native async **243.0** vs `openmm-plumed` **708** µs/step; **2.92×** | module 0.8.19, 55,000-step jobs |
| PTP1B G2 (`drx + f`) 2-D OPES, same-session, fresh start | native ≈ 225 vs `openmm-plumed` ≈ 475 µs/step; **2.11×** | module 0.8.22, 200,000 steps, 2 alternating rounds |
| PTP1B G2 at the 50 ns bias state | estimated amortized step **~357 → ~228 µs**; joint checkpoint **238 → 4.7 ms** | 0.8.20 → 0.8.22 (GPU table + GPU spline + binary checkpoint), native only |
| DHFR 2-D φ/ψ WT-MetaD, 23,558 atoms | native **1,098** vs `openmm-plumed` **579** ns/day; **1.90×** | loop throughput, five rotated runs |
| SERT 2-D OPES (hydration + distance), 111,510 atoms | native **254** ns/day = 76% of plain MD (335 ns/day) | one 1 ns timing run per configuration |

No converged equilibrium free-energy difference is claimed for PTP1B or SERT.

December 2026 additions ([§11](#11-december-2026-addendum)), none of which is in the preprint manuscript: 4 fs hydrogen mass repartitioning gives 1.72–1.83× ns/day on the PTP1B G2 workload (fresh start, 0.4 ns); the low-rank OPES bias on the native leg runs 6.7× its TorchForce leg on alanine dipeptide (RTX 2080 Ti); kernel-sum OPES tables for 1–4 CVs exist in module 0.8.25, which is not the live build.

---

## 1. Motivation

On current GPUs unbiased OpenMM integration is fast enough that evaluating CVs and bias forces on the host becomes the dominant per-step cost. In the tested `openmm-plumed` configuration (plugin 2.0, PLUMED 2.10.1), every force evaluation copies all coordinates to the host and the forces back, and ties the step to host execution. On PTP1B this interface cost alone is visible at the cheapest layer: for one distance and one six-atom RMSD, the fastest `openmm-plumed` setting adds 195 µs/step to the unbiased step while the native path adds 17 µs/step.

Spilopelia keeps the per-step CV/bias work on the device, and treats the remaining host work — readouts, bias updates, table commits and checkpoints at sampling boundaries — as a separate cost to be measured and reduced.

## 2. Architecture

### 2.1 Force evaluation

For coordinates **R**, cell **H**, fixed CV definition φ and active bias version θ_k:

$$
\mathbf s=f(\mathbf R,\mathbf H;\phi),\qquad U_b=V(\mathbf s;\theta_k),\qquad
\mathbf F_b=-\left(\frac{\partial\mathbf s}{\partial\mathbf R}\right)^T\nabla_{\mathbf s}V .
$$

Units are nm, kJ/mol and kJ/mol/nm throughout.

| Backend | Execution | Role |
|---|---|---|
| **TorchForce** | TorchScript CV + bias modules via `openmm-torch`; automatic differentiation; optional CUDA Graphs | Default, differentiable reference |
| **Native (`ost_geom_bias` via `MOLINKForce`)** | C-ABI CUDA module running in OpenMM's CUDA context and stream; float32 coordinate/force buffers, double precision for reductions and small-matrix work | Production performance path |

`run.molink_async` (off by default; recorded in run metadata, not in semantic identity) runs the native gather → kernels → scatter on a side stream with private buffers, overlapping OpenMM's bonded/nonbonded kernels and joining at the post-computation hook. Energies and forces are bitwise identical with the option on and off, including a run started with it and resumed without it. Inside the module, reference-structure, hydration and order-parameter chains fork onto module-owned streams.

### 2.2 Sidecar, commit timing and recovery

- A ZeroMQ **Sidecar** receives float64 CV samples at sampling boundaries, maintains the history-dependent state and returns a versioned table or parameter set. The protocol (`esc.v2`) is specified in [`protocol.md`](protocol.md).
- **Strict mode** follows the PLUMED metadynamics convention: an update deposited after the force evaluation at boundary *b* first acts on the force at **R**_{b+1}; the runner advances one step with the previous table before committing. Strict and asynchronous update modes keep distinct, documented timing semantics ([`physics_contract.md`](physics_contract.md)).
- **Joint checkpoints** store the OpenMM checkpoint together with the sampling state, including pending updates. The snapshot is taken synchronously and written by a background thread (at most one write in flight). Multi-walker jobs agree on a common recoverable step.
- Resume identity uses `run_id`, sequence numbers and monotonic version counters; content hashes are not used.

### 2.3 Composition planning

A host-side planner walks the CV graph in topological order without building a Context and reports native-force count, per-step CV evaluations, requested vs unique switched-pair items and reference-structure entries (CVGraph v1). With sharing enabled, static-bias rows and table terms merge into one `MOLINKForce`; the layout is recorded at launch and enforced on resume. On a 31-variable DHFR workload the planner reduces 2 forces / 33 CV evaluations / 27,456 pair items / 40 MSD entries to 1 / 31 / 7,683 / 20, with bitwise-identical results.

## 3. Implemented CVs and methods

### 3.1 Native CV families

| Family | Variables |
|---|---|
| Geometry and groups | `distance`, `angle`, `torsion`, `position`, group `COM` / `CENTER` (minimum-image chaining in declared atom order, since 0.8.6) |
| Derived | nested `COMBINE`, `trig` (integer-harmonic cos/sin embedding), `cvpath` (path in CV space, ≤ 64 reference points) |
| Pair | `coordination`, `contacts`, `drmsd` |
| Reference structure | `RMSD` (`OPTIMAL` / `SIMPLE`, separate align/displace weights; double-precision quaternion solver), `ALPHARMSD` / `ANTIBETARMSD` (`DRMSD` / `OPTIMAL` / `SIMPLE`), `gyrate`, `PATHMSD` (s and z share frame distances) |
| Solvent and order | `hydration` (optional OpenMM neighbor-list mode), Steinhardt `q4` / `q6` / `local_q4` / `local_q6` (pair-once fixed-point force accumulation) |

Definitions, including the coordination-weighted Steinhardt aggregate (which generally differs from PLUMED `LOCAL_Q MEAN`), are in [`physics_contract.md`](physics_contract.md) and [`rmsd_path.md`](rmsd_path.md).

### 3.2 Bias and sampling methods (both backends)

| Method | Status |
|---|---|
| Static tables, harmonic restraints, walls | Production |
| Well-tempered metadynamics (periodic / non-periodic) | Production; hill timing matches PLUMED |
| OPES_METAD (fixed σ), single and multiple walkers (`WALKERS_MPI` semantics) | Production; block-cached incremental tables; GPU table construction and bicubic spline fitting for 2-D non-periodic tables (0.8.22) |
| `composite` (independent OPES / MetaD components, optional freezing, multi-walker) | Production; one force per component |
| eABF + CZAR (1-D / 2-D) | Validated on analytical systems |
| Restrained string (one image per walker) | Implemented |
| PBMetaD (≤ 64 families, native log-sum-exp combiner), OPES_METAD_EXPLORE, linear-expansion VES, umbrella-line OPES_EXPANDED | Single walker; replay, force and short crash/restart checks pass; long sampling and target-GPU timing outstanding |

## 4. Acceleration work

### 4.1 Per-step kernels (bitwise-constrained)

Every step below was required to be bitwise identical to its predecessor on the recorded configurations (ten PTP1B ladder variants including active walls and nested combinations).

| Module | Change | Measured effect |
|---|---|---|
| 0.8.15 | Bias kernel spread from one thread to a 64-thread block (geometry, rows, path distances, per-atom forces); sums kept in one thread in original order | C5 bias kernel 140 → 35 µs; profiled C5 step 386 → 282 µs |
| 0.8.16 | Energy terms / chain products per thread; torsion angle and gradient in two warps | C2 rows 19.1 → 12.1 µs on RTX 5090 |
| 0.8.17 | Module-owned streams; hydration float32 prefilter and tile skips; one thread per single-entry force row; reduction-level skips | C5 step 270.0 → 223.4 µs (sync); hydration kernel 28.2 → 11.9 µs |
| 0.8.18 | Highest-priority branch streams; force clear right after fork; no side-stream clears (with matching MOLINK build) | C5 async 201.7 µs |
| 0.8.19 | Path folds once, per-CV bias derivative threads, per-receiver combine sums | C5 async **198.5 µs** (−26% vs 0.8.16 sync) |

Profiled step times (Nsight Systems, 3,000 steps, first 300 skipped, one run per row):

| Native module and execution | C3 (µs/step) | C5 (µs/step) |
|---|---:|---:|
| 0.8.16, synchronous | 214.7 | 270.0 |
| 0.8.17, + streams, prefilter, single-entry rows | 208.2 | 223.4 |
| 0.8.17, + asynchronous native force | 192.7 | 216.7 |
| 0.8.18, + async, no side-stream clears | 188.5 | 201.7 |
| 0.8.19, + async | — | 198.5 |

Observations: under async overlap the native chain, not OpenMM, becomes the C5 critical path (the hydration kernel stretches from 13.7 to 54.8 µs while nonbonded kernels are resident; stream priority cannot preempt resident blocks). The remaining single-thread floor inside each reference block is the quaternion iteration (~15,000 cycles), which cannot be shortened without changing results.

The sharing ablation is a negative result: the natural C3 layer has only 1.6% duplicated pair items (17,644 requested vs 17,358 unique) and shared/unshared step times are indistinguishable (0.303 vs 0.304 ms/step). A constructed 63%-duplicate workload gains 11% of its CV overhead (35.3 → 31.5 µs/step).

### 4.2 Boundary cost (history-dependent bias)

Once per-step kernels are cheap, work at sampling boundaries dominates the native overhead. On the G2 workload, Nsight traces put essentially all of the native overhead over unbiased OpenMM at the 500-step boundaries.

| Change | Effect |
|---|---|
| Block-cached incremental OPES tables (blocks of 128 kernels; only modified blocks recomputed) | Full rebuild at 2,390 kernels 37–86 ms → 2.8–4.9 ms per update; resumed 50 ns pilot 2,688 → ~3,280 steps/s (+22%). Rounding-level change (≤ 7.2 × 10⁻¹⁶ relative); incremental == rebuild bitwise |
| 2-D spline coefficients on 8 host threads (≥ 20,000 nodes) | Bitwise identical to single-thread |
| **0.8.21** GPU bicubic spline fitting for 2-D non-periodic tables | Bitwise identical to 0.8.20 (coefficients, forces, 2,000-step trajectory, resume); G0 / G1 / G2 252.6 / 289.5 / 310.5 → 236.8 / 263.2 / 273.7 µs/step |
| **0.8.22** GPU OPES table construction from compressed kernel arrays (`gpu_table` in run identity); binary transport frames and `.npz` checkpoint arrays | See table below; legacy checkpoints resume in CPU-table compatibility mode |

G2 at the 50 ns bias state (native only, RTX 5090):

| Item | 0.8.20 | 0.8.22 + binary checkpoint |
|---|---:|---:|
| Sidecar wait, ms / boundary | 30.1 | 1.1 |
| Table exchange, ms / boundary | 25.8 | 0.36 |
| Readout, ms / boundary | 2.5 | 2.1 |
| Joint checkpoint, ms / checkpoint | 238 | 4.7 |
| Amortized step, µs/step | ~357 | ~228 |

The amortized step is estimated from the median per-segment advance and boundary times plus the checkpoint median amortized over 20 boundaries, measured over 30,000 steps resumed from a copy of a 25,000,000-step checkpoint. A separate fresh-start 200,000-step run gives 226.3 µs/step over steps 10,000–200,000 (log timestamps at 1 s resolution). Unbiased OpenMM on the same system is ~206–209 µs/step.

## 5. Validation

Values, derivatives, bias energies and forces are compared against analytical expressions, independent NumPy references, the TorchForce backend and PLUMED where an equivalent action exists. Bounds are derived from the recorded coordinate/force precision and measured mixed-vs-double differences; the full matrix and test grouping are in [`VALIDATION.md`](VALIDATION.md).

| Check | Result |
|---|---|
| Native vs TorchForce, DHFR (max force diff / bound, kJ/mol/nm) | PATHMSD 1.6 × 10⁻³ / 6.1 × 10⁻³; secondary OPTIMAL 8.1 × 10⁻⁴ / 2.5 × 10⁻³; local order 7.3 × 10⁻⁴ / 3.0 × 10⁻³ |
| Native RMSD/PATHMSD vs PLUMED driver, 21 frames, identical float32 inputs | Energy ≤ 9.1 × 10⁻¹¹ kJ/mol; force ≤ 6.6 × 10⁻⁶ kJ/mol/nm; float64 readout ≤ 8.0 × 10⁻¹⁵ |
| `trig` / `cvpath` vs PLUMED | Forces ≤ 1.9 × 10⁻⁹ / 6.9 × 10⁻¹⁰ kJ/mol/nm |
| Nested `COMBINE` (3 levels) vs PLUMED | Energy ≤ 7.2 × 10⁻⁹ kJ/mol, force ≤ 2.3 × 10⁻⁷ kJ/mol/nm |
| PTP1B ladder parity gate (every timed leg) | Native C1–C3 energy diff 3.6 × 10⁻⁸ – 2.4 × 10⁻⁵ kJ/mol vs TorchForce double; a deliberate 1% spring error must be caught before timing is accepted |
| Multi-walker OPES_METAD vs PLUMED `WALKERS_MPI` | Kernel centres exact; heights/widths/bias within 10× rounding noise; per-walker-deposit negative control off by 6.06× |
| Composite (2 OPES tables, different paces) | == two independent OPES bitwise, including crash with one table pending; native vs TorchForce double 5.9 × 10⁻⁶ kJ/mol / 2.3 × 10⁻⁴ kJ/mol/nm |
| Hydration and Steinhardt neighbor vs all-pairs | Bitwise identical |
| SERT shared final OPES table, 9 full-system frames | Native vs TorchForce double 9.5 × 10⁻⁶ kJ/mol, 2.2 × 10⁻³ kJ/mol/nm (bounds 3.4 × 10⁻⁵, 7.5 × 10⁻³) |
| 2-D CZAR, 38 analytical replicas | FES RMSE 0.089 kJ/mol with common mask (count threshold chosen after inspection; alternatives reported) |
| OPES final-bias reweighting, analytical tilted double well | ΔG 2.1995 ± 0.1647 vs exact 2.3440 kJ/mol |

**Recovery scope.** Bitwise resumed trajectories are observed for the recorded alanine-dipeptide and free-particle configurations, multi-walker and composite crash/restart tests, and the 0.8.21 GPU-spline resume check. A DHFR/PME diagnostic (200 uninterrupted steps vs 100 + restart) differs by 2.6–5.7 × 10⁻⁶ nm with `DeterministicForces`, cause not located; unified-`Job` PME runs are not claimed bitwise-resumable. Sampling-state restoration is verified separately from trajectory identity.

**Known numerical discrepancy.** q6 / local_q6 direct bias energies exceed the strict double-precision bound against PLUMED by a factor of ~2–4 (max 9.3 × 10⁻¹¹ and 3.3 × 10⁻¹¹ kJ/mol) while forces pass; the cause is unresolved.

## 6. Performance

Three quantities are kept separate: additional CV/bias cost per step (paired against an unbiased baseline), integration-loop throughput (includes Sidecar waits, table commits and background checkpoints where stated), and complete `Job.run()` wall time (adds Context creation, Sidecar start and final checkpoint join).

### 6.1 PTP1B complexity ladder

48,652 atoms (1SUG closed / 2CM2 open; amber99sb-ildn, TIP3P, PME, 0.15 M NaCl, 2 fs, 300 K). Cumulative layers: C1 one WPD distance + one six-atom RMSD; C2 +20 dihedral/χ/`trig` rows; C3 +796-contact network and α3–α6 coordination (17,644 pair items); C4 +4 path variables over 40 reference frames; C5 +pocket hydration over 14,665 water oxygens.

| Layer | Unbiased | Native | TorchForce | Fastest `openmm-plumed` |
|---|---:|---:|---:|---:|
| C1 (2 CVs) | 0.209 | 0.226 | 0.648 | 0.404 (24 threads) |
| C2 (22) | 0.209 | 0.248 | 0.786 | 0.515 (1 thread) |
| C3 (24) | 0.209 | 0.260 | 0.895 | 0.725 (1 thread) |
| C4 (28) | 0.209 | 0.272 | 1.292 | 0.768 (1 thread) |
| C5 (29) | 0.209 | 0.315 | 1.409 | no PLUMED formulation |

ms/step, median of three 10,000-step rounds, module 0.8.15. Native retains 92 / 84 / 80 / 77 / 66% of the unbiased step rate over C1–C5; with 0.8.19 and async execution the profiled C5 step is 0.199 ms. Additional PLUMED threads do not help at these sizes (1 thread is fastest at C2–C4).

### 6.2 Adaptive OPES jobs on PTP1B (module 0.8.19)

| Job | Native sync | Native async | `openmm-plumed` 1 thread | Speedup (PLUMED ÷ async) |
|---|---:|---:|---:|---:|
| C3 + OPES(dwpd, rwpd), every 500 steps | 263.0 | 243.0 | 708 | 2.92× |
| Composite: OPES(dwpd, rwpd) /500 + OPES(path s) /1000 + dwpd wall | 307.2 | 272.8 | 473 | 1.73× |

µs/step, runner cumulative average over 55,000 steps, three alternating native rounds (spread ≤ 0.2%). Complete `Job.run()` for C3: 17.5–17.7 s sync, 16.4 s async, of which ~3.1 s is setup and shutdown. The composite's extra cost over C3 is ~22 µs/step for two additional native forces and ~20 µs/step for the second table's boundary work.

### 6.3 G2 vs `openmm-plumed`, fresh start (module 0.8.22)

Same card, same session, closed start, 200,000 steps per run, native → PLUMED-1 → PLUMED-8 → native → PLUMED-1. Native: `api.Job`, async MOLINK (runtime build `async-20261124T204854`), Sidecar, readout/table exchange every 500 steps, checkpoint every 10,000 steps.

| Run | steps/s | µs/step |
|---|---:|---:|
| Native r1 / r2 | 4,434 / 4,449 | 225.5 / 224.8 |
| `openmm-plumed` 1 thread r1 / r2 | 2,127 / 2,085 | 470.2 / 479.6 |
| `openmm-plumed` 8 threads r1 | 1,769 | 565.2 |

Speedup 2.11× (per round 2.08× / 2.13×); with module 0.8.20 the same configuration measured 1.50×. PLUMED was not timed at the 50 ns bias state.

### 6.4 DHFR (23,558 atoms)

| Workload | Result |
|---|---|
| OPTIMAL RMSD, 159 CA / 1268 heavy | Native +0.040 / +0.077 ms/step; PLUMED (fastest) +0.149 / +0.167; TorchForce +0.474 / +0.954 |
| PATHMSD s/z, 5 / 20 frames | Native +0.043–0.083 ms/step; 2.6–3.8× below fastest PLUMED overhead |
| Hydration, 7,023 solvent atoms, 256 solute atoms | All-pairs +0.1419 → neighbor +0.0581 ms/step (whole step ~1.42×); at 25 solute atoms neighbor mode is slower, so it is off by default |
| 2-D φ/ψ WT-MetaD | 1,098 vs 579 ns/day (PLUMED 8 threads); unbiased 1,220; complete `Job` median 840 ns/day |
| 1-D coordination WT-MetaD, ~10⁵ pairs | 1,041 vs 410 ns/day (PLUMED 16 threads; PLUMED uses its stretched switch, definitions differ slightly) |
| 31-variable kernel rework (Steinhardt, path, bias powers) | Median step 1,082 → 463 µs; boundary readout screening 361.8 → 28.1 µs/step amortized |

### 6.5 SERT (111,510 atoms)

2-D OPES_METAD on Leu434 N–CG distance and ligand hydration (33,781 water oxygens, 21 ligand heavy atoms). Median integration-block times: plain MD 0.515, native 0.679, TorchForce 1.278, `openmm-plumed` (16 threads, matrix-action hydration) 96.2 ms/step. The ratios are configuration-level: native uses neighbor screening, TorchForce evaluates all pairs, PLUMED evaluates OPES kernels directly.

## 7. Production runs

**SERT.** Two native 50 ns trajectories from configurations H and L both visit the two Leu434 regions (351 and 253 crossings of d = 0.355 nm). Hydration remains start-dependent; reweighted ΔF(trans − g−) is −1.97 kT (H) and +0.33 kT (L) with wide block ranges — unconverged.

**PTP1B three CV arms, 18 × 50 ns = 900 ns.** G0 OPES(dwpd, rwpd); G1 OPES(dwpd, f); G2 OPES(drx, f), where `drx` is the RMS deviation of 112 WPD (175–190) × P-loop (214–220) Cα distances from 1SUG and f = ½[cos(ψ_D181 − ψ_c) + cos(φ_F182 − φ_c)]. Three seeds × closed/open starts per arm. States are assigned by two salt bridges that are not biased (closed: D181–R221 < 0.45 nm and D181–R112 > 0.80 nm; open: D181–R112 < 0.50 nm and D181–R221 > 0.65 nm; ≥ 10 consecutive 500-step readouts).

| Arm | Closed start reaches open | Open start reaches closed | Trajectories with a round trip |
|---|---:|---:|---:|
| G0 | 3/3 | 1/3 | 3 |
| G1 | 3/3 | 1/3 | 1 |
| G2 | 3/3 | 1/3 | 1 |

All 18 trajectories completed. For G1/G2 the initial σ of f was raised from ~0.0116 to 0.0317 with per-dimension `sigma_min = [0, 0.0116]`; under the earlier setting 3 of 9 runs ended with NaN coordinates. Offline structural review found only two adjacent G0 frames that satisfy the salt-bridge, cross-loop geometry and PDFG torsion criteria simultaneously; fixed-length 50 ns repeats give no evidence that G2 improves full-closure coverage. A PTP1B ΔG still requires repeated round trips at both ends and consistent reweighting.

Earlier PTP1B pilots are recorded but closed: a variant biasing a 10-frame dihedral-space path progress (`cvpath`) stopped with NaN coordinates in all 6 runs at 2.2–12.3 ns; replays reproduced large force spikes far from the path (large z) without NaN, and the root cause was not pursued further.

## 8. Limitations

- Performance numbers are tied to the stated GPU, module/MOLINK build and protocol; historical measurements keep the module version they were measured with. Kernel-rework profiles are single runs without error intervals.
- The 50 ns mature-bias step times (357 → 228 µs) are native-only estimates; there is no `openmm-plumed` number at that state.
- GPU table construction and binary checkpoints cover 2-D non-periodic OPES_METAD; other dimensionalities, periodic tables and OPES_EXPLORE use the CPU path.
- `composite` components each use their own force (not merged into one `MOLINKForce`); OPES_EXPLORE, VES, OPES_EXPANDED, PBMetaD and eABF are not composite components.
- PBMetaD, OPES_METAD_EXPLORE, VES and OPES_EXPANDED are single-walker, without long sampling validation or target-GPU timing.
- Bitwise trajectory recovery is configuration-specific (see §5); DHFR/PME restart and unified-`Job` PME are not bitwise.
- `local_q6` at 7,023 centres remains expensive (1.41 ms/step overhead) and is not profiled. Native CUDA Graph replay is not implemented.
- Cross-node walkers (`tcp://`) are not supported.

## 9. Reproducibility

- Reference environment: Python 3.12, OpenMM 8.5.2, `openmm-torch` 1.5.1, PyTorch 2.12 (CUDA 12.9), PyZMQ 27.2. The native leg needs the MOLINK runtime/SDK on `PYTHONPATH` / `MOLINK_SDK_INCLUDE`; build with `bash src/om_sampling/backends/molink/build.sh`.
- Tests: `PYTHONPATH=src:/path/to/molink python -m pytest tests/<group> -p no:cacheprovider`, or `tests/run_matrix.sh {cpu|plumed|gpu|crash|all}`. The native suite (`tests/molink`) passed 208 tests at 0.8.16–0.8.18, 209 tests (2 skipped) at 0.8.19, 260 at 0.8.23, 261 at 0.8.24 and 263 at 0.8.25 (262 without `ok_dz`; 0.8.25 is built outside `build/molink/`).
- Jobs run through `om_sampling.runtime.api.Job` (YAML configs in [`configs/`](../configs/), examples in [`examples/`](../examples/)); the benchmark/parity framework is `om_sampling.bench`, free-energy post-processing `om_sampling.analysis.opes_dg`.
- A frozen software release (code commit, native module and MOLINK builds, environment inventory, inputs and figure data) will accompany the preprint.

## 10. Next steps

See [`ROADMAP_v2_2026-11-29.md`](ROADMAP_v2_2026-11-29.md): v1.1 stabilizes the production runtime (R5 runtime acceptance, extending GPU tables / binary checkpoints, merging same-frequency composite forces, lighter boundary readouts); v2.0 targets heavy explicit-solvent CVs — multiple-time-step integration, a SERT water-bridge CV and frozen neural CVs on shared native features — measured against the unbiased throughput they retain.

Since then ([§11](#11-december-2026-addendum)): 4 fs HMR is implemented and measured, the low-rank OPES bias runs on both force legs with readout-subspace modes, and kernel-sum OPES tables exist for 1–4 CVs. Multiple-time-step integration, the SERT water-bridge CV and frozen neural CVs remain open, as does 4090/5090 timing of the low-rank and kernel-sum legs.

## 11. December 2026 addendum

Sections 1–10 are the 6 December baseline (module 0.8.22) and are unchanged. This section records the work of 6–12 December: 4 fs hydrogen mass repartitioning, the low-rank OPES bias (`lowrank_opes`) on both force legs, readout-subspace modes, and kernel-sum OPES tables (modules 0.8.23–0.8.25). None of it changes a claim in §1–§10. Evidence is in the linked `experiments/` reports; the design is in [`design_lowrank_opes.md`](design_lowrank_opes.md) and [`design_hmr.md`](design_hmr.md). Paused exploratory directions (ADCG in 2-D, NOISECRAFT, ORACLE-WE) are recorded in `ROADMAP_v2_2026-11-29.md` §6 and not here.

### 11.1 Module versions

| Module | Change | Status |
|---|---|---|
| 0.8.23 | Low-rank density evaluated inside `geomBiasKernel` (`lr_*`, `molink_force.PathBLowRankNative`); `term_kind` 3 linear for the CustomCVForce route | `tests/molink` 260 passed; live 9 December, superseded by 0.8.24 |
| 0.8.24 | Subspace mode `lr_dz` (Q is K × dn × dz); chain rule parallel per CV | `tests/molink` 261 passed; **live in `build/molink/` since 10 December** |
| 0.8.25 | Kernel-sum OPES (`ok_cv` 1–4 CVs, `ok_cap`, projection `ok_dz` in the table) | `tests/molink` 262 passed without `ok_dz`, 263 with; built in `experiments/2026-12-12_molink_opes3d/build_0.8.25`, **not swapped into `build/molink/`** (jobs of the IBS-OPES project load the live directory) |

Without the new keys each version accepts the same inputs as its predecessor.

### 11.2 Hydrogen mass repartitioning (4 fs)

`runtime/hmr.py` and the optional `run.hydrogen_mass_amu` key repartition a copy of the System by OpenMM's `createSystem(hydrogenMass=...)` rule (SETTLE water skipped). On alanine dipeptide the masses are bitwise equal to `createSystem`'s and energies and forces are unchanged; the result is recorded in `run.json` and is not part of the run identity (`docs/design_hmr.md`, `tests/api/test_hmr.py`).

Alanine dipeptide (`<gpu-host-a>`, RTX 2080 Ti, 3 × 5 ns per arm, 2 fs vs 4 fs HMR): the three state populations reported by the analysis script agree within the seed standard error (0.893 ± 0.031 / 0.107 ± 0.031 / 0 against 0.867 ± 0.027 / 0.132 ± 0.027 / 0.001); F(φ) differs by 0.43 kJ/mol rms (max 1.39) against a median seed s.e. of 0.14, F(ψ) by 0.56 against 0.58. Cumulative rates were 8,754 / 8,720 / 4,466 steps/s at 2 fs and 8,031 / 4,999 / 8,068 steps/s at 4 fs; the clean pair (seed 1) is ≈ 1,513 → ≈ 2,775 ns/day, 1.83×. Two of the six runs ran at about half the rate of the others, cause not recorded, so that ratio rests on one pair (`experiments/2026-12-07_gpu181/`, no RESULTS.md).

PTP1B G2, fresh start, `<gpu-host-5090>` RTX 5090, module 0.8.22 + MOLINK `async-20261124T204854`, same configuration as §6.3 (`experiments/2026-12-08_hmr_ptp1b/RESULTS.md`):

| Arm | Steps | Steady window | µs/step | ns/day |
|---|---:|---|---:|---:|
| 2 fs (as in §6.3) | 200,000 | 10,000 → 200,000 | 221.1 / 226.3 | 782 / 764 |
| 4 fs HMR, 1 ps deposition pace (segment and pace 250) | 100,000 | 5,000 → 100,000 | 252.6 / 263.2 | 1,368 / 1,313 |
| 4 fs HMR, 2 ps deposition pace (segment and pace 500) | 100,000 | 10,000 → 100,000 | 244.4 / 244.4 | 1,414 / 1,414 |

1.72× at the 1 ps pace and 1.83× at the 2 ps pace (the roadmap estimate was ×2). No NaN coordinates in 0.4 ns in any arm, including with the dwpd wall at κ = 5000. Not tested: resuming from the 50 ns bias state, because changing the pace is refused by the identity check. The ~20 µs/step that 4 fs still costs at the 2 ps pace is attributed, without profiling, to the neighbor-list rebuild frequency doubling with the larger step. Timings come from 1 s log timestamps over 22–25 s windows (≈ ±5%).

### 11.3 Low-rank OPES (`lowrank_opes`)

**Method.** V(s) = kT(1 − 1/γ)·ln(p(s)/Z + ε) with the OPES_METAD constants, no grid and any number of CVs. p is a mixture of R non-negative CP components in K local frames, each factor a fixed-grid sum of 1-D Gaussians, fitted by streaming weighted EM (weight e^{V_b(s_b)/kT}) at every update boundary. Frames come from weighted k-means plus the eigenvectors of each cluster's weighted covariance, are refitted every `frame_every` boundaries and frozen at `freeze_after`; Z is the mean of p over a reservoir. The parameter count R(1 + d·NB) + K(d² + d) does not grow with the trajectory. Periodic CVs enter as angles with a periodic basis and are not rotated.

**Force legs.** `PathBLowRank` (TorchForce CVs inside a `CustomCVForce`, tabulated 1-D factors) and `PathBLowRankNative` (module 0.8.23+: the kernel evaluates the Sidecar's formula from the CV values it has already computed, one `MOLINKForce`, no `CustomCVForce`). A route-1 variant that wraps a `MOLINKForce` as a `CustomCVForce` collective variable (`PathBLowRankMolink`) is kept but not used by `api.Job`.

**Validation.** Sidecar replay and mid-run resume are bitwise and gradients match finite differences. MD against the Sidecar's direct V: ≤ 1.2 × 10⁻⁷ kJ/mol on the TorchForce leg (1.4 × 10⁻⁷ with periodic CVs). Native leg against the Sidecar's direct V: 1.26 × 10⁻¹⁴ on 21 alanine-dipeptide frames with float32-rounded positions in a double-precision Context (V in [−20.00, 4.04], frames at the ε floor included); on the original frames in mixed precision 8.5 × 10⁻⁵, against 5.7 × 10⁻⁵ for TorchForce mixed vs double. The tabulated legs differ from the Sidecar by 1.48 kJ/mol on frames at the ε floor (near-zero tabulated factors). In subspace mode the native leg matches the Sidecar to 4.9 × 10⁻¹⁵ and the tabulated leg to 1.7 × 10⁻⁷ inside the sampled region. Tests: `tests/opes/test_lowrank_sidecar.py`, `test_lowrank_md.py`, `test_slow_subspace.py`, `tests/molink/test_molink_lowrank.py`.

**Sidecar cost.** Caching the reservoir's basis values per cluster frame lowered the mean update from 8.2 to 1.5 ms (11.7 → 1.0 ms after the freeze) with Z bitwise unchanged.

**Speed** (`<gpu-host-b>`, RTX 2080 Ti, alanine dipeptide φ/ψ, 2 fs, 100,000 steps, CUDA mixed; `experiments/2026-12-09_lowrank_molink/RESULTS.md`):

| Arm | steps/s |
|---|---:|
| Unbiased | 8,940 |
| OPES table, native leg | 7,174 |
| `lowrank_opes`, native leg | 6,441 |
| `lowrank_opes`, route 1 (CustomCVForce) | 3,845 |
| `lowrank_opes`, TorchForce leg | 963 / 967 |

The native leg is 6.7× the TorchForce leg, 72% of the unbiased rate and 90% of the OPES table. In the 5,214 steps/s native run that preceded the Sidecar cache, 19.2 s of wall time included 5.26 s of the runner waiting for the Sidecar (OPES: 1.73 s of 14.1 s); without that wait the low-rank arm would be at 7,180 steps/s (≈ 27 µs/step over unbiased) against 8,065 (12 µs) for OPES, so the remaining gap is the Sidecar's CPU EM update rather than the force. With the cache the wait falls to 1.67 s and the rate rises to 6,441 steps/s. These are relative numbers on one 2080 Ti; there is no 4090/5090 timing for this bias yet.

**Subspace mode (readout as bias).** With `subspace: dz` (1 ≤ dz < number of CVs, all CVs non-periodic, at most 64 readouts) the biased CVs are the readouts themselves. W (dz × dn) is re-estimated from the reservoir at every frame refit — weighted PCA, k-means with dz + 1 clusters, cluster-centre differences, QR, per-dimension standard-deviation normalization — and folded into the frames as Q_k = WᵀR_k; it freezes with them. Optional keys: `subspace_estimator: cdiff | lda` (default `cdiff`) and `subspace_W`, a fixed dz × n matrix on s/scale that is never refitted (requested by the IBS-OPES project; Python only, frames still fitted).

**Kernel-sum OPES (0.8.25).** With `ok_cv` (1–4 module CVs) and `ok_cap` the module evaluates B = pref·logaddexp(log p − log Z, log ε) with log p = logsumexp_k(logw_k − ½ Σ_j is_kj (y_j − c_kj)²) directly over every kernel (diagonal widths, no truncation). The whole table — [n, log Z, log ε, pref, K × (c, is, logw)] — is uploaded in one piece, so an update needs no global parameters and a force nested in a `CustomCVForce` only writes its inner clone; `ok_dz` puts a projection y = A·r + b into the table, so it can be set after the Context exists. Validation (`<gpu-host-a>`, 2080 Ti, CUDA double, alanine dipeptide, y = three `combine` projections of six heavy-atom distances, 700 random kernels, capacity 1024, two tables plus an empty one, 8 frames each): energy vs NumPy 1.6 × 10⁻¹⁶ relative, force 0.35 of the float rounding bound, nested == direct bitwise, empty table gives B = pref·log ε and zero force; with `ok_dz` (600 kernels, A written after Context creation and replaced once) energy 2.7 × 10⁻¹⁶ and force 0.39 of the bound. Timing on SERT and a direct comparison with the IBS-OPES TorchForce 3-D module are left to that project (`experiments/2026-12-12_molink_opes3d/RESULTS.md`).

### 11.4 High-dimensional bias evidence

All of it is on analytical potentials (CPU host, overdamped Langevin unless stated) or on alanine dipeptide; no production system and no free-energy claim. Consolidated in [`REPORT_highdim_bias_2026-12-07.md`](REPORT_highdim_bias_2026-12-07.md).

- **Isotropic kernel-sum OPES** (slow double well plus d − 1 fast modes, 3 seeds, 200 ps): kernels 51 / 752 / 2,708 / 3,735 / 3,965 / 3,997 of 4,000 for d = 1–6 — compression fails from d ≥ 4 — and round trips fall from 65 to 31, while ΔG stays within ±2 kJ/mol. With σ = 0.3 on the fast dimensions round trips recover to 63–74 for d = 2–6 (kernels 285–2,853), so the failure is one of metric, not of cost.
- **Low-rank rounds.** Separable 6-D: round trips 33–48 against 19–32 (OPES), 15–24 (PBMetaD) and 59–68 (OPES on the known slow axis). Coupled, rotated 6-D: rank 8 unrotated fails (1–3), rank 32 gives 25–33; global weighted-PCA rotation with streaming EM revives rank 8 (23–38, ΔG sd 1.65); local frames (K = 4 × rank 2, frozen after 50 ps, 10 seeds) give ΔG sd 0.99 / RMS 1.07 with 2,624 parameters against OPES's sd 1.00 / RMS 0.95 with ~52,000. Over 2,000 ps the OPES cost per 10⁶ steps grows from 76 to 501 s (≈ 519k parameters) while the low-rank cost stays flat, and ΔG errors stay within 0.6 kJ/mol for all arms. On potentials B / C / E the low-rank ΔG sd is ~1.4–1.5× OPES's (not significant) with equal or more round trips.
- **Readout as bias** (slow coordinate hidden in 100 tanh readouts of a 10-D system, 5 seeds): overlap with the slow direction 0.88–0.92 in all seeds, also with anharmonic fast dimensions; round trips 35–70 against 69–82 for the oracle and 0–1 unbiased; PCA alone is unstable (one seed fails per variant). The production subspace mode gives round trips 45–59, overlap 0.88–0.93 and post-freeze ΔG RMS 1.01 / 0.57. Reweighting all samples carries a +1.3 to +1.6 kJ/mol bias from the exploration-phase refits, so only post-freeze samples should be used.
- **Slow-subspace bus × ADCG** (10 bath dimensions, kernel never told the slow coordinate): an automatically found dz = 1 subspace gives 14–17 crossings per replica against 13.5–15.6 with the true (x, y) and 1.4–2.1 with all readouts, for rotated and tanh readouts alike — provided a crossing happens before the freeze; with rotated readouts one of three seeds never crossed and failed. dz = 2 gives 3–5, because the unit-sd second direction absorbs the repulsion. The default `cdiff` estimator has overlap 0.72 against LDA's 0.998 on clean two-state data, yet LDA gives only 9–11 crossings on tanh readouts, so the default was not changed.
- **Alanine dipeptide, 40 distance readouts, subspace 2.** Runs end to end through `api.Job` on the native leg (1,000 segments, 960 committed versions) at 5,969 steps/s on `<gpu-host-b>` after the per-CV chain rule (2,579 before), but no φ crossing in 1 ns. A 10 ns run on `<gpu-host-5090>` with a 5 ns freeze never entered αL/C7ax in the readout arm (the unbiased arm entered once, at 2.28 ns, with two L↔R crossings); the bias pushed ψ instead (αR fraction 0.10 → 0.37) at 8,249 against 13,452 steps/s. A longer exploration period is not the fix: the subspace can only learn from state changes that were sampled.
- **Exploration drivers** (hidden slow coordinate plus three decoy double wells, production `LowRankOPESMethod`, 3 seeds): isotropic Gaussian OPES drivers on all readouts or on the top ten principal components do not help — the ε floor caps the total push at the barrier, and on all readouts most configurations sit on the floor with zero gradient. A rotating-slot driver that uses exploration slots only before the freeze is the only one with partial effect (with three decoys, 3 of 6 seeds captured the slow direction; crossings 1/14/1 and 8/1/16 against 33–36 for the oracle). More slots (dz 3, 4) and doubling the barrier to 60 kJ/mol do not help, which rejects the push-budget explanation.

### 11.5 Limitations added in December

- 4 fs HMR: fresh-start runs only and 0.4 ns on PTP1B; sampling equivalence checked on alanine dipeptide (3 × 5 ns per arm), not on a biased production system.
- `lowrank_opes`: not a `composite` component; `api.Job` accepts a single walker; in subspace mode every CV must be non-periodic. No 4090/5090 timing.
- The subspace and bus modes need the slow direction to be sampled before the freeze; on alanine dipeptide they did not cross φ in 10 ns.
- Module 0.8.25 is not the live build; switching it in requires notifying the IBS-OPES project first.
- Toy timings are Python wall clock and say nothing about GPU cost.

## References

1. Tribello, G. A.; Bonomi, M.; Branduardi, D.; Camilloni, C.; Bussi, G. PLUMED 2: New Feathers for an Old Bird. *Comput. Phys. Commun.* **2014**, *185*, 604–613. doi:10.1016/j.cpc.2013.09.018
2. Eastman, P. et al. OpenMM 8: Molecular Dynamics Simulation with Machine Learning Potentials. *J. Phys. Chem. B* **2024**, *128*, 109–116. doi:10.1021/acs.jpcb.3c06662
3. OpenMM Developers. *openmm-torch*. https://github.com/openmm/openmm-torch
4. Invernizzi, M.; Parrinello, M. Rethinking Metadynamics: From Bias Potentials to Probability Distributions. *J. Phys. Chem. Lett.* **2020**, *11*, 2731–2736. doi:10.1021/acs.jpclett.0c00497
5. Barducci, A.; Bussi, G.; Parrinello, M. Well-Tempered Metadynamics. *Phys. Rev. Lett.* **2008**, *100*, 020603. doi:10.1103/PhysRevLett.100.020603
6. Branduardi, D.; Gervasio, F. L.; Parrinello, M. From A to B in Free Energy Space. *J. Chem. Phys.* **2007**, *126*, 054103. doi:10.1063/1.2432340
7. Coutsias, E. A.; Seok, C.; Dill, K. A. Using Quaternions to Calculate RMSD. *J. Comput. Chem.* **2004**, *25*, 1849–1857. doi:10.1002/jcc.20110
8. Yeh, C. Y. et al. A Conserved Local Structural Motif Controls the Kinetics of PTP1B Catalysis. *J. Chem. Inf. Model.* **2023**, *63*, 4115–4124. doi:10.1021/acs.jcim.3c00286
