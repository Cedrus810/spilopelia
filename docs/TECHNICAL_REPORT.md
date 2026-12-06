# Spilopelia Technical Report

**GPU-resident collective variables and bias forces for enhanced sampling in OpenMM**

Technical report, 6 December 2026 · native module `ost_geom_bias` **0.8.22** · Python package `om_sampling`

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
- Tests: `PYTHONPATH=src:/path/to/molink python -m pytest tests/<group> -p no:cacheprovider`, or `tests/run_matrix.sh {cpu|plumed|gpu|crash|all}`. The native suite (`tests/molink`) passed 208 tests at 0.8.16–0.8.18 and 209 tests (2 skipped) at 0.8.19.
- Jobs run through `om_sampling.runtime.api.Job` (YAML configs in [`configs/`](../configs/), examples in [`examples/`](../examples/)); the benchmark/parity framework is `om_sampling.bench`, free-energy post-processing `om_sampling.analysis.opes_dg`.
- A frozen software release (code commit, native module and MOLINK builds, environment inventory, inputs and figure data) will accompany the preprint.

## 10. Next steps

See [`ROADMAP_v2_2026-11-29.md`](ROADMAP_v2_2026-11-29.md): v1.1 stabilizes the production runtime (R5 runtime acceptance, extending GPU tables / binary checkpoints, merging same-frequency composite forces, lighter boundary readouts); v2.0 targets heavy explicit-solvent CVs — multiple-time-step integration, a SERT water-bridge CV and frozen neural CVs on shared native features — measured against the unbiased throughput they retain.

## References

1. Tribello, G. A.; Bonomi, M.; Branduardi, D.; Camilloni, C.; Bussi, G. PLUMED 2: New Feathers for an Old Bird. *Comput. Phys. Commun.* **2014**, *185*, 604–613. doi:10.1016/j.cpc.2013.09.018
2. Eastman, P. et al. OpenMM 8: Molecular Dynamics Simulation with Machine Learning Potentials. *J. Phys. Chem. B* **2024**, *128*, 109–116. doi:10.1021/acs.jpcb.3c06662
3. OpenMM Developers. *openmm-torch*. https://github.com/openmm/openmm-torch
4. Invernizzi, M.; Parrinello, M. Rethinking Metadynamics: From Bias Potentials to Probability Distributions. *J. Phys. Chem. Lett.* **2020**, *11*, 2731–2736. doi:10.1021/acs.jpclett.0c00497
5. Barducci, A.; Bussi, G.; Parrinello, M. Well-Tempered Metadynamics. *Phys. Rev. Lett.* **2008**, *100*, 020603. doi:10.1103/PhysRevLett.100.020603
6. Branduardi, D.; Gervasio, F. L.; Parrinello, M. From A to B in Free Energy Space. *J. Chem. Phys.* **2007**, *126*, 054103. doi:10.1063/1.2432340
7. Coutsias, E. A.; Seok, C.; Dill, K. A. Using Quaternions to Calculate RMSD. *J. Comput. Chem.* **2004**, *25*, 1849–1857. doi:10.1002/jcc.20110
8. Yeh, C. Y. et al. A Conserved Local Structural Motif Controls the Kinetics of PTP1B Catalysis. *J. Chem. Inf. Model.* **2023**, *63*, 4115–4124. doi:10.1021/acs.jcim.3c00286
