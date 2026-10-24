# openmm-ES status (updated 2026-10-22)

The design baseline is `OpenMM_ES_Plan_v0.3.md`. Taking over? Start with `docs/HANDOVER_2026-10-22.md` (then the code
map in `docs/HANDOVER_2026-10-17.md`). This page gives the current position and pointers only. Conclusions
and evidence live in each experiment's `RESULTS.md`, and semantics live in `docs/physics_contract.md` and
`docs/protocol.md`.

## Where we are

All results so far are correctness results on 181 (2080 Ti). No performance number exists yet (§12: measure on a
4090/5090).

| Phase (§10) | Status | Evidence |
|---|---|---|
| 0: versions, path A, `plumed driver`, native numerics | ✅ done | `experiments/2026-10-15_phase0_pathA/RESULTS.md` |
| 0: G0 (mandatory gate for path B) | ✅ passed | `experiments/2026-10-15_G0/RESULTS.md` |
| 0: performance ledger | ❌ not measured (the 181 GPU was busy with other jobs; the conclusions need a 4090/5090 anyway) | — |
| 1: Torch CV/Bias library + path A runtime | ✅ done | `experiments/2026-10-15_phase1/RESULTS.md`, contract §1–§3 |
| 2: Sidecar + ZeroMQ | ✅ done (opus review: 1 P0 + 4 P1 fixed) | `experiments/2026-10-16_phase2/RESULTS.md`, contract §4, protocol |
| 3: WT-MetaD (path B) + multiple walkers | ✅ done (correctness): single- and multiple-walker strict/async WT-MetaD (opus reviews: single walker 1 P0 + 1 P1, multiple walkers 4 P1, all fixed with tests); backpressure (D4, 2026-10-18) done, tested on 180; the two PLUMED replay tests re-run on 181 on 2026-10-19 and pass (`experiments/2026-10-19_nonperiodic_tables/RESULTS.md`, Regression) | `experiments/2026-10-16_phase3/RESULTS.md`, `experiments/2026-10-17_phase3_backpressure/RESULTS.md`, contract §5–§6, protocol (esc.v2, §5, §7) |
| 4 | started: fixed-pair coordination/contacts/contact-map components, input subset and small examples (CPU correctness); **path B non-periodic tables (2026-10-19, user decisions N1–N4): MetaD on non-periodic CVs incl. PLUMED INTERVAL, outside-grid stop, verified vs PLUMED, Reference and CUDA**; RMSD/PATHMSD CVs (2026-10-19); **OPES_METAD (2026-10-20, P1–P4: fixed σ, one walker, path B table; O-V1–O-V4 + GPU smoke)**; ML-CV and GPU/performance acceptance remain open | `experiments/2026-10-18_phase4_initial/RESULTS.md`, `docs/phase4_initial.md`, `experiments/2026-10-19_nonperiodic_tables/RESULTS.md`, `docs/design_nonperiodic_tables.md`, `experiments/2026-10-19_rmsd_path/RESULTS.md`, `experiments/2026-10-20_opes/RESULTS.md`, `experiments/2026-10-20_opes_fes/RESULTS.md`, contract §5.1 |
| 4.5 / 5 | not started | — |

**Decisions (design doc §0.1.1).**
- **D1:** hill timing = PLUMED.
- **D2:** several walkers share one Sidecar; ZeroMQ replaces MPI.
- **D3:** the Sidecar state lives in the MD checkpoint, and the Sidecar work dir is on `/dev/shm`.
- `plumed benchmark` is not a performance baseline.
- Cross-node walkers (`tcp://`) are deferred until there is a machine for them (181/183 later).
- **D4 (2026-10-17):** backpressure = the MD blocks at its checkpoints, nothing is dropped; async one walker: Sidecar at most K = 1 checkpoints behind; async + Sidecar gone → stop at the next checkpoint (protocol §5).

## What the code can do (`src/om_sampling`)

**Declaring CVs and biases** (`spec/`, YAML or dicts):
- CVs: distance, angle, torsion, COM / geometric centres (also across molecules), COMBINE;
  coordination and weighted explicit contacts, with contact-map scalar components (`cv.contact_map`);
  RMSD (optimal / simple, weights, PLUMED PDB references) and PATHMSD s / z (`cv.path_cv`).
- Static biases: harmonic, upper / lower walls, umbrella window grids, time-dependent restraints (`update_schedule`).
- MetaD: `kind: metad` (PLUMED METAD + `GRID_*`; periodic or non-periodic CVs, optional 1D `interval` = PLUMED INTERVAL).
- eABF: `kind: eabf` + Sidecar method `eabf` (subsampled eABF + CZAR, one CV, one walker; `PathBEABF` adds the
  dummy pair; contract §5.2).
- OPES: `kind: opes_metad` + Sidecar method `opes` (PLUMED OPES_METAD, fixed SIGMA, one walker; the MD gets V on a user
  grid through the same `PathBMetaD` table; contract §5.1).
- `spec.parse_plumed` / `load_plumed`: strict single-line subset for basic geometric CVs, COMBINE and static biases;
  unsupported actions/keywords fail with line numbers. Supported syntax and pair cutoff definition: `docs/phase4_initial.md`.

**Path A** (`PathABias`): one TorchForce for all CVs and static biases. κ and at are global parameters; CUDA Graphs
work.

**Path B MetaD / OPES** (`PathBMetaD`): a CustomCVForce over one TorchForce per CV, with a table (periodic or
non-periodic, clamped) that the Sidecar fills (method `metad` or `opes`).

**Runners** (`runtime/openmm_torchforce.py`):
- `SegmentRunner`: segments on a fixed grid; CV readout; versioned commits; checkpoint/resume (bitwise).
- `SidecarRunner`: the same, with the targets coming from the Sidecar.
  - strict / async modes.
  - MetaD commits one step after the boundary (D1).
  - A resume or extension is bitwise equal to the uninterrupted run (strict).

**Sidecar** (`sidecar/`, protocol `esc.v2`):
- A separate process with a method lane and an analysis lane.
- Methods: `schedule`, `metad`, `opes` (one walker), `eabf` (one walker), `probe` (tests only).
- Its state travels in `CHECKPOINT_DONE` into the MD's `state.json`.
- Its logs are written in `/dev/shm` and mirrored to `<outdir>/sidecar/`.

**Multiple walkers** (`sidecar/multi.py`, `runtime/multiwalker.py`):
- `sidecar: {walkers: N}`; the walkers are separate MD processes started by the launcher.
- strict = PLUMED WALKERS_MPI rounds (identical hills vs `plumed driver --multi`).
- A walker crash or a Sidecar crash, followed by a rerun of the same command, is bitwise equal to the uninterrupted
  run.

**Offline checks** (`diagnostics/`):
- `plumed_driver.py`: CV / bias / force comparison on frames; METAD replay of a CV series, one walker or WALKERS_MPI;
  OPES_METAD replay (`opes_replay`: KERNELS, components, final STATE).
- `native_mirror.py`: the native OpenMM version of a config (mixed-precision noise, T_native).

**Examples** (`examples/`, no user TorchScript), smoke-tested only:
- `harmonic_distance/run.py`, `sidecar_restart/run.py`: self-contained two-particle Reference examples with clean
  checkpoint extension; evidence in `experiments/2026-10-18_phase4_initial/RESULTS.md`.
- `analytic_models/run.py`: harmonic and double-well Cartesian models with exact x-marginal FES exports;
  reusable models in `src/om_sampling/models/`. No ensemble/rate acceptance claimed.
- `ala2_phi_psi/umbrella.py` + `configs/ala2_umbrella.yaml`: 2 windows.
- `wtmetad_single_walker/wtmetad.py` + `configs/ala2_wtmetad.yaml`:
  - one walker: 20 000 → 20 250 → 30 000 steps;
  - `--walkers 3`: 5000 → 8000 steps.

**How to run:** `PYTHONPATH=src` (the package is not installed). Test commands and durations are in the project-root
`CLAUDE.md`.

## Open items (in order)

Done since 2026-10-19, for reference (details in the RESULTS files):
- path B non-periodic tables (N1–N4) and V6 (WT-MetaD FES = exact within statistics, 2026-10-19);
- RMSD / PATHMSD CVs (2026-10-19; freeze strips `.detach()`, contract §1.2);
- OPES_METAD per `docs/design_opes.md` P1–P4 (2026-10-20): O-V1 vs `plumed driver` (7 parameter sets, merge
  decisions identical), O-V2 table vs direct sum (stated difference, contract §5.1), O-V3 runner (strict and resume
  bitwise), O-V4 FES on 183 (RMSE 0.028 kJ/mol, rms z 0.81; the table difference ≤ 0.016 kJ/mol at FES level),
  ala2 GPU smoke.

Open:
1. **Restrained string + minimal orchestrator** (design §7.4, §7.6 P2): `docs/design_string.md`, S1–S6 decided
   2026-10-20; started 2026-10-21 ("可以往下做"). Step 1 done: numerical core + S-V1
   (`experiments/2026-10-21_string/RESULTS.md`; finding: linear-interpolation reparametrization leaves a first-order
   (∇U)⊥ in steep curved parts, confirmed; saddles / barrier second order). Steps 2–3 done: metric readout, `multi.py` per-walker
   targets / every-sample hook, method `string`; S-V4 (strict == in-process reference bitwise, walker and Sidecar crash
   resume bitwise) passes. **S-V2 run 2026-10-22 (181, 16 images × 150 iterations, user-confirmed parameters):** the
   string converges to the W_κ MEP (max normal offset 0.0047 nm vs 0.050 nm for the U-MEP; plateau from iteration ≈ 75,
   later than planned); profile = trapezoid of exact ∇W_κ within SE (barrier 22.90 ± 0.46 vs 23.17); the small path
   offsets looked significant with the block SE (rms z ≈ 2.9), but **T1 offline (2026-10-22)**: the mean force at the
   logged centres shows no bias (rms z 1.15 over 32 components) and the offsets fit the force noise propagated through
   the soft normal modes (interior χ² 11.2 / 14; the block SE is ≈ 2× too small)
   (`experiments/2026-10-21_string/RESULTS.md` S-V2 and T1). Handover: `docs/HANDOVER_2026-10-22.md`.
   **Todo (user plan 2026-10-22, in this order; keep the current algorithm until the S-V2 offset is explained):**
   - **T1. Locate the S-V2 offset: separate sampling from the string update.** Freeze 4 representative centres and
     measure the mean force directly against the quadrature value; first bounded budget: 4 independent seeds per
     centre, 20 ps each. Next step by outcome (one factor at a time):
     - mean force at fixed centres also biased → check time step, equilibration, averaging window;
     - fixed centres consistent, only the moving string is off → check drift from sampling noise passing through the
       nonlinear reparametrization;
     - offset direction differs between seeds → first check finite sampling and not-yet-relaxed slow modes.
     The user's offline checks on the existing logs (centre hand-over consistent between iterations; metric − I/12 ≈
     1e-17; with a fixed normal projection and the ends excluded the interior offset still has rms z ≈ 2.5; the reference
     already uses the same N, h and linear reparametrization; ≈ a dozen effective independent samples on the plateau)
     are recorded here as given.
     **Offline version done 2026-10-22** (RESULTS T1): no mean-force bias; offsets consistent with sampling noise
     through the soft modes (third row). Independent-seed confirmation (frozen centres or string replicas) not run.
     Claude's notes (pending the user's decision): (a) the existing `string.jsonl` already allows a zero-cost version of
     this check: per iteration and image, measured κ(z − ⟨θ⟩) vs the exact ∇W_κ(z) by quadrature at that same z,
     averaged over the plateau (≈ 225 ps of samples per image); (b) size the frozen-centre runs from the measured SE:
     the offset δ ≈ 0.002–0.005 nm corresponds to a ⟨θ⟩ shift of only (H⊥/κ)·δ, and 4 × 20 ps may not resolve it.
   - **T2. S-V3 (`experiments/2026-10-21_string/SV3_PLAN.md`, to be revised): make the reference exact first, then run
     the wrong-metric negative control as a real MD run.** The code's r is the 3D distance while the reference uses the
     2D cylindrical radius: compute the reference by quadrature on the actual 3D model, including the restrained mean
     force and the restrained mean metric. Then compare actual runs with the correct and the wrong metric (needs a
     metric option in `StringMethod`, default unchanged). Judge mainly by path position (the two references differ by
     ≈ 0.064 nm, the barriers by only ≈ 0.1 kJ/mol). Target: metric-weighted mean force tangential to the path ([M06]).
     **Done 2026-10-22** (RESULTS "S-V3"): exact 3D reference, `fixed_metric` option + test; runs on 181 (readout metric
     300 iterations, wrong metric 150): each string converges to its own metric's MFEP (rms 0.0011 / 0.0027 nm) and is
     10–20× farther from the other (references 0.064 nm apart, barriers 0.1 kJ/mol apart). Open: offsets 0.0025–0.0036
     nm at images 12–13 judged only by the (too small) block SE; T1-style propagated SE not run for S-V3. The two runs
     share seeds (`sv3_case.setup`), so they are not independent replicas; independent replicas (T1 too) need a seed
     option.
     Claude's note: keep the stiff z confinement (kz 60000) as well; with kz 60 the particle reaches the axis
     (ρ → 0) with non-negligible probability at r ≈ 0.3 nm, where φ is undefined and ⟨1/ρ²⟩ diverges.
   - **T3. S-V5 GPU engineering check (independent of T1/T2):** 4 ala2 images, short runs; forces and metric with CUDA
     Graphs on/off, per-image centre dispatch, periodic unwrap, checkpoint + resume in a new process; then a 16-image
     deployment. These checks prove neither path convergence nor a performance gain.
     **First smoke 2026-10-22** (`experiments/2026-10-22_string_ala2/RESULTS.md`): 4 images on CUDA run end to end,
     centre dispatch correct, metric readout CUDA = CPU = finite differences; h must come from the minimized structure
     (the raw crd is fully extended, M 2× smaller). **All four checks done 2026-10-22**: forces graphs on = off
     bitwise; branch-cut crossing handled; resume in a new process bitwise equal (with DeterministicForces; the
     start-up minimizer is not reproducible on CUDA); 16 images on one 2080 Ti run (6 GB, GPU 49 % busy).
2. **ABF family (design §7.3; user 2026-10-20: yes):** start with ②-a subsampled eABF / CZAR on path B with an
   extended variable (the λ pair construction from smoke 3). Proposal `docs/design_abf.md` (2026-10-20); the user
   decided A1–A6 as proposed; **implemented 2026-10-20 (correctness): A-V1 estimators, A-V2 forces, A-V3 runner
   bitwise, A-V5 ala2 GPU smoke** (`experiments/2026-10-20_eabf/RESULTS.md`, contract §5.2). A-V4 done (183, 32 × 48 ns,
   `experiments/2026-10-20_eabf_fes/RESULTS.md`): CZAR FES = exact within statistics (RMSE 0.020 kJ/mol, rms z 0.50,
   resolution 0.11 kJ/mol); naive ABF deviates up to 4.8 kJ/mol, shown to be the finite-κ smoothing (= A_λ within SE).
   Open:, 2D (Poisson integration). Found: the local PLUMED has no DRR action (boost_serialization off), so design
   §7.3's PLUMED oracle is not available as built.
   **ML-CV (user 2026-10-20):** will come from another project and be connected later; no training here.
   Replica exchange (not in design §7) was proposed and not taken up.
3. **Small follow-ups, each the user's call:**
   - OPES: the bias estimate −V/(1−1/γ) deviates up to 1.0 kJ/mol at U ≈ 20–30 in O-V4 (saturation / ε / finite σ;
     not attributed); MetaD V6 has the analogous 0.56 kJ/mol (finite σ suspected). A BARRIER/σ series would attribute it.
   - OPES next scope (P2 deferred): several walkers, adaptive σ, EXPLORE.
   - Non-periodic tables: edge-cell accuracy (extend the MD table a few nodes beyond the grid).
4. **Phase 0 performance ledger** on a 4090/5090 (the 5090 node `fulda` is used only when the user says so, global
   rules §3; sm_120 untested, smoke first).
   - Measure: T_base / T_native / T_torchA / T_torchB, ms/step with graphs, nsys; sync points per step, D2H/H2D bytes
     per step, CV forward vs backward cost; RMSD Jacobi kernel count; pair CVs on CUDA Graphs.
   - The method is in §12. The card is the user's call.
5. **openmm-ml (ML potentials) + our biases** (user 2026-10-20: add to the todo; not started, untested). openmm_dev
   already has openmmml 1.6, mace-torch 0.3.16, NNPOps (read-only check). openmm-ml wraps the model as a TorchForce
   in the System (`openmmml/models/macepotential.py:52, :228`); our biases are Forces added to a given System, so
   `MLPotential(...).createSystem / createMixedSystem` + `PathABias` / `PathBMetaD` should work without code changes
   [inference]. To check first (smoke, plan before anything long):
   - an ML TorchForce and our TorchForces (CUDA Graphs) in one Context;
   - determinism: the strict bitwise resume relies on deterministic forces; an ML model on CUDA may not be, then the
     resume guarantee becomes statistical;
   - model weights available on 181 (e.g. MACE-OFF) — not checked; nothing is downloaded or installed by Claude;
   - the performance argument changes: with an ML potential the MD step dominates, the CV/bias share is small; the
     gain is no per-step CPU round trip and every bias method on ML potentials.
6. **Optional long GPU jobs** (each needs a reported plan first):
   - ala2 2D umbrella, 144 windows × 1 ns, with WHAM/MBAR (pymbar 4.2.0 is installed);
   - a longer ala2 WT-MetaD / OPES run, with its FES compared against the umbrella FES.
7. **Commits** (the user commits; drafts in `.commit_drafts/`, in this order): Phases 0–2, Phase 3, backpressure
   (`2026-10-18_0152`), non-periodic tables + V6 (`2026-10-19_1844`), RMSD (`2026-10-19_2051`; `tests/metad` re-run
   2026-10-20, 45 passed). No draft yet for OPES (user 2026-10-20: commits later).
8. **Deferred (user 2026-10-16):** walkers on several nodes (`tcp://`).

## Known caveats (details in the RESULTS files and the contract)

**Correctness facts.**
- **Cross-molecule CVs need the minimum image.** CUDA wraps whole molecules back into the box; the library applies the
  minimum image by default.
- **Restart only through `createCheckpoint` / `loadCheckpoint`.** A repeated `setPositions` with identical
  coordinates changes a DeterministicForces trajectory.
- **The native `CustomCVForce` is no double-precision reference.** In double precision it differs from PLUMED by up
  to 3.4e-7, so double comparisons go against PLUMED.
- **The ensemble test has little power against a missing r² Jacobian** (5.0σ at most).

**MetaD limits.**
- Periodic CVs need the grid [−π, π]; non-periodic CVs: the table argument is clamped to the grid (or interval), a
  readout outside the grid stops the run (`CVOutsideGridError`); no mixing of periodic and non-periodic CVs in one bias.
- Non-periodic tables: in the two cells at each grid edge the MD force is less accurate than PLUMED's (natural spline
  end, dV/ds error up to ~5 % of max |dV/ds| in V4); keep walls away from the edges (contract §5).
- One MetaD (or OPES) bias, 1–3 CVs.
- OPES: the MD force is the table spline of V; in unexplored regions it differs from PLUMED's force by up to the force
  scale (and PLUMED's force there is not −dV/ds either); in sampled regions ≤ 3 % of max |dV/ds| on the tested grid
  (contract §5.1).
- `pace` = `segment_steps × update_stride`.
- The MD force is OpenMM's table spline, not PLUMED's grid spline (difference quantified in contract §5).
- `state.json` grows with the hills and holds two tables (373 KB for a 101² grid and 60 hills); this will be expensive
  for 3D grids.

**Sidecar limits.**
- Backpressure (D4): async one walker waits at a checkpoint when the Sidecar is > K (default 1) checkpoints behind; a Sidecar gone for good stops an async run at the next checkpoint (rerun to resume). Analysis samples are never dropped.
- No local fallback.
- In strict mode the analysis lane gates checkpoints.
- A killed Sidecar leaves its `/dev/shm` work dir; a clean end removes it.

**Several walkers.**
- A walker crash stops the whole job; resume by rerunning the same command.
- async multi-walker runs are not bitwise reproducible after a crash or relaunch (every hill once, but the order may
  differ).
- Tested with up to 3 walkers on one node.

**NFS.** The MD checkpoint is written to NFS. Since esc.v2 the Sidecar no longer writes to NFS on a sync path (before
that: 1.4 s per small write on the loaded NFS).

**Reference/CPU platform.** TorchForce costs about 300 µs/step there: fine for analytic-model tests, not a
performance number.

**Not covered yet:**
- New pair CVs on GPU / CUDA Graphs; sparse-neighbour scaling; full CV semantic identity on resume.
- path B with CVs spanning molecules: one 2000-step GPU smoke only (2026-10-19);
- non-periodic MetaD with 2–3 CVs in a full run (grid level only);
- FES-level checks beyond V6 / O-V4 (1D analytic double well, strict, one walker): async, several walkers, 2D;
- NPT on path B;
- large systems.
