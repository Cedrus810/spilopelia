# openmm-ES status (updated 2026-10-16)

The design baseline is `OpenMM_ES_Plan_v0.3.md`. This page gives the current position and pointers only. Conclusions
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
| 3: WT-MetaD (path B) + multiple walkers | **almost done**: single- and multiple-walker strict/async WT-MetaD done (opus reviews: single walker 1 P0 + 1 P1, multiple walkers 4 P1, all fixed with tests). **Left: backpressure / buffer overflow** (§10 Phase 3 item 5) | `experiments/2026-10-16_phase3/RESULTS.md`, contract §5–§6, protocol (esc.v2, §7) |
| 4 / 4.5 / 5 | not started | — |

**Decisions (design doc §0.1.1).**
- **D1:** hill timing = PLUMED.
- **D2:** several walkers share one Sidecar; ZeroMQ replaces MPI.
- **D3:** the Sidecar state lives in the MD checkpoint, and the Sidecar work dir is on `/dev/shm`.
- `plumed benchmark` is not a performance baseline.
- Cross-node walkers (`tcp://`) are deferred until there is a machine for them (181/183 later).

## What the code can do (`src/om_sampling`)

**Declaring CVs and biases** (`spec/`, YAML or dicts):
- CVs: distance, angle, torsion, COM / geometric centres (also across molecules), COMBINE.
- Static biases: harmonic, upper / lower walls, umbrella window grids, time-dependent restraints (`update_schedule`).
- MetaD: `kind: metad` (PLUMED METAD + `GRID_*`).

**Path A** (`PathABias`): one TorchForce for all CVs and static biases. κ and at are global parameters; CUDA Graphs
work.

**Path B MetaD** (`PathBMetaD`): a CustomCVForce over one TorchForce per CV, with a periodic table that the Sidecar fills.

**Runners** (`runtime/openmm_torchforce.py`):
- `SegmentRunner`: segments on a fixed grid; CV readout; versioned commits; checkpoint/resume (bitwise).
- `SidecarRunner`: the same, with the targets coming from the Sidecar.
  - strict / async modes.
  - MetaD commits one step after the boundary (D1).
  - A resume or extension is bitwise equal to the uninterrupted run (strict).

**Sidecar** (`sidecar/`, protocol `esc.v2`):
- A separate process with a method lane and an analysis lane.
- Methods: `schedule`, `metad`, `probe` (tests only).
- Its state travels in `CHECKPOINT_DONE` into the MD's `state.json`.
- Its logs are written in `/dev/shm` and mirrored to `<outdir>/sidecar/`.

**Multiple walkers** (`sidecar/multi.py`, `runtime/multiwalker.py`):
- `sidecar: {walkers: N}`; the walkers are separate MD processes started by the launcher.
- strict = PLUMED WALKERS_MPI rounds (identical hills vs `plumed driver --multi`).
- A walker crash or a Sidecar crash, followed by a rerun of the same command, is bitwise equal to the uninterrupted
  run.

**Offline checks** (`diagnostics/`):
- `plumed_driver.py`: CV / bias / force comparison on frames; METAD replay of a CV series, one walker or WALKERS_MPI.
- `native_mirror.py`: the native OpenMM version of a config (mixed-precision noise, T_native).

**Examples** (`examples/`, no user TorchScript), smoke-tested only:
- `ala2_phi_psi/umbrella.py` + `configs/ala2_umbrella.yaml`: 2 windows.
- `wtmetad_single_walker/wtmetad.py` + `configs/ala2_wtmetad.yaml`:
  - one walker: 20 000 → 20 250 → 30 000 steps;
  - `--walkers 3`: 5000 → 8000 steps.

**How to run:** `PYTHONPATH=src` (the package is not installed). Test commands and durations are in the project-root
`CLAUDE.md`.

## Open items (in order)

1. **Phase 3, last item: backpressure and a buffer-overflow test** (§10 Phase 3 item 5; design §5.4).
   - Today the Sidecar queues and the MD pending buffer are unbounded.
2. **Phase 0 performance ledger** on a 4090/5090.
   - Measure: T_base / T_native / T_torchA / T_torchB, ms/step with graphs, nsys.
   - Also measure: sync points per step, D2H/H2D bytes per step, CV forward vs backward cost.
   - The method is in §12. The card is the user's call.
3. **Optional long GPU jobs** (each needs a reported plan first):
   - ala2 2D umbrella, 144 windows × 1 ns, with WHAM/MBAR (pymbar 4.2.0 is installed);
   - a longer ala2 WT-MetaD run, with its FES compared against the umbrella FES.
4. **Commits.** The user commits.
   - Phases 0–2: draft written (`.commit_drafts/2026-10-16_0856_phase0-2_runtime_sidecar.md`).
   - Phase 3: no draft yet. It is written once the user confirms.
5. **Deferred (user 2026-10-16):** walkers on several nodes (`tcp://`), when 181/183 are available for it.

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
- Periodic CVs on [−π, π] only.
- One MetaD bias, 1–3 CVs.
- `pace` = `segment_steps × update_stride`.
- The MD force is OpenMM's table spline, not PLUMED's grid spline (difference quantified in contract §5).
- `state.json` grows with the hills and holds two tables (373 KB for a 101² grid and 60 hills); this will be expensive
  for 3D grids.

**Sidecar limits.**
- No backpressure: queues and the pending buffer are unbounded.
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
- path B with non-periodic tables;
- path B with CVs spanning molecules;
- NPT on path B;
- large systems.
