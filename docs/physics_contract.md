# Physics contract (OpenMM_ES_Plan_v0.3.md §5.3, §11)

This file fixes the semantics that every runtime and backend must reproduce. Each entry gives the evidence it rests on.

| § | Content | Phase |
|---|---|---|
| 1 | CV conventions | 1 |
| 2 | Static bias conventions | 1 |
| 3 | Parameter versions, commit timing, segment grid, restart, CV readout | 1 |
| 4 | Sidecar timing: update boundaries, strict / async, failures | 2 |
| 5 | MetaD on path B: PLUMED semantics, hill timing (decision D1), table interpolation | 3 |
| 6 | Multiple walkers (decision D2) | 3 |

The message-level rules are in `docs/protocol.md`; the decisions D1–D3 are in design doc §0.1.1.

## 1. CV conventions (Phase 1, `src/om_sampling/spec/cv.py`)

| Item | Contract | Evidence |
|---|---|---|
| Atom indices | 0-based (OpenMM). PLUMED is 1-based; `diagnostics/plumed_driver.py` converts | `tests/plumed_driver` |
| distance | \|p₁ − p₀\|, nm | numpy / PLUMED DISTANCE |
| angle | angle at the middle point between p₀−p₁ and p₂−p₁, [0, π] rad | PLUMED ANGLE (3 atoms) |
| torsion | (−π, π] rad, periodic, PLUMED TORSION sign convention | G0 (1.2e-11 rad), Phase 1 (5.1e-13) |
| combine | Σ cᵢ·diff(xᵢ, pᵢ)^nᵢ; diff wraps periodic arguments; output non-periodic; arguments must be geometric CVs (no nesting) | PLUMED COMBINE `PERIODIC=NO` |
| group point | mass-weighted center (COM) by default, or geometric center (`center: geometric`, = CENTER) | PLUMED COM / CENTER with `--mc` masses |
| PBC (`pbc: true`, the default) | minimum image for vectors between points. Group atoms are unwrapped relative to the group's first atom; PLUMED chains consecutive atoms instead. The two agree when the group spans less than half a box | image-invariance test; PLUMED. Ignored for non-periodic Systems |

**Why cross-molecule CVs need the minimum image:** the CUDA platform passes TorchForce coordinates that have been wrapped back into the box per molecule. See smoke 4 (`experiments/2026-10-15_ala2_smoke`).

## 2. Bias conventions (`src/om_sampling/spec/bias.py`)

With d = diff(s, at):

| Kind | Energy | PLUMED |
|---|---|---|
| harmonic | ½·κ·d² | RESTRAINT (SLOPE = 0) |
| upper_wall | κ·((d + offset)/eps)^exp when d + offset > 0 | UPPER_WALLS |
| lower_wall | κ·(−(d − offset)/eps)^exp when d − offset < 0 | LOWER_WALLS |

**Global parameters:**
- κ and at are OpenMM global parameters named `<bias>_<kappa|at>_<cv>`.
- exp, eps and offset are constants of the module.

## 3. Parameter versions and timing (path A, `runtime/openmm_torchforce.py`)

**Commit point.** All parameter changes happen between `integrator.step(n)` calls, at the boundary step b = context step count.

**Which version governs which steps.** The version committed at boundary b governs steps (b, b+n]. This holds with CUDA Graphs on as well, with no one-step lag.
- Evidence: path A test C. The timeline with a one-step-late switch differs by 1.3e-2 nm at the first boundary, while graphs on vs off differs by only 5.4e-7 there.
- Same result for path B table commits (G0 item 4b).

**Version numbers.** Monotonic integers, no hashes.
- Version 0 is the initial parameter set, including the schedule value at the start step.
- Each boundary at which any parameter changes increments the version.
- Every version is recorded in `bias_versions.jsonl` as `{version, step, parameters}`.

**`colvar.dat` rows.** Each row at step b holds `step time_ps bias_version cv...`, where bias_version is the version in force when the CVs of R_b are read: for path A the version that governed (b − n, b]; with the MetaD lag-1 commit (§5) the one that governed (b − n + 1, b + 1], i.e. the version used for the force at R_b. The row at the start step holds the initial version.

**Segment grid.** Segment boundaries lie on start_step + k·n, where start_step is the step of the fresh start
(checkpointed). A run whose total is off this grid ends with a short segment; the next `run()` first completes it back
to the grid (since 2026-10-16, review P1-1; before, every later boundary stayed shifted). A short segment exists only
at the end of a `run()`.

**Schedules (`update_schedule`).**
- The value at step t is linear interpolation between knots, held constant outside them. This is the same as PLUMED MOVINGRESTRAINT.
- It is evaluated at boundary b, so the value is piecewise constant over segments: (b, b+n] uses value(b).
- With n = 1 this is MOVINGRESTRAINT exactly. With n > 1 it is a different (piecewise-constant) protocol; state n with the results.

**Restart.**
- Uses `Context.createCheckpoint` / `loadCheckpoint` plus `state.json` (step, version, parameters, checkpoint file name). Rows and versions written after the checkpoint are truncated on resume.
- Same platform, DeterministicForces: the resumed run is bitwise identical to the uninterrupted run, including colvar and versions (`tests/restart`).
- `setPositions` / `setState` is not used. Repeating `setPositions` with identical coordinates changes a DeterministicForces trajectory (path A side finding).

**CV readout (§5.5).**
- At each boundary: `getState(getPositions=True)`, then the same CVSet graph in float64 on `readout_device`.
- Each readout is a synchronization point. Its cost scales with 1/n.

## 4. Sidecar timing (Phase 2, `runtime/openmm_torchforce.py` `SidecarRunner`, protocol in `docs/protocol.md`)

**What the Sidecar sees.** At every boundary b the MD sends `(step b, time, bias_version_used, cv)`. Here
`bias_version_used` is the version in force when the CVs of R_b are read, the same as the colvar row (§3). The CVs
are the §5.5 readout: the same CVSet graph in float64.

**Update boundaries.**
- The update boundaries are the start of a fresh run and every update_stride-th segment boundary after it.
- They are counted in segments on the segment grid (§3), and the counter is checkpointed. A start step that is not a
  multiple of n therefore changes nothing (`tests/sidecar` test 6).
- The boundary at the end of a short last segment is off the grid and does not advance the counter. It is an update
  boundary only for path A with update_stride = 1 (the schedule is then applied at every boundary, as in the local
  runner); for MetaD it never is, so hills stay on the PACE grid when such a run is extended
  (`tests/metad` `test_short_segment_extension`).
- The MD flags them in the sample, and the Sidecar sends a target parameter set (`RESULT`) for these samples only.
- With update_stride = 1, every boundary is an update boundary, exactly as in the local runner.

**strict (default).**
- At an update boundary b the MD waits for RESULT(b) and commits it before the next segment. So the target computed
  from the sample at b governs (b, b + n], the same rule as §3.
- For the `schedule` method, the target is the same `BiasSpec.scheduled_values(b)` that the local runner uses. The
  run therefore reproduces the local Phase 1 run bitwise (evidence below).
- The start (READY + initial RESULT = version 0) and every checkpoint are also sync points. The MD checkpoint is
  written only after the Sidecar checkpoint at the same step (joint checkpoint).

**async-lagged.**
- At each boundary b the MD commits the newest RESULT received so far, computed from a sample p ≤ b (normally
  p < b; p = b only if the reply beats the drain), and records `produced_at_step = p`. The version committed at b
  still governs (b, b + n].
- This is a different protocol from strict (v0.3 §5.3). Results must state the mode and the lag.
- Sync points are only the start and the final checkpoint (with several walkers also every checkpoint, §6).

**Version records** in sidecar mode add `update_id` (the Sidecar's monotonic target counter) and `produced_at_step`.
Version numbers are still assigned by the MD.

**Failures** (§5.4):
- **Slow or paused Sidecar.**
  - strict: the MD waits; each wait is logged in `sidecar_sync.jsonl`.
  - async: the MD keeps the last committed version.
- **Crashed Sidecar that the MD launched.** The MD relaunches it, the Sidecar rolls back to its last checkpoint, and
  the MD replays every message after it. In strict mode the outcome is identical to an undisturbed run, and a
  replayed RESULT that differed from the first one would raise `SidecarStateConflict`. In async mode a replay may
  produce another target (several walkers: another arrival order); it is accepted.
- **No relaunch left.**
  - strict: `SidecarError`.
  - async: the MD continues without the Sidecar and keeps every unacknowledged message in `state.json`.

**Restart.** `state.json` adds the Sidecar checkpoint `(step, seq)` it is consistent with **and that checkpoint's
state** (protocol esc.v2, decision D3: the Sidecar keeps no checkpoint files), the MD seq and the pending messages. On
resume the MD hands the state back in HELLO, the Sidecar rolls back to it, and the pending messages are replayed. The
Sidecar's statistics and logs are then identical to an uninterrupted run.

**Not done:** local fallback when the Sidecar is late (§5.3 option 2).

## 5. MetaD on path B (Phase 3, `sidecar/methods/metad.py`, `PathBMetaD` and `SidecarRunner` in `runtime/openmm_torchforce.py`)

**Bias definition** (`kind: metad`, `spec/bias.py`): PLUMED `METAD` with `GRID_*`, diagonal `SIGMA`, `HEIGHT`, `PACE`,
optional `BIASFACTOR` + `TEMP` (well-tempered). Canonical state = the hills list in deposition order, held by the
Sidecar. The grid is derived from it (re-adding the hills in order reproduces it bit for bit).

| Item | Contract (= PLUMED 2.10 source) | Evidence |
|---|---|---|
| Kernel | v = h·(A·e^(−dp²) + B) for dp² = ½Σ((s_i − c_i)/σ_i)² < 6.25, else 0; A = 1/(1 − e^−6.25), B = −e^−6.25·A (the "stretch", kernel → 0 at the cutoff) | `MetaD::evaluateGaussianAndDerivatives`, `tools/Tools.h` |
| Grid | dx = (max − min)/nbin; periodic axes have nbin points (min + i·dx); values and derivatives at the points; a hill updates ceil(√12.5·σ/dx) points either side | `Grid.cpp` `Init`, `MetaD::getGaussianSupport` |
| Periodic difference | `Value::difference` with `Tools::pbc` (+100 offset rounding) | port |
| Bias at s for the height | PLUMED's spline on that grid (`GridBase::getValueAndDerivatives`, product-form Hermite with the stored derivatives) | port |
| WT height | h = h₀·exp(−V(s_b)/(k_B T (γ − 1))), V from the grid **without** hill b; k_B = 0.0083144621 kJ/mol/K (PLUMED's) | `MetaD::getHeight` |
| Hill centre | the §5.5 float64 readout at b, stored the way PLUMED stores every periodic value: `Value::applyPeriodicity` (min + difference(min, s), plus one period if below min), so it lies in [min, max) | `Value.h` `applyPeriodicity`; review P3 (a CV at +π no longer leaves the grid) |

Replay against `plumed driver --noatoms` (READ + METAD, same parameters): centres **identical** (0 of 1596 differ;
before `applyPeriodicity` was ported they differed by up to 2π·ulp(100) = 8.9e-14 rad), heights ≤ 3.8e-14 relative,
V(s) ≤ 1.7e-12 kJ/mol, dV/ds ≤ 8.5e-12 kJ/mol/rad, each within a derived rounding bound; a case whose hill support
wraps onto itself (σ 1.2 on 12 bins) is included (`tests/metad/test_metad_grid.py`). On the ala2 run the same holds for
the hills the MD actually deposited (`tests/metad/test_metad_runner.py` check 2).

**Deposition steps.** A hill is deposited at every update boundary except the start of a fresh run (PLUMED: no hill on
the first step, `isFirstStep_`). Update boundaries are every `update_stride` segments (§4), so `pace` must equal
`segment_steps × update_stride` (checked at start). PLUMED deposits at `step % PACE == 0`; the two coincide when the
fresh run starts at a multiple of `pace` (e.g. 0); a run that stops off the grid and is extended stays on it (§3, §4).
A resumed or extended run does **not** skip the first boundary (PLUMED would after a restart): it must equal the
uninterrupted run.

**When a hill acts (decision D1 = PLUMED).** PLUMED adds hill b in `update()`, after the forces of step b have been
computed, so the force at R_b does not see hill b and the force at R_{b+1} does. Here:
1. at boundary b (context step count b) the CVs of R_b are read and sent to the Sidecar;
2. the MD runs `step(1)`: the force at R_b uses the table in force before hill b; the Sidecar deposits during it;
3. at step count b + 1 the table including hill b is committed (`setFunctionParameters` + `updateParametersInContext`);
   it governs steps (b + 1, …], i.e. the forces from R_{b+1} on;
4. then `step(n − 1)` to the next boundary.
Version records give the activation step b + 1 and `produced_at_step` b. The colvar row at b carries the version in
force at R_b. The hill of the last boundary of a run is deposited but its commit (at T + 1) is pending; it is stored in
the checkpoint (`lag_pending`) and done by the next `run()`.

Evidence (`tests/metad/test_metad_runner.py`, ala2, CUDA mixed, DeterministicForces):
- strict Sidecar run == a local reference written in the test (commit after `step(1)`) bitwise; the same reference
  committing at b (one force evaluation early) diverges at the first boundary after the first hill (0.66 nm by step
  1000), so the test resolves a one-step timing error;
- the MD's committed table == the Sidecar grid at every node (≤ 1.5e-14 kJ/mol; 1D and 3D tables also checked,
  `test_metad_grid.py`).

**Table interpolation (v0.3 §7.2).** The MD force comes from OpenMM's periodic cubic spline through the grid values;
PLUMED's force comes from its own Hermite form with the stored derivatives. Both differ from the exact kernel sum
between nodes. ala2 run, 20 hills, grid 60 × 50, σ = 0.35/0.30, 400 random points: V: OpenMM ≤ 7.8e-4 kJ/mol
(rms 1.2e-4), PLUMED ≤ 3.4e-3 (rms 2.4e-4); dV/ds: OpenMM ≤ 2.5e-2 kJ/mol/rad (rms 3.1e-3), PLUMED ≤ 0.33
(rms 1.3e-2), with max |dV/ds| 12.7. So the table force is not PLUMED's force; it is closer to the exact sum here.
This is a stated difference, not a bug; it shrinks with the grid spacing.

**Restart.** The active table is MD state (it is not in the OpenMM checkpoint): `state.json` stores it, with the
Sidecar state (hills) and a commit pending at b + 1. On resume the table is set before stepping; the pending commit's
target comes from the Sidecar's READY (the target of its restored state); in strict mode its `update_id` is checked
against the one recorded in the MD checkpoint. MD crash with a pending commit, Sidecar crash + relaunch, and extending
a finished run are bitwise equal to the uninterrupted run (strict).

**async-lagged MetaD.** At b + 1 the MD commits the newest table received so far (produced at p ≤ b); intermediate
tables may be skipped (the table always contains every hill received). A different protocol from strict (§5.3).

**Integrators.** D1 relies on the force at R_b being evaluated at the start of the next step, as in OpenMM's built-in
integrators (tested: LangevinMiddle). A CustomIntegrator that evaluates forces at the end of a step would see the old
table at R_{b+1}; the runner logs a warning for any CustomIntegrator.

**Changing the bias between runs.** The Sidecar state records the bias definitions; a resume whose config differs
(e.g. another sigma, which would silently reinterpret the stored hills) is refused with `CONFIG_MISMATCH`. A path A
`update_schedule` cannot be combined with method `metad` (one method per Sidecar): refused at start.

**Limits.** Periodic CVs with grid [−π, π] only (G0 validated periodic tables only). 1–3 CVs. One MetaD bias per run.
Multiple walkers: §6. `state.json` grows with the hills and carries two copies of the
table (active and the Sidecar's last target): 373 KB for a 101 × 101 grid with 60 hills.

## 6. Multiple walkers (Phase 3, decision D2: one shared Sidecar, ZeroMQ instead of MPI; protocol in `docs/protocol.md` §7)

N walkers are separate MD processes, each with its own System/Context, positions, velocities and seeds. They share one
bias: the Sidecar's hills.

**strict = PLUMED METAD with `WALKERS_MPI`** (`MetaD::update`, walkers_mpi branch):
- **Deposition round.** At every update boundary b, the update samples of all N walkers form one round, in which:
  - every walker's height is computed on the grid as it was **before** the round;
  - for well-tempered MetaD, the height takes PLUMED's round trip h·γ/(γ−1) followed by ·(γ−1)/γ, which can change
    it by an ulp;
  - the hills are added in walker order 0, 1, …, N−1.
- **Timing.** Every walker receives the same table and commits it at b + 1 after `step(1)`, as for one walker (D1).
  So hill (b, k) acts on every walker from its force at R_{b+1}.
- **Barrier.** A walker cannot pass an update boundary before every walker has reached it, like the MPI barrier.

**async (multiple walkers).**
- Each walker's hill is added as its sample arrives: height from the grid at that moment, no rescale, arrival order.
- Each walker commits the newest table it has received at b + 1. There is no barrier at update boundaries, but
  checkpoints are sync points, so the walkers stay within one checkpoint interval of each other.
- This is a different protocol from strict, closer to PLUMED's `WALKERS_DIR`.
- It is not reproducible: after a crash, a resume or a relaunch, every hill is still deposited exactly once, but the
  order (and with WT the heights) can differ from an uninterrupted run.

**Restart.**
- Walkers checkpoint at the same steps, and a Sidecar state is a consistent cut across them (protocol §7).
- A walker crash stops the whole job. The same command resumes every walker from their newest common checkpoint. In
  strict mode the resumed run equals the uninterrupted one, including when the walkers had stopped at different
  checkpoints.
- A Sidecar crash is relaunched by the launcher. In strict mode the run again equals the uninterrupted one.
- One walker cannot be restarted on its own while the others go on.

**Evidence.**
- `tests/metad/test_metad_grid.py`: 3 walkers × 149 rounds of `MetaDMethod.on_round` vs `mpirun -np 3 plumed
  driver --multi 3` with WALKERS_MPI. Centres identical; heights ≤ 2.5e-16 relative (rounding bound 3.3e-12).
  Without rounds (each height after the previous walker's hill) the heights move by 6.6e-2.
- `tests/protocol/test_multiwalker.py`, 3 fake walkers:
  - rounds equal the in-process reference;
  - Sidecar kill + relaunch: each walker resyncs exactly once and the hills are identical;
  - a lost RESULT re-attaches only that walker, with identical hills;
  - a walker behind the shared state is refused, at the start barrier and at re-attach;
  - walkers with different run layouts are all refused;
  - async + relaunch: no false conflict, every (step, walker) hill once.
- `tests/metad/test_metad_multiwalker.py`, 2 ala2 walkers as processes started by the launcher:
  - strict equals a local two-Context reference bitwise;
  - hills vs `plumed driver --multi 2` WALKERS_MPI: identical (centres and heights);
  - a walker crash + resume of all walkers and a Sidecar crash + relaunch are both bitwise equal to the
    uninterrupted run;
  - walkers left at different checkpoints (225 and 150) are resumed from 150, bitwise equal to the uninterrupted run;
  - async: every (step, walker) hill exactly once, also after a walker crash and rerun.

**Limits.**
- Only `metad`.
- The walkers must use the same `segment_steps`, `checkpoint_every`, start step and total steps; the start barrier
  refuses them otherwise.
- Tested with 2 (MD) and 3 (protocol) walkers on one node over IPC. Walkers on several nodes (`tcp://`) are deferred:
  there is no machine for those experiments yet (user 2026-10-16; 181/183 later).
- Several walker processes sharing one GPU (e.g. NVIDIA MPS) is a deployment choice, not part of these semantics; its
  performance is to be measured on a 4090/5090.
