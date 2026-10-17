# Phase 3: WT-MetaD on path B, one and several walkers (2026-10-16, 181 / 2080 Ti, openmm_dev)

- Design: `OpenMM_ES_Plan_v0.3.md` §10 Phase 3 (§4.2, §5.3, §7.2, §8); decisions D1/D2/D3 in §0.1.1.
- Contract: `docs/physics_contract.md` §5 (MetaD semantics and hill timing), §6 (multiple walkers), §4 (Sidecar
  timing).
- Protocol: `docs/protocol.md` (`esc.v2`; §7 multiple walkers).

**Summary.**
- **Single walker:** strict and async WT-MetaD (1–3 periodic CVs).
  - The Sidecar's hills agree with `plumed driver` METAD to rounding; the centres are identical.
  - The hill timing is PLUMED's (D1), shown bitwise against an independent reference and with a negative control.
  - Restart, Sidecar crash and extension are bitwise.
- **Several walkers** (D2): strict = PLUMED WALKERS_MPI.
  - The hills are identical to `plumed driver --multi`.
  - Walker crash, walkers left at different checkpoints, and Sidecar crash are all bitwise after a rerun.
- **Two opus reviews:**
  - single walker: 1 P0 + 1 P1, both fixed with tests (the P0 with a negative control);
  - several walkers: 4 P1, all fixed with tests.
- **Left:** backpressure / buffer overflow.
- **Deferred:** cross-node walkers (`tcp://`).

**Sections:**
- decisions;
- what was built;
- tests (single walker);
- example smoke;
- review of the single-walker code;
- multiple walkers (built, tests, review);
- caveats.

Correctness only. The GPU was idle (`nvidia-smi`: no compute processes) and NFS was quiet (load ~0.1). The steps/s
figures below are from a 2080 Ti and from short runs; they are not performance numbers (§12).

## Decisions (user, 2026-10-16)

| | Decision | Where it shows |
|---|---|---|
| D1 | Hill timing = PLUMED for now ("先对齐它之后再超越他"): hill b acts from the force at R_{b+1}; no hill on the first step of a fresh run | `SidecarRunner` lag-1 commit (`step(1)` then commit), contract §5 |
| D2 | Multiple walkers: one Sidecar shared by all walkers merges the hills; ZeroMQ replaces PLUMED's `WALKERS_MPI` ("ZeroMQ 代替了 MPI。也行") | `sidecar/multi.py`, `runtime/multiwalker.py`, section "Multiple walkers" |
| — | Cross-node walkers (`tcp://`) deferred: no machine for those experiments yet; 181/183 later | not tested |
| D3 | Sidecar state rides in `CHECKPOINT_DONE` and is stored in the MD checkpoint; Sidecar work dir in `/dev/shm`, logs mirrored to the project dir by a background thread; RESULT is sent before it is logged | protocol `esc.v2`, `sidecar/state_store.py` |

GPU sharing between walkers (NVIDIA MPS) is a separate, deployment-level question; it does not change D2.

## What was built

| Item | Where |
|---|---|
| `kind: metad` bias (PLUMED METAD + `GRID_*`: sigma, height, pace, biasfactor, temperature, grid) | `spec/bias.py` |
| Sidecar method `metad`: hills list as canonical state; numpy port of PLUMED's grid, truncated + stretched kernel, periodic difference, spline `getValue`, WT height, k_B | `sidecar/methods/metad.py` |
| Path B force: `CustomCVForce("metad_<bias>(cv_<cv1>, ...)")` (prefixed names, so CV / bias names cannot clash with expression built-ins), one TorchForce per CV (CUDA Graphs), periodic `Continuous{1,2,3}DFunction` whose nodes are the PLUMED grid nodes | `PathBMetaD` in `runtime/openmm_torchforce.py` |
| Lag-1 commit (D1); active table, Sidecar state and pending commit in `state.json`; resume takes the pending target from READY and checks its `update_id` | `SidecarRunner` |
| `esc.v2`: no Sidecar checkpoint files; HELLO carries `resume_state`; READY carries `target`, `target_step`, `summary`; work dir + log mirror; gap markers if the work dir was lost | `transport/protocol.py`, `sidecar/worker.py`, `sidecar/state_store.py`, `runtime/sidecar_client.py` |
| PLUMED replay of a CV time series (`plumed driver --noatoms`, READ + METAD) | `diagnostics/plumed_driver.py` `metad_replay` |
| Example and config (no user TorchScript) | `configs/ala2_wtmetad.yaml`, `examples/wtmetad_single_walker/wtmetad.py` |

`PathABias` now builds only the static biases; with none (MetaD only) it adds no force and serves the §5.5 readout.

## Tests (single walker)

Logs: `test_metad.log` (before the review, 10:24, 11 passed) and `test_after_review.log` (after the review fixes,
11:01: `tests/metad` + `tests/sidecar` + `tests/protocol` + `tests/restart` + `tests/torch_backend` +
`tests/plumed_driver` + `tests/finite_difference`, 38 passed in 233 s; then `tests/protocol` 8 passed with the new
changed-bias test). Numbers below are from `test_after_review.log`.

### `tests/metad/test_metad_grid.py` (no GPU): Sidecar MetaD vs `plumed driver`

Synthetic random walk of 400 samples, PACE 500: 1D (γ = 8), 2D (γ = 6), 2D plain MetaD, and 1D with σ 1.2 on 12 bins
(the hill support wraps onto itself; PLUMED adds those grid points twice). Bound = rounding of M kernel evaluations and
additions propagated through the spline and the WT exponent (derivation in the test docstring).

| Quantity | Measured (worst case) | Bound |
|---|---|---|
| Hill centres | **0** (identical in all 1596) | 0: same operations (`Value::applyPeriodicity`) on the same doubles |
| V(s_k) before hill k | 1.7e-12 kJ/mol | 3.7e-11 – 5.7e-11 |
| dV/ds | 8.5e-12 kJ/mol/rad | 1.8e-10 – 9.3e-10 |
| Heights (relative) | 3.8e-14 | 2.1e-12 – 3.2e-12 |

Negative controls (heights must move by more than 100× the bound 2.9e-12): wrong k_B (OpenMM's R) 1.7e-8, no stretch
4.2e-3, hills centred on the previous sample's CV 0.41.

OpenMM table layout (Reference platform, double) at every node: 1D 16 nodes 0, 3D 1920 nodes 3.6e-15 kJ/mol (bound
1e3·eps·Vmax ≈ 2e-12); 2D is check 3 below.

### `tests/metad/test_metad_runner.py` (ala2 φ/ψ, CUDA mixed, DeterministicForces, graphs; n = 25, stride 2, PACE 50, 1000 steps)

| # | Check | Result |
|---|---|---|
| 1 | strict Sidecar vs a local reference written in the test (MetaDMethod in-process, commit after `step(1)`) | **bitwise** (positions, velocities, colvar); hills identical; 20 hills at 50, 100, …, 1000 (none at 0) |
| 1' | negative control: local reference committing at b (one force evaluation early) | diverges at the first boundary after the first hill (step 75); 0.66 nm by step 1000 |
| 2 | hills vs `plumed driver` replay of the Sidecar's samples | centres identical, heights 1.3e-16 rel (bound 1.1e-13) |
| 3 | OpenMM table (Reference, double) at all 3000 nodes vs Sidecar grid | 1.5e-14 kJ/mol (bound 1e3·eps·Vmax = 2.1e-12): layout, axis order and periodic duplicate are right |
| 3' | between nodes, 400 random points, vs the exact truncated-kernel sum | V: OpenMM ≤ 7.8e-4 kJ/mol, PLUMED spline ≤ 3.4e-3; dV/ds: OpenMM ≤ 2.5e-2, PLUMED ≤ 0.33 (max \|dV/ds\| 12.7). Reported, not gated (§7.2) |
| 4 | MD crash at 175, checkpoint 150 with a commit pending at 151 | resume **bitwise** (colvar, hills, versions) |
| 5 | Sidecar crash at 250, relaunch, resync | **bitwise** |
| 6 | `run(500)` then `run(1000)` with a fresh runner (final checkpoint holds the pending commit) | **bitwise** with `run(1000)` |
| 7 | async, method lane delayed 0.5 s at 200/400/600 | every commit produced at p ≤ activation − 1; 20 hills, one per update sample; tables can be skipped (16 versions this run, 11 and 15 in earlier ones) |
| 8 | async, **analysis** lane delayed 1.5 s at 150 (method lane runs ahead of the CHECKPOINTs); every CHECKPOINT_DONE state checked; then MD crash at 900 + resume | all 11 states hold exactly the hills and statistics up to their own step; after the resume every hill 50…1000 exactly once. **Negative control: without the P0-1 fix, 4 states (150–375) held hills up to 450 and the test fails** |
| 9 | `run(510)` (short last segment) then `run(1000)` | **bitwise** with `run(1000)`; hills on the PACE grid; colvar identical apart from the extra row at 510 |
| 10 | pending commit's `update_id` tampered in `state.json` | `SidecarStateConflict` at resume |
| — | `tests/protocol`: resume of a Sidecar state under a changed bias definition (MD and Sidecar config agree with each other) | `CONFIG_MISMATCH` |

### Phase 2 regression after the esc.v2 rework

`tests/restart` + `tests/sidecar` + `tests/protocol`: 15 passed, 78 s (09:34). Phase 2 results unchanged (strict ==
local bitwise under slow/paused/crashed Sidecar and MD resume). The crash/relaunch/resync wait at step 300 was 0.82 s
(10.1 s in the Phase 2 run). NFS load differed (0.1 vs 7), so that comparison is not clean.

## Example smoke (current code: `ala2_wtmetad_smoke_v2_{20000,20250,30000}.log`, `ala2_wtmetad_smoke_v2/`)

`configs/ala2_wtmetad.yaml` (φ/ψ, σ 0.35, h 1.2, PACE 500, γ 6, 100 × 100 grid), strict, three invocations of the same
command with `--steps 20000`, `20250` (stops off the PACE grid on purpose) and `30000`:
- each later call resumed from the previous checkpoint (20 000, 20 250) and extended the run;
- 60 hills at 500, 1000, …, 30 000: all on the PACE grid, each exactly once (P1-1 fix);
- MD wait on the Sidecar 1.19 + 0.52 + 0.86 s in total; no resyncs; Sidecar work dirs removed after each BYE.

`ala2_wtmetad_smoke/` with its two logs is the first smoke (20 000 + 10 000 steps). It predates the review fixes, and its
`state.json` has no bias definitions in the Sidecar state, so it cannot be extended with the current code. It is kept
only as a record.

This is a smoke test, not a sampling result: 60 ps of MetaD does not converge an FES. The steps/s in the logs are from
a 2080 Ti and include start-up; they are not performance numbers.

## Review of the single-walker code (opus, read-only, 2026-10-16) and what was changed

I verified each fixed finding in the code before changing it. The P0 and P1 fixes, the bias-change refusal, the
pending-commit check, the 1D/3D layout and the wrapped-support case have tests (listed above). These fixes have **no
dedicated test**:
- pruning of applied RESULTs (exercised by every run, not asserted);
- refusal of `update_schedule` + `metad`;
- the stale-work-dir tail check;
- the work-dir base layout. Indirectly, every Sidecar test now uses it, and `/dev/shm` was empty after the suites;
- the CustomIntegrator warning.

| Finding | Severity | Fix |
|---|---|---|
| A lane's state part was captured by reference and serialised when the slower lane completed the checkpoint. In async mode the method lane runs ahead, so a Sidecar state could hold hills (and statistics) from after its own step: hills duplicated after a resume, or a spurious `SidecarStateConflict` after a resync | **P0** | the part is copied (JSON round trip) when the lane reaches the CHECKPOINT; test 8, with a negative control |
| A short last segment put that boundary on the update grid; extending the run then shifted every later hill off `step % PACE == 0` for good | **P1** | segments lie on start_step + k·n and a short one is completed by the next run; an off-grid boundary is never a MetaD update boundary; test 9 |
| Applied RESULTs (full tables) were kept until the next checkpoint | P2 | dropped once applied or superseded |
| A changed bias definition (e.g. sigma) on resume silently reinterpreted the stored hills | P2 | the state records the bias definitions; HELLO refuses a mismatch; protocol test |
| A path A `update_schedule` was silently ignored under method `metad`; `method: metad` without the path B force crashed obscurely | P2 | refused at start with a clear message |
| A stale `/dev/shm` work dir from another run of the same output dir could win over the durable mirror | P2 | the state records each log's last line; rollback checks it and falls back to the mirror |
| A user-given work dir was used verbatim and deleted on BYE | P2 | it is now a base: `<base>/om_es-<user>/<durable path>`; only that is removed, with its empty parents, and only after a successful final mirror |
| D1 assumes forces at the start of each step | P2 | stated in contract §5; warning for any CustomIntegrator |
| The "one late" negative control only compared a shifted copy | P2 | it now deposits each hill at the previous sample's CV |
| 1D/3D table layout, hill supports wrapping onto themselves, the pending-commit conflict check: untested | P2 | tests added |
| A CV within one ulp below +π indexed past the grid | P3 | centres stored via PLUMED's `Value::applyPeriodicity`; as a side effect the centres now equal PLUMED's bit for bit (before: up to 8.9e-14 rad) |
| hills log written before RESULT; names could clash with OpenMM expression built-ins; non-integer `grid_bin` truncated; contract colvar wording for lag 1; numbers in RESULTS | P3 | fixed |

Not changed, now stated:
- A full table travels as JSON in every RESULT, and `state.json` holds two tables. That is fine for 2D, but expensive for 3D (P2).
- READY/HELLO still append a line to `sidecar.log` on NFS. These are start/resync sync points only.

## Multiple walkers (D2: one shared Sidecar, ZeroMQ instead of MPI)

Built:
- `sidecar/multi.py` `MultiWorker`, selected when the config has `sidecar: {walkers: N}`:
  - per-walker sessions, seqs and outboxes;
  - a HELLO barrier at start and resume (newest shared state; a walker whose MD is behind it is refused);
  - re-attach of one walker without rollback;
  - a checkpoint barrier, so every state is a consistent cut;
  - strict deposition rounds (`MetaDMethod.on_round`, PLUMED WALKERS_MPI);
  - async per-sample deposition;
  - per-walker statistics.
- `runtime/multiwalker.py` `run_walkers`, the launcher:
  - starts the Sidecar and the walker processes;
  - relaunches the Sidecar if it crashes;
  - if a walker fails, stops all of them;
  - resumes every walker from the newest common checkpoint.
- MD side:
  - walkers keep their last two checkpoints and can be resumed with `resume_from`;
  - HELLO carries `sent_seq`;
  - READY can carry the newest shared state.
- Example: `wtmetad.py --walkers N` (the launcher mode of the single-walker example).
- Contract: `docs/physics_contract.md` §6. Protocol: `docs/protocol.md` §7.

Tests (log `test_multiwalker.log`: `tests/metad` + `tests/sidecar` + `tests/protocol` + `tests/restart`, 44 passed in
296 s, 12:03):

| Check | Result |
|---|---|
| `on_round` vs `mpirun -np 3 plumed driver --multi 3` (WALKERS_MPI), 3 walkers × 149 rounds, γ 6 and plain | centres identical; heights ≤ 2.5e-16 rel (bound 3.3e-12). Negative control without rounds: 6.6e-2 |
| 3 fake walkers (threads, CPU): rounds | hills and every walker's table identical to `on_round` in-process |
| Sidecar SIGKILL at 130 + relaunch | each walker resyncs exactly once (HELLO barrier), hills identical |
| walker 1 loses RESULT 140 | only walker 1 re-attaches (resyncs [0, 1, 0]), outbox re-sent, hills identical |
| a walker restarting behind the shared state | all walkers get STATE_CONFLICT |
| 2 ala2 walkers (processes, launcher), strict, 600 steps, PACE 50 | **bitwise** == a local two-Context reference (positions, velocities of both walkers); 24 hills in walker order, identical |
| same, hills vs `plumed driver --multi 2` WALKERS_MPI on the walkers' samples | centres and heights identical (0.0) |
| walker 1 MD crash at 175 (exit 3) | launcher rc 3, the other walker and the Sidecar stopped; both walkers at checkpoint 150; same command resumes both: **bitwise** |
| Sidecar crash at 250 (injected) | launcher relaunches it once; walkers resync: **bitwise** |
| async, 2 walkers | every (step, walker) hill exactly once; all commits produced ≤ activation − 1 |

Two defects were found by these tests and fixed before the final run. During the HELLO barrier, a waiting walker read
its PONG as "HELLO lost", and messages sent after its HELLO got NEED_HELLO. Walkers resynced 7/1/4 times after a
relaunch, and exactly once after the fix. Separately, the launcher took the Sidecar's clean exit (rc 0 after all BYEs)
for a crash and relaunched it.

Example smoke (`ala2_wtmetad_mw_smoke_{5000,8000}.log`, `ala2_wtmetad_mw_smoke/`):
- `wtmetad.py --walkers 3`, run to 5000 steps, then extended to 8000;
- 16 rounds × 3 = 48 hills in walker order;
- rc 0 both times; `/dev/shm` clean afterwards.

### Review of the multiple-walker part (opus, read-only) and what was changed

No P0 was found, and the strict path was confirmed: PLUMED-equal rounds, consistent cuts, no barrier deadlock, and
single-walker paths unchanged. I verified each fixed item in the code first.

| Finding | Severity | Fix | Test |
|---|---|---|---|
| async multi-walker resume always failed at an update-boundary checkpoint. The global `update_id` was compared with the walker's own | P1 | the pending-commit `update_id` check is strict only | GPU 7 (`test_async_walker_crash_resume`) |
| async multi-walker Sidecar relaunch killed the job. The replay order differs, so replayed RESULTs "conflicted" | P1 | the RESULT conflict check is strict only; an async replay is a valid async history | `tests/protocol` `test_async_relaunch` |
| async walkers could drift apart by many checkpoints (no barrier), so a crash could not be resumed with two kept checkpoints | P1 | several walkers: async checkpoints are sync points | GPU 7, protocol async test |
| after `resume_from`, the abandoned newer checkpoints stayed until the next checkpoint, so a second crash could resume a walker on the wrong timeline | P1 | they are deleted (and `state.json` rewritten) at resume time | GPU 6 (`test_walkers_at_different_checkpoints`, which also covers the previously untested `resume_from` path; the log confirms the removal) |
| walkers with different `checkpoint_every` / start / total hung | P2 | HELLO carries `shape`; the start barrier refuses every walker on a mismatch | protocol `test_reattach_behind_refused_and_shape_mismatch` |
| race between re-attach and a lane's RESULT could lose it | P2 | lock around `send_to` / `_reattach` | none (race) |
| Sidecar death after some walkers finished hung the rest | P2 | launcher stops all and asks for a rerun | none |
| killing the launcher orphaned the walkers | P2 | SIGTERM/SIGINT handler kills the children; walkers watch `OM_ES_LAUNCHER_PID` | none |
| a crash in the first checkpoint interval could not be resumed | P2 | every walker writes a checkpoint at the fresh start | indirectly: all GPU multi-walker runs now write it and still match the reference bitwise |
| re-attach refusal untested | P2 | — | protocol `test_reattach_behind_refused_and_shape_mismatch` |
| BYE could be dropped by a linger-0 close; launcher rc for signals; spawn outside `try`; endpoint length | P3 | linger 2 s after BYE; rc > 0; spawn inside `try`; length check | none |

Still untested: the READY path that hands a walker a newer shared state (read as correct by the reviewer), the
re-attach race, and the launcher's signal handling.

Regression after these fixes (`test_multiwalker_after_review.log`): `tests/metad` + `tests/sidecar` +
`tests/protocol` + `tests/restart`, 48 passed in 340 s (12:29).

Not covered:
- more than 3 walkers;
- `tcp://` across nodes;
- performance of several walkers on one GPU (MPS; 4090/5090).

## Caveats / not covered

- **Backpressure / buffer overflow** (§10 Phase 3 item 5): not built.
- **Only periodic CVs** on [−π, π] (G0 validated periodic tables only); one MetaD bias; 1–3 CVs.
- PLUMED's deposition steps (`step % PACE == 0`) are matched if the fresh run starts at a multiple of `pace` (runs that
  stop off the grid and are extended stay on it since the P1-1 fix).
  After a restart PLUMED skips one hill (`isFirstStep_`); we do not, by design (restart = uninterrupted run).
- The MD force uses OpenMM's spline, not PLUMED's (row 3'): an intended, quantified difference.
- `state.json` grows with the hills and carries two tables. For a 3D grid this will be MBs per checkpoint.
- No FES check: no ensemble or convergence test of WT-MetaD yet (analytic model or a long ala2 run; the long run needs
  a plan first).
- The review's P2/P3 items listed as "not changed" above.
- Several walkers: a walker crash stops the whole job (resume = same command); async multi-walker runs are not
  bitwise reproducible after a crash/relaunch; tested with up to 3 walkers on one node; cross-node `tcp://` deferred
  (user 2026-10-16).
