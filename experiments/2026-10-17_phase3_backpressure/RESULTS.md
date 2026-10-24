# Phase 3 item 5: backpressure / buffer overflow (2026-10-17/18, openmm_dev)

- Design: `OpenMM_ES_Plan_v0.3.md` §5.4, §10 Phase 3 item 5; decision **D4** (user 2026-10-17) in §0.1.1.
- Protocol: `docs/protocol.md` §5 "Backpressure"; contract: `docs/physics_contract.md` §4.

Correctness only. GPU tests ran on **180** (2080 Ti, idle: 1 %, 368 MiB), because the 181 GPU was busy with another
window's job. `tests/ensemble` ran on 181 (Reference/CPU).

## Decision D4 (user, 2026-10-17)

| Question | Choice |
|---|---|
| mechanism | B1: nothing is dropped; the MD blocks at its own checkpoints |
| bound | async, one walker: the Sidecar may lag at most K checkpoints, `sidecar.max_lag_checkpoints`, default **K = 1** (`null` = none). strict and several walkers already wait at every checkpoint (K = 0) |
| Sidecar gone for good (async) | the MD runs to the next checkpoint, writes it with the pending buffer, raises `SidecarError`; the same command resumes and replays to a new Sidecar |
| analysis samples | not dropped (an option for Phase 4's heavy analysis) |

## Where the buffers were unbounded (read from the code before the change)

| Case | Unbounded before |
|---|---|
| strict; several walkers | no (waits at every checkpoint) |
| async, Sidecar slower than the MD | Sidecar lane queues, MD pending buffer |
| async, Sidecar paused | MD pending buffer, libzmq send queue (HWM 0) |
| async, Sidecar gone | MD pending buffer, rewritten into every `state.json` (377 B per message, `tests/_out/sidecar/A_dead`) |

Every Sidecar-side queue and socket buffer holds only messages with seq above the newest `ckpt_seq` the MD knows,
i.e. messages still in the MD's pending buffer; bounding that buffer bounds them all (protocol §5).
Bound: (K + 1)·(2c + 1) + 2 messages for `checkpoint_every` = c (per interval ≤ c samples, ≤ c commits, 1 CHECKPOINT;
+2 for the fresh start). Exact message arithmetic, not a tolerance.

## What changed

| File | Change |
|---|---|
| `src/om_sampling/runtime/openmm_torchforce.py` | `SidecarRunner`: `max_lag_checkpoints` (validated); `_backpressure` waits at a checkpoint for the Sidecar checkpoint K back (logged `BACKPRESSURE` with `behind`, `pending`, only when it waited); CHECKPOINTs pending from before a resume count; async + gone → checkpoint, then `SidecarError`; a resume at the last step with pending messages writes a final joint checkpoint (`_run`) |
| `tests/sidecar/test_sidecar_runner.py` | test 4 (`A_dead`) now expects the stop and resumes; new test 8 `test_async_backpressure` with a negative control; test 4's wait assertion allows `BACKPRESSURE` at checkpoint 300 only |
| `docs/protocol.md`, `docs/physics_contract.md`, design doc §0.1.1 | D4 and the rules above |

## Tests (logs in this directory)

| Suite | Where | Result | Log |
|---|---|---|---|
| `tests/ensemble` (SegmentRunner regression, handover step 0) | 181 CPU | 1 passed, 162 s; worst \|z\| 1.55, controls 5.0 / 16.6 (= Phase 1) | `test_ensemble.log` |
| `tests/sidecar` | 180 | **8 passed**, 191 s | `test_sidecar_180.log` |
| `tests/metad/test_metad_runner.py` | 180 | 9 passed, **1 failed: `test_hills_vs_plumed`** (environment, below) | `test_test_metad_runner_180.log` |
| `tests/metad/test_metad_multiwalker.py` | 180 | 6 passed, **1 failed: `test_hills_vs_plumed_walkers_mpi`** (environment, below) | `test_test_metad_multiwalker_180.log` |

**The two failures are not about this change:** `plumed4dev/bin/plumed` was built on 181 and does not start on 180
(`CPU ISA level is lower than required`, rc 127). Both tests compare strict hills with a PLUMED replay; the strict
path is unchanged and its bitwise test against the independent reference passed on 180. They have **not** been re-run
on 181 yet (its GPU was still busy, PID 1428575).

Numbers (180):
- **test 8, K = 1:** Sidecar SIGSTOPped at 100, checkpoint every segment (c = 1): largest pending buffer **5 ≤ 8**;
  one backpressure wait at checkpoint 150 for the Sidecar checkpoint 100, 1.02 s (the timer released the Sidecar
  after 1 s); 9 samples = 9 colvar rows, in order.
- **negative control K = null:** largest pending buffer **14 > 8**, no backpressure wait. So the check sees a missing bound.
- **test 4 `A_dead`:** Sidecar killed at 150, no relaunch: MD stopped at checkpoint 150 with 7 pending messages
  (`SidecarError`); the same command resumed at 150, a new Sidecar received them: samples 0…400 each once = colvar,
  0 pending at the end.
- **test 4 async (delays 0.5 s at 100/200/300):** one backpressure wait at checkpoint 300; samples 9 = colvar 9.
- metad async (single walker): 20 hills on the PACE grid, waits now include `BACKPRESSURE`; the slow-analysis state test
  (P0-1) still finds all 11 states consistent. Its negative control (revert of the P0-1 copy) was **not** re-run; with
  K = 1 the method lane can still run ahead of a CHECKPOINT by up to two intervals, so it should keep its power (argued,
  not measured).
- several walkers (unchanged path, K = 0): async every (step, walker) hill once, also after a walker crash; strict
  bitwise tests passed.
- `/dev/shm` on 180 clean afterwards.

## Not done / caveats

- PLUMED replay tests to be re-run on 181 when its GPU is free.
- No sustained-slow (U1) test with a measured bound; the bound test uses a paused Sidecar (U2), the same mechanism.
- The bound counts messages, not bytes: MetaD RESULTs (Sidecar → MD tables) are not in the pending buffer; their number
  is at most one per update sample (bounded with it), their size is the table's.
- Dropping analysis samples and coalescing async RESULTs are not built (§5.4 allows them; not needed for a bound).
