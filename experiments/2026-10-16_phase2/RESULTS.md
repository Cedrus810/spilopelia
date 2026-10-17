# Phase 2: Sidecar + ZeroMQ (2026-10-16, 181 / 2080 Ti, openmm_dev)

- Design: `OpenMM_ES_Plan_v0.3.md` §10 Phase 2 (§5.3–5.5, §6.1).
- Protocol: `docs/protocol.md`.
- Timing contract: `docs/physics_contract.md` §4.

> **Superseded in Phase 3 (2026-10-16), see `experiments/2026-10-16_phase3/RESULTS.md` and `docs/protocol.md`:**
> - Protocol `esc.v1` → `esc.v2` (decision D3): the Sidecar keeps no `ckpt_<step>.json` files; its state travels in
>   `CHECKPOINT_DONE` into the MD's `state.json`; its logs live in `/dev/shm` and are mirrored. So the "NFS cost"
>   caveat below no longer applies to the Sidecar.
> - The lane state is copied when a lane reaches a CHECKPOINT (review P0-1 of Phase 3).
> - Segments lie on a fixed grid, and a short last segment is completed by the next run (review P1-1 of Phase 3).
> - The Phase 2 tests below were re-run on the new code and still pass (Phase 3 RESULTS, regression logs).
> This file is kept as the record of what was tested on 2026-10-16 morning; its numbers are from that code.

These are correctness runs only. During them the GPU was idle (`nvidia-smi`: no compute processes), but the shared NFS was heavily loaded (load 7). Wall-clock numbers below are protocol waits, not performance figures.

## What was built

| Item (§10 Phase 2) | Where |
|---|---|
| Sidecar as a separate OS process; the MD integrates on its own | `sidecar/worker.py` (no torch, no OpenMM), launched by `sidecar/process.py` (Popen, `--parent-pid`, PIDs in `pids.txt`) |
| Small messages `(step, time, CV, bias_version)`, CVs read out per §5.5 | `transport/protocol.py` (`esc.v1`, JSON, no hashes), `transport/zmq.py` (DEALER/ROUTER, abstract IPC) |
| Sample statistics, Sidecar checkpoints, a versioned scheduled bias update | `sidecar/methods/statistics.py` (Welford + circular), `sidecar/methods/schedule.py`, `sidecar/state_store.py`; `sidecar/methods/probe.py` (diagnostic method for the tests) |
| Commits at segment boundaries; seq, ACK, dedup, timeout, reconnect | `runtime/sidecar_client.py`, `SidecarRunner` in `runtime/openmm_torchforce.py` |
| strict and async behaviour when the Sidecar is slow, paused or crashed | tests below |

Design choices not spelled out in the design doc:
- **Two lanes in the Sidecar.**
  - The method lane is critical and produces the RESULTs.
  - The analysis lane can be deferred and holds the statistics.
  - An I/O thread ACKs on receipt and answers PING immediately.
  - Reason: §5.4 says samples and critical events go to different queues.
- **Update boundaries are decided by the MD.** They are counted in segments and flagged in each sample.
- **Reliability lives in the protocol.**
  - Every sequenced message stays in the MD's pending buffer until a Sidecar checkpoint covers it.
  - After a reconnect, a restart or a detected loss, the Sidecar rolls back to that checkpoint and the MD replays the buffer.
  - Losses on a live session are detected from PING/PONG fields by the in-order argument, with no timeout.
  - `session` separates traffic from abandoned sockets.
- **No liveness timeout by default.** A paused Sidecar pauses a strict MD (§5.4). `wait_timeout_s` is optional.
- **Sidecar Python dependencies:** numpy and pyzmq only. Torch is not imported because Phase 2 work does not need it.
- **Not done:**
  - local fallback when the Sidecar is late (§5.3 option 2);
  - backpressure: queues and the pending buffer are unbounded (Phase 3: buffer overflow).

## Review (opus, read-only) and what was changed

| Finding | Severity | Fix | Evidence after the fix |
|---|---|---|---|
| Update boundary was `step % (stride·n) == 0`. A start step that is not a multiple of n, or a split `run()`, gave **no update boundary at all** (bias silently stuck at version 0) | P0 | The MD counts segments (`segment_index`, checkpointed) and flags `update` in each sample; the Sidecar only follows the flag | test 6: start at step 30, last segment 25 steps, bitwise == local |
| async: final-checkpoint wait raised when the Sidecar went away for good, so the final MD checkpoint was lost | P1 | `wait(allow_gone=True)` in async; MD checkpoint written anyway | code path; `A_dead` test still reaches step 400 |
| `ERROR INTERNAL` aborted an async MD | P1 | INTERNAL is logged only; process exit or the PONG checks handle it (relaunch path) | code path |
| Log truncation on rollback was not crash-safe | P1 | tmp + `os.replace`; skipped when there is nothing to cut | all rollback tests |
| Lost message on a live session = endless wait | P1 | PING carries `sent_seq`; PONG carries `received_seq`, `last_result_step`, `last_done_step` (see `docs/protocol.md` §5) | protocol test: lost sample → 1 resync; lost RESULT → 1 resync |
| No method/bias identity check between MD and Sidecar (§6.1 "算法版本") | P2 | HELLO carries `method` + bias definitions; checkpoint method/stride checked on resume | negative control: CONFIG_MISMATCH |
| `stats.json` not rolled back; stale BYE accepted; NaN entered the pending buffer; long IPC names; `strict_timeout_s` misnamed | P2 | fixed; renamed `wait_timeout_s` | — |
| Contract said async p < b; code allows p ≤ b | P2 | contract text corrected | — |
| Test weaknesses: no sample-dependent method; no resume with pending; no non-owned Sidecar; no negative controls; weak duplicate check | — | `probe` method; tests 7, 8 below; negative controls; duplicate checked through re-ACK + count after a checkpoint | below |

Not changed, now documented in `docs/protocol.md`:
- **Checkpoints wait for the analysis lane** (a design consequence): heavy analysis slows a strict MD at checkpoints.
- **No fsync.**
- **Backpressure is not implemented.**

## Tests (final code)

### `tests/protocol` (no GPU, no torch; real Sidecar subprocess, fake MD)

7 passed, 18 s. Log: `test_protocol.log`.

| Check | Result |
|---|---|
| Schema | Round trip OK; 6 malformed messages rejected; NaN refused |
| Before HELLO | `NEED_HELLO` |
| RESULTs | Only for flagged samples (0, 20, …, 100). Targets = `BiasSpec.scheduled_values`; `update_id` 1…6 |
| Duplicate seq | Re-ACKed, not processed (each step exactly once after the next checkpoint) |
| Lost MD → Sidecar message (sample 120 never sent) | PONG `received_seq` < `sent_seq` → 1 resync → replay |
| Lost Sidecar → MD message (RESULT 140 dropped) | PONG claim → 1 resync → regenerated |
| Hole on the MD side | `SidecarError` (without this check the first version looped forever on resync) |
| probe reference | 11 RESULTs equal values recomputed from the samples (CV at b, count, running sum) |
| Owned Sidecar SIGKILLed at 130 | relaunch, resync from checkpoint 120: samples, results and `stats.json` identical to the uninterrupted probe run |
| Sidecar restarted elsewhere (client has no process handle) | detected from the new incarnation (NEED_HELLO), resync; identical |
| MD restart from checkpoint 120 while the Sidecar ran ahead to 150 | rolled back; identical |
| Negative controls | tampered replayed RESULT → `SidecarStateConflict`; paused Sidecar + `wait_timeout_s = 1` → `SidecarTimeout` after 1.0 s; different bias definitions → `CONFIG_MISMATCH` |
| Lane independence (D = 2 s injected) | PONG while the method lane sleeps: ≤ 1 ms. RESULT while the analysis lane sleeps: ≤ 1.5 ms. Limit D/2 |

### `tests/sidecar` + `tests/restart` (ala2, CUDA mixed, DeterministicForces, CUDA Graphs; n = 50)

8 passed, 765 s. Log: `test_restart_sidecar.log`.

The run was slow because of the loaded NFS. Even the Phase 1 restart test, with no Sidecar, ran at 19 steps/s, against 111 steps/s in the first run of the day: every colvar row is flushed to NFS.

Reference L is the Phase 1 `SegmentRunner` with the schedule evaluated locally. "Bitwise" means: max |Δpos| = max |Δvel| = 0, identical `colvar.dat`, and identical (version, step, parameters).

| # | Check | Result |
|---|---|---|
| — | Phase 1 restart test after the `SegmentRunner` refactor | bitwise as before |
| 1 | strict Sidecar vs L | **bitwise**; 13 sync points |
| 2 | strict: Sidecar slow (1.5 s at 100), paused (SIGSTOP 2 s at 200), crashed (exit at 300 → relaunch → resync from 150) | **bitwise vs L**; Sidecar logs identical to undisturbed strict. RESULT waits 1.50 s, 4.53 s (pause + NFS), 10.1 s (process start + NFS rollback); 1 relaunch |
| 3 | MD crash at 250 (checkpoint 150), resume with a fresh System/Context/runner | **bitwise vs L**; Sidecar logs identical |
| 4a | async with method-lane delays | 8 versions, each committed one segment after its sample, e.g. (100, 50) … (400, 350). Every committed set = schedule(produced). colvar versions follow the version file. MD waits only at READY, the initial RESULT and the final checkpoint (3). 9/9 samples |
| 4b | async, Sidecar killed at 150, `max_relaunches=0` | MD reached 400; `gone=True`; 15 unacknowledged messages kept in `state.json` |
| 5 | strict, `update_stride=4`, analysis lane delayed 1.5 s at 150 and 200 | RESULT waits at 0/200/400: 0.002 s; versions at 0, 200, 400; final checkpoint wait 2.27 s (needs both lanes) |
| 6 | start at step 30, 455 steps, last segment 25 steps | **bitwise vs L**; versions at 30, 80, …, 430 |
| 7 | async MD crash at 250 with 8 unacknowledged messages in `state.json` (the Sidecar checkpoint lagged behind); resume replays them; then a Sidecar crash at 300 → relaunch | Sidecar received samples 0, 50, …, 400, each exactly once (= colvar steps); stats count 9 |

## Completion criterion (§10 Phase 2)

> The Sidecar really is another process; its run time, independent GC and logs do not block the MD's steps without cause; it synchronizes only at defined parameter-dependency points.

- **Separate process:** yes.
- **Where the MD waits:**
  - strict: update boundaries, checkpoints, start and end;
  - async: start and end only (test 4a: 3 waits).
- **Evidence that other work does not block it:** a 1.5 s analysis-lane delay did not reach the RESULT waits (test 5: 0.002 s).
- **Exception:** in strict mode the analysis lane does gate checkpoints. This is documented as a property of the joint checkpoint.

## Caveats / not covered

- Single walker; multiple walkers are Phase 3.
- No multi-node `tcp://` test.
- No buffer-overflow or backpressure test.
- No crash-point tests at these points:
  - inside the Sidecar checkpoint write;
  - between DONE and the MD's `state.json`;
  - during a rollback truncate.
- `max_relaunches = 3` is a crash-loop limit, not derived from data: a deterministic crash repeats on every relaunch.
- **NFS cost.** Sidecar files on a loaded NFS cost about 1 s per small write (measured 1.4 s for tmp + rename), and every strict sync point that writes files waits for that. For production runs the Sidecar outdir (`sidecar_outdir=`) should be on fast storage.
