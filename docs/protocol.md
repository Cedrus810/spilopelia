# Sidecar protocol `esc.v2` (OpenMM_ES_Plan_v0.3.md §5, §6.1; Phase 2, revised in Phase 3)

**Contents:** §1 transport, §2 envelope, §3 messages, §4 Sidecar internals and storage, §5 MD side, §6 files, §7
several walkers sharing one Sidecar.

**v1 → v2 (2026-10-16, decision D3, design doc §0.1.1):** the Sidecar keeps no checkpoint files. `CHECKPOINT_DONE`
carries the Sidecar state, the MD stores it in its own checkpoint (`state.json`) and hands it back in `HELLO`
(`resume_state`). `CHECKPOINT` lost `keep_from_step`; `READY` gained `target`, `target_step`, `summary`; `RESULT`
gained `summary`; error `NO_CHECKPOINT` is gone. The Sidecar's logs live in a fast work directory (default under
`/dev/shm`) and are mirrored to the durable directory off the synchronisation path; `RESULT` is sent before it is
logged. Added later in v2 for several walkers (§7): HELLO `sent_seq` (required) and `shape` (optional), READY `state`
(optional).

The MD process (OpenMM + TorchForce) and the Sidecar are separate OS processes connected by ZeroMQ. This file fixes:
- the messages,
- their ordering and delivery rules,
- what each side does when the other is slow, paused or gone.

Timing semantics (which bias version governs which steps) are in `docs/physics_contract.md` §4.

## 1. Transport

- **Sockets.** One endpoint per Sidecar.
  - The Sidecar **binds** a ROUTER (`ROUTER_HANDOVER=1`).
  - Each MD **connects** a DEALER whose identity is `"<run_id>/<walker_id>"`. One MD per Sidecar, or N walkers
    sharing one (§7).
- **Endpoint.**
  - Default: Linux abstract IPC, `ipc://@om_es/<run_id>/<walker>/<md pid>` (one walker) or
    `ipc://@om_es/<run_id>/shared/<launcher pid>` (several). There is no socket file on NFS. The name is limited to
    100 bytes.
  - Multi-node: a controlled `tcp://` endpoint. **Deferred**: cross-node multi-walker runs are not yet tested; nothing in the protocol is IPC-specific.
- **Framing.** One ZeroMQ multipart message per protocol message. Frame 1 is UTF-8 JSON (NaN refused). No pickles, no
  tensors (§1.3).
  - **Table frames (2026-11-05; user: "可以试试").** In `RESULT.parameters` and `READY.target`, every value that is a
    1-D list of floats (a bias table) is sent as a further frame of raw little-endian float64; the JSON holds
    `{"$frame": k}` (k = 1, 2, … = frame k + 1) in its place. Scalars (global parameters) stay in the JSON. Non-finite
    values are refused as before. `decode` returns the table as a Python list of floats, bitwise the values JSON would
    have given, so nothing above the transport changes. Messages without tables are a single JSON frame, and a single
    JSON frame with the tables inline still decodes (pending buffers written before 2026-11-05). The protocol string
    stays `esc.v2`: message contents and semantics are unchanged.
    （2026-12-07：since 2026-11-27 (`docs/design_boundary_binary.md` C1–C3) `decode` returns read-only float64 ndarrays
    (`np.frombuffer`, the same doubles), not lists; ndarrays anywhere in the dict tree of these fields and of the Sidecar
    state (`HELLO.resume_state`, `READY.state`, `CHECKPOINT_DONE.state`) travel as frames too, non-1-D ones with
    `"shape"` next to `"$frame"`; lists are framed only at the top level, as before. `molink/runtime/transport/protocol.py`）
  - Why: JSON encode + decode of the table were ~30 ms of the ~40 ms strict wait per update in a real run (2D OPES,
    23k points; `experiments/2026-11-02_perf_sidecar/RESULTS.md`). Offline the frames cost 1.25 ms instead of 18.8 ms
    (101×101: 0.57 vs 8.1 ms; `experiments/2026-11-05_sidecar_binary_tables/`).
- **Reliability comes from the protocol, not the socket.**
  - The MD sends with `NOBLOCK`, and both high-water marks are 0.
  - Every sequenced message stays in the MD's pending buffer until a Sidecar checkpoint covers it (§4). It is replayed
    after any reconnect.
  - Losses on a live connection are detected through PING/PONG (§5).

## 2. Envelope

Every message carries:
- `protocol` (= `"esc.v2"`), `message`, `run_id`, `walker_id`, `session`, `seq`, `step`;
- `sent_at`: wall clock, informational only.

Sidecar → MD messages also carry `incarnation`.

| Field | Meaning |
|---|---|
| `seq` | MD → Sidecar sequenced messages are numbered 1, 2, 3, … per run and walker and never reused within one timeline. Control messages (HELLO, PING, BYE) have `seq = null` |
| `incarnation` | Sidecar start counter, stored in `<durable sidecar dir>/incarnation`, +1 on every start |
| `session` | Chosen by the MD per HELLO (`time.time_ns()`) and carried by every MD message. Sidecar messages carry the session they answer. Each side drops traffic of other sessions, e.g. messages from an abandoned socket after a reconnect |

No hashes anywhere (v0.3 §6.1). Identity = `run_id` + `walker_id`; order = `seq`; state = monotonic versions.

**PREPARED → COMMITTED (§6.1) and BIAS_READY (§5.1):**
- A `RESULT` is a prepared update. It is immutable and identified by `update_id`.
- The MD commits it at a segment boundary and reports this with `COMMITTED`.
- Version numbers are assigned by the MD.

## 3. Messages

### MD → Sidecar

| message | seq | fields | Sidecar action |
|---|---|---|---|
| `HELLO` | null | `resume_step` (int or null), `resume_seq`, `resume_state` (the Sidecar state of checkpoint `resume_step`, from the MD checkpoint; null for a fresh start), `sent_seq` (the MD's current seq; several walkers: refuses an MD behind the shared state, §7), `cv_names`, `segment_steps`, `update_stride`, `mode`, `method`, `biases` (bias definitions); optional `shape` (several walkers: `checkpoint_every`, start step, total steps, which must agree, §7) | See below |
| `CV_SAMPLE` | yes | `step`, `sim_time_ps`, `bias_version_used`, `cv`, `cv_units`, `initial`, `update` | ACK. The analysis lane updates statistics. The method lane updates the method and, if `update` is set, sends a `RESULT` |
| `COMMITTED` | yes | `step` (activation boundary), `version`, `update_id`, `produced_at_step` | ACK. The method lane logs it (`commits.jsonl`) |
| `CHECKPOINT` | yes | `step` | ACK. When both lanes reach this seq: assemble the state, write `stats.json` (work dir), reply `CHECKPOINT_DONE` with the state |
| `PING` | null | `sent_seq` (the MD's last seq) | Reply `PONG` at once, from the I/O thread, without waiting for the lanes |
| `BYE` | null | — | Finish queued work and exit. Ignored if it carries a stale session |

What the Sidecar does with `HELLO`:
1. Validate it against its own config: CV names, stride, method, bias definitions; on resume also the state's
   segment length, method, stride and **bias definitions** (the state records them; a changed sigma would otherwise
   reinterpret the stored hills). Any difference → `ERROR CONFIG_MISMATCH`.
2. `resume_step = null` (fresh run): reset all state, truncate the logs to 0.
3. Otherwise, with `resume_state`:
   - check its schema, `run_id`, `walker_id`, `step` = `resume_step` and last seq = `resume_seq` (else `STATE_CONFLICT`);
   - load it and truncate the logs to the line counts it records, checking each log's last line against the one the
     state recorded (`tails`, see Storage); rewrite `stats.json`.
4. Expect seq `resume_seq + 1` next and reply `READY` (with the restored target, see below).

### Sidecar → MD

| message | fields |
|---|---|
| `READY` | `resume_step`, `last_seq`, `update_id`, `target` (the current target of the restored state, or null), `target_step` (the last update sample of that state), `summary`; several walkers: `state` when the shared Sidecar resumed from a newer state than this walker's (§7) |
| `ACK` | `ack_seq`, sent on receipt, before processing |
| `RESULT` | `step` (of the sample), `sample_seq`, `update_id` (int; +1 whenever the target differs from the previous target), `parameters` (full target set: global parameters and/or `{bias name: table values}`; null when the method drives nothing), `summary` (methods with large targets, e.g. MetaD `{hills, table_points}`; else null) |
| `CHECKPOINT_DONE` | `step`, `ckpt_seq`, `state` (schema `esc.sidecar_state.v2`: run, walker, step, seq (several walkers: a map walker → seq, and `ckpt_seq` is this walker's entry), segment length, stride, method, bias definitions, both lanes' state, each log's line count and last line) |
| `PONG` | `queue` and `processing` per lane; `active_session`; `ping_sent_seq`; `received_seq` (last seq received in this session); `last_result_step` and `last_done_step` (last RESULT / DONE queued for this session) |
| `ERROR` | `code`, `detail`, `ref_seq`; `OUT_OF_ORDER` adds `expected_seq` |

Error codes:
- `NEED_HELLO`: a sequenced message arrived with no open session.
- `OUT_OF_ORDER`: a seq gap.
- `BAD_MESSAGE`, `CONFIG_MISMATCH`, `STATE_CONFLICT`.
- `INTERNAL`: a lane raised an exception; the worker exits right after sending it.
- `CV_OUTSIDE_GRID` (2026-10-19): the MetaD method met a CV value outside its grid (PLUMED stops there too; physics
  contract §5). The worker exits as for `INTERNAL`, but the MD raises `SidecarError` at once instead of relaunching:
  a replay would fail the same way. The MD normally stops earlier, at its own readout check.

Duplicates (seq < expected) are re-ACKed and not processed again.

## 4. Sidecar internals and checkpoints

- **I/O thread** owns the ROUTER. It validates, ACKs, answers PING, and dispatches to two lanes in seq order.
- **Method lane** (critical, §5.4): method state, `RESULT`s (sent first, then logged), `results.jsonl`,
  `commits.jsonl`, `hills.jsonl` (MetaD).
- **Analysis lane** (deferrable): sample statistics, `samples.jsonl`.
  - A slow analysis lane never delays a `RESULT`.
  - It does delay `CHECKPOINT_DONE`, so in strict mode heavy analysis slows the MD at its checkpoints. Keep heavy
    analysis off the checkpoint path, or checkpoint less often.
- **Checkpoint = a message, not a file** (esc.v2): the state (`step`, `seq`, the bias definitions, both lanes' state,
  the line count and last line of each log at that seq) goes into `CHECKPOINT_DONE`; the MD writes it into its own
  `state.json` (atomic, no fsync; its float64 arrays in `tables_<step>.npz` since 2026-11-27, §5) together with its OpenMM checkpoint. Rollback truncates the logs to the recorded
  counts, crash-safe (tmp + rename).
- **Each lane's part is copied when the lane reaches the CHECKPOINT** (a JSON round trip), not when the joint
  completes. The lanes keep going: in async mode samples after the CHECKPOINT are already queued, and the faster lane
  runs ahead of the slower one. Before this copy (review P0-1, 2026-10-16) the state could hold hills and statistics
  from after its own step, which duplicated hills after a resume; `tests/metad`
  `test_async_slow_analysis_states_and_resume` reproduces that without the copy and passes with it.
- **Storage** (`sidecar/state_store.py`; since R5 a shim for `molink/runtime/state_store.py`):
  - work directory `<base>/om_es-<user>/<absolute durable path as nested directories>`, base `/dev/shm` by default
    (`sidecar_work_base=` / `--sidecar-work-base` to change it; the base itself is never used or removed); stable
    across MD/Sidecar restarts on the same node: the logs and `stats.json`;
  - durable directory (default `<MD outdir>/sidecar`): `config.yaml`, `incarnation`, `sidecar.log`, `worker.out`,
    `pids.txt`, and the log mirror. A background thread copies new log bytes every `mirror_every_s` (default 10 s)
    and at exit; a log truncated by a rollback is rewritten whole (generation counter);
  - a clean `BYE` deletes the work directory and its empty parents after the last mirror, only if that mirror
    succeeded; a killed Sidecar leaves it (the next start on the same node continues from it);
  - lost work directory (reboot, other node): logs are seeded from the mirror;
  - stale work directory (left by another run of the same output directory on this node): on rollback the log's line
    at the recorded count must equal the state's `tails`; if not, the durable mirror is used if it matches;
  - lines the state expects that no copy has (the mirror's last ≤ `mirror_every_s`) are filled with
    `{"missing": true}` and logged.
- **NFS cost.** (2026-11-06: the MD's own checkpoint files are now written by a background thread by default,
  `docs/archive/design_async_checkpoint.md`; the CHECKPOINT / CHECKPOINT_DONE exchange is unchanged.) Before v2 every checkpoint and rollback wrote Sidecar files on NFS (a small tmp + rename took 1.4 s on
  the loaded NFS, 2026-10-16, load 7) and strict sync points waited for them. Now the only NFS writes on a sync
  path are the MD's own checkpoint files; the Sidecar's RESULT/DONE paths touch only the work directory.

## 5. MD side (`runtime/sidecar_client.py`, `SidecarRunner` in `runtime/openmm_torchforce.py`; since R5 the code is `molink/runtime/client.py` and `molink/runtime/sidecar_runner.py`, the former a shim, the latter subclassed)

**Update boundaries are decided by the MD.**
- They are the start of a fresh run and every `update_stride`-th segment boundary after it.
- They are counted in segments on the segment grid start_step + k·n (checkpointed as `segment_index` and
  `start_step`), not as `step % n`, so a start step that is not a multiple of n changes nothing.
- A short last segment ends off the grid; that boundary does not advance the counter and is an update boundary only for
  path A with stride 1 (never for MetaD). The next `run()` first completes the segment back to the grid, so an
  extension keeps the update grid (physics_contract §3, §4).
- The MD sets `update` in the `CV_SAMPLE`, and the Sidecar sends a `RESULT` exactly for those samples.
- All other samples only feed statistics.

**Pending buffer.**
- Every sequenced message stays pending until a `CHECKPOINT_DONE` with `ckpt_seq ≥ seq` arrives.
- At an MD checkpoint, `state.json` (written atomically) records:
  - the Sidecar checkpoint (`step`, `seq`) it is consistent with, and its state;
  - the MD's `seq` and `segment_index`;
  - the pending buffer itself;
  - MetaD: the active table and a commit pending at b + 1 (`lag_pending`, `docs/physics_contract.md` §5).
  - （2026-12-07：since 2026-11-27 the float64 arrays among these (MOLINK-leg active table, tables / kernels in the
    Sidecar state) go to `tables_<step>.npz`, written between the `.chk` and `state.json`; state.json keeps
    `{"$npz": key}` placeholders and `sidecar.tables_file`. List tables stay in the JSON.）

**Resync.** The MD closes and reopens its DEALER, which drops undelivered stale messages. It sends
`HELLO(resume = last known Sidecar checkpoint, with its state held in memory)` and replays the whole pending buffer in
seq order. The target in every `READY` is entered as the RESULT of `target_step` unless one is already held; this
covers a sample whose RESULT no replay will regenerate (it lies inside the restored state), e.g. the commit pending at
b + 1 after an MD checkpoint at b. In strict mode a replayed `RESULT` for a step already seen must equal the first one,
otherwise `SidecarStateConflict` is raised; in async mode a different replay is accepted. A resync is triggered by:
- an owned Sidecar process that has exited (then relaunched, at most `max_relaunches` times);
- `ERROR NEED_HELLO` or `OUT_OF_ORDER`. If `expected_seq` is neither covered by the Sidecar checkpoint nor in the
  pending buffer, replay cannot repair it, and the MD raises `SidecarError` instead of resyncing in a loop;
- a `PONG`, by one of three loss checks. They need no timeout, because messages on one connection arrive in order:
  - `active_session` ≠ the MD's session: the Sidecar never got the HELLO; it was restarted, or the HELLO was lost;
  - `received_seq < ping_sent_seq`: a message sent before the PING never arrived;
  - the previous PONG reported the awaited RESULT/DONE as queued, but it has not arrived before this PONG. Queued
    messages leave before the next PONG, so it was lost.
- `ERROR INTERNAL` itself only logs: the worker exits, and process exit or the PONG checks handle the rest.

**Waiting.** Waits happen in strict mode, and at the defined sync points of async mode.
- The MD polls its socket every 0.5 s. While waiting it sends `PING` and logs the Sidecar status every 60 s.
- There is no liveness timeout by default: a paused Sidecar pauses the MD (§5.4).
- Optional `wait_timeout_s` turns a long wait into `SidecarTimeout`. The last joint checkpoint stays intact, so the run
  can be resumed.

| | strict (default) | async-lagged |
|---|---|---|
| start | wait `READY`, then wait for the initial `RESULT` (version 0) | same |
| update boundary b | send sample, **wait** `RESULT(b)`, commit if the target differs | send sample, drain inbox, commit the newest `RESULT` received; record `produced_at_step` ≤ b (normally < b) |
| other boundaries | send sample, do not wait | send sample, drain inbox, commit the newest `RESULT` |
| checkpoint | send `CHECKPOINT`, **wait** `CHECKPOINT_DONE`, then write the MD checkpoint (pending buffer empty) | send `CHECKPOINT`; wait only if the Sidecar is more than K checkpoints behind (backpressure, below; several walkers: always wait, §7). The MD checkpoint records the newest Sidecar checkpoint known and persists the pending buffer |
| end of run | final checkpoint as above, then `BYE` | wait for the final `CHECKPOINT_DONE`. If the owned Sidecar is gone for good: write the MD checkpoint, then `SidecarError` (below) |
| Sidecar slow / paused | MD waits (logged in `sidecar_sync.jsonl`) | MD keeps integrating with the last committed version, until it is K + 1 checkpoints ahead; then it waits at the checkpoint (backpressure) |
| Sidecar crashed, owned | relaunch, resync, continue; results identical | relaunch, resync, continue |
| Sidecar restarted elsewhere (not owned) | MD waits until the new incarnation answers, then resyncs | MD continues and resyncs when the Sidecar is back (waits at a checkpoint once K + 1 ahead) |
| relaunches exhausted | `SidecarError` | warn, continue with the last committed version up to the next checkpoint, write it with the pending buffer, then `SidecarError`. The same command resumes and replays the pending buffer to a new Sidecar |

**Backpressure (design §5.4; user decision D4, 2026-10-17).** Nothing is dropped: every sequenced message stays in
the pending buffer until a Sidecar checkpoint covers it, and the Sidecar processes every message (no sample, hill,
statistic or control message is skipped). The bound comes from blocking the MD at its own checkpoints.
- **One bound covers every queue.** A message in a Sidecar lane queue, in a socket buffer or not yet sent has a seq
  above the newest `ckpt_seq` the MD knows, so it is still in the MD's pending buffer. Sidecar → MD messages (RESULT,
  DONE) are at most one per sample / CHECKPOINT. Bounding the pending buffer therefore bounds the lane queues and the
  socket buffers too.
- **strict, and several walkers:** the MD waits for `CHECKPOINT_DONE(c)` at every checkpoint c (as before), i.e. K = 0.
- **async, one walker:** at its checkpoint c_j the MD waits until it holds the Sidecar checkpoint of c_{j−K}
  (`sidecar: {max_lag_checkpoints: K}`, default **K = 1**; `null` = no bound, for negative controls). The wait is
  logged as `BACKPRESSURE` in `sidecar_sync.jsonl`, only when the MD actually had to wait. Checkpoints still pending
  from before a resume count (their CHECKPOINT messages are in the pending buffer).
- **Bound.** Per checkpoint interval of `checkpoint_every` = c segments the MD sends at most c `CV_SAMPLE`, c
  `COMMITTED` (at most one commit per segment) and one `CHECKPOINT`; the fresh start adds one sample and one commit.
  The MD is at most K + 1 intervals ahead of the newest Sidecar checkpoint it knows, so the pending buffer never holds
  more than (K + 1)·(2c + 1) + 2 messages (about 377 B each as JSON, measured in `tests/_out/sidecar/A_dead`).
- **What K is.** A memory and `state.json` budget (how many restart points the Sidecar may lag behind), not a noise
  threshold. A false block costs one wait at a checkpoint. It happens only when the Sidecar is slower than the MD over
  K intervals, and without the bound the backlog would then grow for the rest of the run.
- **A paused Sidecar** therefore stops an async MD after K + 1 checkpoint intervals (no liveness timeout, as in strict).
- **A Sidecar gone for good** (owned, relaunches used up): the MD finishes the current checkpoint interval with the
  last committed version (§5.4 of the design allows a fixed version with a warning), writes its checkpoint with the
  pending buffer and raises `SidecarError`. A resume of a run that had already reached its last step replays the
  pending buffer and writes a final joint checkpoint. Before 2026-10-17 the MD ran on to the end and the pending
  buffer grew without bound and was rewritten into every `state.json`.
- **Not done** (allowed by §5.4, not needed for a bound): skipping old analysis samples when the analysis lane is
  behind (option for Phase 4's heavy analysis); coalescing intermediate async RESULTs (contract §5 already allows
  skipping tables; an optimisation for 3D grids).

**Not implemented:**
- local fallback, i.e. the MD computing the update itself when the Sidecar is late (§5.3 option 2);
- queue length and lag are logged only while the MD waits;
- `tcp://` across nodes: deferred (§1).

## 6. Files

| Where | File | Content |
|---|---|---|
| MD outdir | `colvar.dat`, `bias_versions.jsonl`, `state.json`, `checkpoint_<step>.chk`, `tables_<step>.npz` (since 2026-11-27) | As in Phase 1. Version records add `update_id` and `produced_at_step` (MetaD: `tables` = the Sidecar summary instead of the table). `state.json` adds a `sidecar` block: Sidecar checkpoint and state, seq, `segment_index`, pending buffer; MetaD: active table, `lag_pending`. Array-valued tables / state arrays are in `tables_<step>.npz` (named by `sidecar.tables_file`, §5) |
| MD outdir | `sidecar_sync.jsonl` | One line per wait: `step`, `what` (`READY`, `RESULT`, `CHECKPOINT_DONE`, `BACKPRESSURE`), `wait_s`, `incarnation` (wall clock, not reproducible); `BACKPRESSURE` lines add `behind` (the Sidecar checkpoint step waited for) and `pending` (buffer length before the wait) |
| Sidecar durable dir (default `<MD outdir>/sidecar`) | `config.yaml`, `incarnation`, `sidecar.log`, `worker.out`, `pids.txt` | Config copy, start counter, log, stdout/stderr, PIDs launched by the MD |
| Sidecar work dir (mirrored to the durable dir) | `stats.json`, `samples.jsonl`, `results.jsonl`, `commits.jsonl`, `hills.jsonl` (MetaD) | Statistics at the last checkpoint or rollback; processed samples; results sent (MetaD: summary instead of the table); commits reported; hills deposited (step, time, centre, height as deposited, walker) |
| MD outdir, with `run.trajectory` (2026-11-02) | `trajectory.dcd` (or `run.trajectory.file`; `<stem>_from<step>.dcd` after a layout change) | DCD frames at boundaries on the every_steps grid; cut back to the checkpoint on resume (physics_contract §3) |
| MD outdir / Sidecar durable dir, only with `OM_ES_TIMING=1` (diagnostics, 2026-11-02) | `md_timing.jsonl`, `timing.jsonl` | `time.monotonic()` stamps of every waited RESULT: MD sample sent, `step(1)` returned, wait start, RESULT in, committed; Sidecar received, dispatched, lane start, on_sample done, prepare done, emitted, sent. The Sidecar keeps them in memory and writes at exit. Off by default; `experiments/2026-11-02_perf_sidecar/analyze_timing.py` joins them |
| several walkers: `<outdir>/` | `pids.txt`, `sidecar/`, `w<k>/` | PIDs started by the launcher; the shared Sidecar's durable dir; walker k's MD outdir (as above, plus `walker.log` and its last two checkpoints `checkpoint_<step>.chk` + `state_<step>.json` (+ `tables_<step>.npz`)) |

**Methods** (`sidecar/methods`):
- `schedule`: the biases' `update_schedule`.
- `probe`: diagnostics for protocol tests. Its target depends on every sample and on its state.
- `metad`: (WT-)MetaD hills and grid, PLUMED semantics (`docs/physics_contract.md` §5).
- `string` (2026-10-21): restrained string, several walkers only (one image per walker), strict only; the MD adds
  `metric` (the d × d CV metric tensor at the readout) to every CV_SAMPLE; RESULT / READY carry the walker's own
  centres (method attribute `per_walker_targets`); one record per iteration in `string.jsonl`. Option
  `sidecar.string.fixed_metric` (2026-10-22, negative controls): a d × d matrix used instead of the readout metric; the
  readout average is then logged as `metric_readout`.
- `eabf` (2026-10-20): subsampled eABF + CZAR, one walker; the MD adds `aux: {"lambda": [...]}` to every CV_SAMPLE
  (the extended variable read at the boundary; optional field, other methods ignore it); colvar.dat gets a
  `<cv>_lambda` column (`docs/physics_contract.md` §5.2).
- `opes` (2026-10-20): OPES_METAD kernels, one walker (several since 2026-11-23, `on_round`, physics_contract §6); the
  target is V on the table grid (since module 0.8.22 on the MOLINK leg, 2-D non-periodic: `{kernels, zed, kdenorm}`,
  physics_contract §5.1 MD table); `hills.jsonl` holds one
  record per deposited kernel (step, time, centre, sigma, height, logweight, nker, zed) (`docs/physics_contract.md` §5.1).
- （2026-12-07：also registered in `sidecar/methods/__init__.py` `METHODS`）`opes_explore`, `ves`, `opes_expanded`,
  `pbmetad` (physics_contract §5.1c, §5.1d, §5.1e, §5.1b; one walker); `composite` (§5.1f, §6: 1–4 metad / opes_metad
  components); `lowrank_opes` (§5.1, `docs/design_lowrank_opes.md`).

## 7. Multiple walkers: one shared Sidecar (decision D2, Phase 3; `sidecar/multi.py`, `runtime/multiwalker.py`; since R5 shims for `molink/runtime/multi.py`, `molink/runtime/multiwalker.py`)

ZeroMQ takes the place of PLUMED's `WALKERS_MPI`. With `sidecar: {walkers: N}` (N > 1) the Sidecar is a
`MultiWorker`. N walker MD processes connect to its ROUTER, each as a DEALER with identity `<run_id>/<k>`. The
semantics are in `docs/physics_contract.md` §6.

**Who starts what.** The launcher `runtime.multiwalker.run_walkers` (or `examples/.../wtmetad.py --walkers N`) starts
the Sidecar and the N walker processes and records their PIDs in `<outdir>/pids.txt`. Each walker runs
`SidecarRunner(walker_id=k, endpoint=..., launch=False)` in `<outdir>/w<k>/`. The walkers never start the Sidecar.

**Per-walker connection state.** Every walker has its own session, seq numbering (1, 2, … per walker), expected seq,
PING/PONG fields and outbox. The outbox holds the RESULT/DONE messages sent to that walker since its last DONE. Sidecar
messages carry the walker they are for in `walker_id`.

**Start / resume barrier.**
- A fresh Sidecar (a new run, or a relaunch after a crash) waits until every walker has sent HELLO.
- During that wait, a walker's PONG reports its pending HELLO session. Messages it sends after its HELLO are kept,
  not answered with NEED_HELLO.
- It then takes the newest Sidecar state any walker brings (`resume_state` with the largest step). The state is
  shared, so a walker that missed the last DONE receives that state in READY (`state` field). Its client adopts it
  as if the DONE had arrived.
- Each walker's expected seq becomes `state.seq[k] + 1`. Replayed messages at or below that seq are re-ACKed and
  ignored.
- HELLO carries `sent_seq` (the MD's current seq). If a walker's `sent_seq` is below the state's seq for it, its MD
  restarted from a checkpoint older than the shared state. Then every walker gets `STATE_CONFLICT`: all walkers must
  resume from a common checkpoint.

**Re-attach.** After the barrier, a HELLO from one walker (lost message, `NEED_HELLO`, `OUT_OF_ORDER`) does not roll
back the shared state.
- The walker keeps its expected seq.
- It gets a READY (with the newest state, if its own is older) and its outbox again (re-stamped with the new session).
- If its `sent_seq` is below what was already processed, it is refused (`STATE_CONFLICT`).

**Checkpoint barrier (consistent cuts).**
- After walker k's `CHECKPOINT(c)`, the I/O thread holds walker k's further messages (they are ACKed) until every
  walker has sent `CHECKPOINT(c)`. Only then do both lanes get one joint checkpoint.
- So a Sidecar state contains, for every walker, exactly its messages up to its `CHECKPOINT(c)`. `state.seq` is a map
  `{walker: seq}`, and each walker's `CHECKPOINT_DONE.ckpt_seq` is its own entry.
- With several walkers, **async checkpoints are sync points too**: each MD waits for its `CHECKPOINT_DONE`. Walkers
  therefore stay within one checkpoint interval of each other. They keep two checkpoints, and a walker that runs
  ahead is held for at most one interval (review P1-3).
- Walkers must share `segment_steps` and the run layout (`checkpoint_every`, start step, total steps). HELLO carries
  the layout as `shape`, and the start barrier refuses every walker if the layouts differ (`CONFIG_MISMATCH`).
  Without this check, rounds and checkpoint barriers could never meet and the run would hang.

**MD checkpoints with several walkers.**
- Each walker keeps its last two checkpoints (`state_<step>.json` + `checkpoint_<step>.chk`, + `tables_<step>.npz` since 2026-11-27) and writes one at the
  start of a fresh run, so a common resume point exists from the beginning.
- A crash between walkers writing checkpoint c can leave some walkers at c and others at the previous one.
  `run_walkers` resumes every walker from the newest step that all of them have (`resume_from`). A walker resumed
  this way deletes its newer checkpoints (an abandoned timeline) at once, so a second crash cannot resume from them.

**Failures.**
- **A walker exits with an error:** the launcher kills the other walkers and the Sidecar (by PID) and returns that
  code. Running the same command again resumes all of them. This is like an MPI job: there is no single-walker
  restart while the others go on.
- **The Sidecar exits:** the launcher relaunches it (`max_relaunches`, default 3), and the walkers resync through the
  start barrier. If some walkers have already finished, a new Sidecar could not gather them, so the launcher stops
  the rest and asks for a rerun.
- **A clean Sidecar exit (rc 0, every walker sent BYE)** is not a crash.
- **The launcher gets SIGTERM / SIGINT:** it kills its children first.
- **The launcher disappears (SIGKILL):** walkers notice through `OM_ES_LAUNCHER_PID` (at every boundary and while
  waiting) and stop; the Sidecar exits through `--parent-pid`.
- **async with several walkers:** after a relaunch the hills are re-deposited in another arrival order, so replayed
  RESULTs may differ. This is accepted as a valid async history: the RESULT conflict check and the pending-commit
  `update_id` check apply to strict only (review P1-1, P1-2).
- **Re-attach vs. a RESULT being sent:** these are serialised by a lock, so the RESULT is either in the re-sent outbox
  or on the new session (review P2-2).

**Logs** (in the Sidecar's durable dir, mirrored from the work dir):
- `samples.jsonl` and `commits.jsonl` carry `walker`;
- `hills.jsonl` carries `walker`, in deposition order;
- `results.jsonl` has one record per round;
- `stats.json` holds per-walker statistics.

**Supported methods:** those with `on_round`, currently `metad`.（2026-12-07：`on_round` now exists in `metad`, `string`,
`opes`, `composite`, `lowrank_opes`; the api (`runtime/api.py`) accepts walkers > 1 only for `metad`, `opes`, `composite`）
