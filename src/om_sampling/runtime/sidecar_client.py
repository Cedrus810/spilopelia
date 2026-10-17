"""MD side of the Sidecar protocol (docs/protocol.md §5): sequencing, pending buffer, resync after a reconnect or a
Sidecar restart, loss detection, and the wait loop used at sync points. No torch / OpenMM imports.
"""
from __future__ import annotations

import time

from ..transport import protocol as P
from ..transport.zmq import DealerChannel


class SidecarError(RuntimeError):
    pass


class SidecarTimeout(SidecarError):
    pass


class SidecarStateConflict(SidecarError):
    pass


class SidecarClient:
    """
    results: {step: RESULT} received in the current timeline; done: {step: CHECKPOINT_DONE};
    sc_ckpt: (step, seq) of the newest Sidecar checkpoint known (None, 0 before the first one), and sc_state its
    state (esc.v2: the Sidecar keeps no files; the MD stores sc_state in its own checkpoint and hands it back in HELLO);
    ready: the last READY (carries update_id and the current target);
    gone: the owned Sidecar process is dead and may not be relaunched any more.
    """

    def __init__(self, endpoint: str, run_id: str, walker_id: int = 0, *, cv_names, segment_steps: int,
                 update_stride: int, method: str = "schedule", biases=(), mode: str = "strict", process=None,
                 max_relaunches: int = 3, wait_timeout_s: float | None = None, log=None, poll_s: float = 0.5,
                 status_every_s: float = 60.0, shape: dict | None = None, parent_pid: int | None = None):
        """shape: run layout the shared Sidecar of several walkers checks across walkers (checkpoint_every, start
        step, total steps). parent_pid: the launcher of several walkers; a wait raises SidecarError once it is gone."""
        if mode not in ("strict", "async"):
            raise ValueError(f"mode {mode!r}: 'strict' or 'async'")
        self.run_id, self.walker_id, self.mode = run_id, int(walker_id), mode
        self.cv_names, self.segment_steps, self.update_stride = list(cv_names), int(segment_steps), int(update_stride)
        self.method, self.biases = method, list(biases)
        self.shape, self.parent_pid = shape, parent_pid
        self.process, self.max_relaunches, self.wait_timeout_s = process, int(max_relaunches), wait_timeout_s
        self.log = log or (lambda m: print(m, flush=True))
        self.poll_s, self.status_every_s = float(poll_s), float(status_every_s)
        self.chan = DealerChannel(endpoint, f"{run_id}/{walker_id}")
        self.seq, self.pending = 0, []
        self.sc_ckpt = (None, 0)
        self.sc_state = None
        self.ready = None
        self.session = None
        self.incarnation = None
        self.awaiting_ready = False
        self.results, self.done = {}, {}
        self.acked = 0
        self.status = None
        self._want = None        # ("result" | "done", step) while wait() is blocked on it
        self._prev_pong = None   # previous PONG of this session (loss detection, see _handle)
        self.relaunches = 0
        self.resyncs = 0
        self.gone = False

    # ---- session
    def open(self, resume_step=None, resume_seq: int = 0, seq: int | None = None, pending=(), resume_state=None) -> float:
        """Start (resume_step None) or resume from Sidecar checkpoint (resume_step, resume_seq) whose state is
        `resume_state` (from the MD checkpoint); replays `pending`. Waits for READY (a defined sync point in both modes).
        Returns the wait time."""
        if resume_step is not None and resume_state is None:
            raise SidecarError(f"resume from Sidecar checkpoint {resume_step} needs its state (MD checkpoint)")
        self.seq = int(resume_seq if seq is None else seq)
        self.pending = [dict(m) for m in pending]
        self.sc_ckpt = (resume_step, int(resume_seq))
        self.sc_state = resume_state
        if self.process is not None and not self.process.alive():
            pid = self.process.launch()
            self.log(f"sidecar launched, pid {pid} ({self.process.outdir})")
        self._hello("open")
        return self.wait(lambda: not self.awaiting_ready, "READY")

    def _hello(self, why: str) -> None:
        self.chan.reopen()  # drops undelivered messages of the old socket
        self.session = time.time_ns()
        self.awaiting_ready = True
        self._prev_pong = None
        step, seq = self.sc_ckpt
        self.chan.send(P.make(P.HELLO, self.run_id, self.walker_id, self.session, resume_step=step, resume_seq=seq,
                              resume_state=self.sc_state, sent_seq=self.seq, shape=self.shape, cv_names=self.cv_names, segment_steps=self.segment_steps,
                              update_stride=self.update_stride, mode=self.mode, method=self.method,
                              biases=self.biases))
        for m in self.pending:
            self.chan.send(dict(m, session=self.session))
        self.log(f"sidecar HELLO ({why}): session {self.session}, resume from sidecar checkpoint step {step} "
                 f"seq {seq}, replaying {len(self.pending)} pending messages")

    def _resync(self, why: str) -> None:
        self.resyncs += 1
        self._hello(f"resync {self.resyncs}: {why}")

    # ---- sending
    def send(self, kind: str, step: int, **fields) -> dict:
        m = P.make(kind, self.run_id, self.walker_id, self.session, self.seq + 1, int(step), **fields)
        P.encode(m)  # refuse (e.g. NaN) before the message enters the pending buffer
        self.seq += 1
        self.pending.append(m)
        if not self.gone:
            self.chan.send(m)
        return m

    def _ping(self) -> None:
        self.chan.send(P.make(P.PING, self.run_id, self.walker_id, self.session, sent_seq=self.seq))

    # ---- receiving
    def _handle(self, m: dict) -> None:
        kind = m["message"]
        if kind == P.ERROR and m["session"] is None and m["code"] == "BAD_MESSAGE":
            raise SidecarError(f"sidecar could not decode an MD message: {m['detail']}")
        if m["session"] != self.session:
            return  # reply to an older session (before a resync / reopen)
        if kind == P.ACK:
            self.acked = max(self.acked, m["ack_seq"])
        elif kind == P.READY:
            self.awaiting_ready = False
            self.ready = m
            st = m.get("state")
            if st is not None and m["resume_step"] is not None and \
                    (self.sc_ckpt[0] is None or m["resume_step"] > self.sc_ckpt[0]):
                # several walkers: the shared Sidecar resumed from a newer state than ours (we missed its DONE)
                self.sc_ckpt, self.sc_state = (m["resume_step"], m["last_seq"]), st
                self.done[m["resume_step"]] = {k: v for k, v in m.items() if k != "state"}
                self.pending = [p for p in self.pending if p["seq"] > m["last_seq"]]
            if m.get("target_step") is not None and m["target_step"] not in self.results:
                # the target of the restored state: needed when its sample is covered by that state (no replay
                # regenerates it), e.g. the commit pending at b + 1 after a checkpoint at b
                self.results[m["target_step"]] = {"step": m["target_step"], "update_id": m["update_id"],
                                                  "parameters": m["target"], "summary": m.get("summary")}
            if self.incarnation is not None and m["incarnation"] != self.incarnation:
                self.log(f"sidecar incarnation {self.incarnation} -> {m['incarnation']}")
            self.incarnation = m["incarnation"]
        elif kind == P.RESULT:
            prev = self.results.get(m["step"])
            # strict only: an async replay may legitimately produce another target (several walkers: hills deposited
            # in arrival order, which differs after a relaunch)
            if self.mode == "strict" and prev is not None and \
                    (prev["update_id"], prev["parameters"]) != (m["update_id"], m["parameters"]):
                raise SidecarStateConflict(
                    f"replayed RESULT for step {m['step']} differs: update_id {prev['update_id']} -> {m['update_id']}, "
                    f"parameters {prev['parameters']} -> {m['parameters']}")
            self.results[m["step"]] = m
        elif kind == P.CHECKPOINT_DONE:
            self.done[m["step"]] = {k: v for k, v in m.items() if k != "state"}  # states are large; keep the newest only
            if m["ckpt_seq"] > self.sc_ckpt[1]:
                self.sc_ckpt = (m["step"], m["ckpt_seq"])
                self.sc_state = m["state"]
                self.pending = [p for p in self.pending if p["seq"] > m["ckpt_seq"]]
                newest = max(self.results) if self.results else None
                self.results = {s: r for s, r in self.results.items() if s > m["step"] or s == newest}
        elif kind == P.PONG:
            self._on_pong(m)
        elif kind == P.ERROR:
            e = m.get("expected_seq")
            if m["code"] == "OUT_OF_ORDER" and e is not None and e > self.sc_ckpt[1] \
                    and not any(p["seq"] == e for p in self.pending):
                raise SidecarError(f"sidecar expects seq {e}, which the MD can no longer replay "
                                   f"(pending {[p['seq'] for p in self.pending]}): sequence hole on the MD side")
            if m["code"] in ("NEED_HELLO", "OUT_OF_ORDER"):
                self._resync(f"ERROR {m['code']} from incarnation {m['incarnation']}: {m['detail']}")
            elif m["code"] == "INTERNAL":  # the worker exits right after this; process exit / PONG handle the rest
                self.log(f"WARNING sidecar internal error (it exits now):\n{m['detail']}")
            else:
                raise SidecarError(f"sidecar ERROR {m['code']}: {m['detail']}")

    def _on_pong(self, m: dict) -> None:
        """Loss detection without timeouts (messages on one connection arrive in order):
          * active_session != ours: the Sidecar never got our HELLO (restarted, or HELLO lost) -> resync;
          * received_seq < ping_sent_seq: a message sent before this PING never arrived -> resync (replay);
          * the previous PONG said RESULT/DONE for the step we wait for was already queued, yet it has not arrived
            before this PONG (queued messages leave before the next PONG) -> it was lost -> resync (regenerated)."""
        self.status = m
        prev, self._prev_pong = self._prev_pong, m
        if m["active_session"] != self.session:
            self._resync(f"sidecar incarnation {m['incarnation']} has no session (HELLO lost or sidecar restarted)")
            return
        if m["received_seq"] is not None and m["received_seq"] < m["ping_sent_seq"]:
            self._resync(f"sidecar received up to seq {m['received_seq']}, MD had sent {m['ping_sent_seq']}")
            return
        if prev is not None and self._want is not None:
            what, step = self._want
            claimed = prev["last_result_step"] if what == "result" else prev["last_done_step"]
            have = self.results if what == "result" else self.done
            if claimed is not None and claimed >= step and step not in have:
                self._resync(f"{what} for step {step} was sent (sidecar reached {claimed}) but never arrived")

    def _check_process(self) -> None:
        if self.process is None or self.gone or self.process.alive():
            return
        rc = self.process.returncode()
        if self.relaunches >= self.max_relaunches:
            self.gone = True
            self.log(f"WARNING sidecar pid {self.process.pid} exited (rc {rc}); {self.relaunches} relaunches used, "
                     f"max_relaunches {self.max_relaunches}: no further relaunch")
            if self.mode == "strict":
                raise SidecarError(f"sidecar exited (rc {rc}) and max_relaunches={self.max_relaunches} is used up")
            return
        self.relaunches += 1
        pid = self.process.launch()
        self.log(f"WARNING sidecar exited (rc {rc}); relaunch {self.relaunches}/{self.max_relaunches}: pid {pid}")
        self._resync("relaunched")

    def poll(self) -> None:
        """Non-blocking: handle everything queued, and relaunch an owned Sidecar that has exited."""
        while True:
            m = self.chan.recv(0)
            if m is None:
                break
            self._handle(m)
        self._check_process()

    def wait(self, cond, what: str, want: tuple | None = None, allow_gone: bool = False) -> float:
        """Block until cond(). No liveness timeout unless wait_timeout_s is set: a paused Sidecar pauses the MD
        (v0.3 §5.4). want = ("result" | "done", step) enables lost-reply detection. allow_gone: return (instead of
        raising) once the owned Sidecar is gone for good. Returns the wait time in seconds."""
        t0 = time.time()
        last_tick = last_status = t0
        self._want = want
        try:
            while not cond():
                if self.gone:
                    if allow_gone:
                        break
                    raise SidecarError(f"waiting for {what}, but the sidecar is gone")
                m = self.chan.recv(int(self.poll_s * 1000))
                if m is not None:
                    self._handle(m)
                now = time.time()
                if now - last_tick < self.poll_s or cond():
                    continue
                last_tick = now
                self._check_process()
                if self.parent_pid is not None and not _alive(self.parent_pid):
                    raise SidecarError(f"waiting for {what}, but the launcher (pid {self.parent_pid}) is gone")
                if self.wait_timeout_s is not None and now - t0 > self.wait_timeout_s:
                    raise SidecarTimeout(f"waited {now - t0:.1f} s for {what} (wait_timeout_s {self.wait_timeout_s})")
                if not self.gone:
                    self._ping()
                if now - last_status >= self.status_every_s:
                    last_status = now
                    st = self.status
                    self.log(f"waiting {now - t0:.0f} s for {what}; last PONG: "
                             f"{None if st is None else {k: st[k] for k in ('incarnation', 'queue', 'processing')}}")
        finally:
            self._want = None
        return time.time() - t0

    def bye(self) -> None:
        if not self.gone:
            self.chan.send(P.make(P.BYE, self.run_id, self.walker_id, self.session))

    def close(self, linger_ms: int = 0) -> None:
        self.chan.close(linger_ms)


def _alive(pid: int) -> bool:
    import os
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
