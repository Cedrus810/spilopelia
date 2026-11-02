"""Sidecar worker process (v0.3 §5, docs/protocol.md). No torch, no OpenMM: it runs on CV samples and plain data.

    python -m om_sampling.sidecar.worker --config <config.yaml> --outdir <durable dir> --endpoint <ipc://...>
        --run-id <id> [--workdir <fast dir>] [--walker-id 0] [--parent-pid PID]

Storage (decision D3, sidecar.state_store): logs live in the fast work directory (default under /dev/shm) and are
mirrored to the durable directory by a background thread. There are no Sidecar checkpoint files: CHECKPOINT_DONE carries
the state, the MD keeps it in its own checkpoint and hands it back in HELLO.

Threads:
  * I/O (main): owns the ROUTER socket; validates, ACKs on receipt, answers PING at once, dispatches in seq order.
  * method lane (critical): the method (sidecar.methods) and RESULTs at update boundaries.
  * analysis lane (deferrable): sample statistics. A slow analysis lane never delays a RESULT.
Joint operations (HELLO = rollback/reset, CHECKPOINT) go to both lanes; the lane that finishes last completes them.

Config: the `sidecar:` section of the YAML config.
    method: schedule          # sidecar.methods.METHODS
    update_stride: 1          # must equal the MD's; the MD flags update boundaries (every stride-th segment)
    mirror_every_s: 10        # how often the work-directory logs are copied to the durable directory
    inject:                   # tests only
      delay: [{lane: method|analysis, step: 200, seconds: 2.0}]
      crash: [{lane: method|analysis, step: 200, incarnation: 1}]
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import sys
import threading
import time
import traceback

import zmq

from ..spec import load_config
from ..transport import protocol as P
from ..transport.zmq import RouterChannel
from .methods.metad import CVOutsideGridError
from . import state_store as S
from .methods import SampleStatistics, make_method

LANES = ("method", "analysis")
# diagnostics (S1 cost ledger, 2026-11-02): with OM_ES_TIMING set, monotonic timestamps of every RESULT path are kept in
# memory and written to <durable dir>/timing.jsonl at exit; off by default, nothing else changes
TIMING = bool(os.environ.get("OM_ES_TIMING"))


class Joint:
    """A HELLO or CHECKPOINT handled by both lanes; complete() runs once, in the lane that finishes last."""

    def __init__(self, kind: str, msg: dict, ctx: dict, data=None):
        self.kind, self.msg, self.ctx, self.data = kind, msg, ctx, data
        self.parts, self.lock = {}, threading.Lock()

    def put(self, lane: str, part) -> bool:
        with self.lock:
            self.parts[lane] = part
            return len(self.parts) == len(LANES)


class Worker:
    def __init__(self, config_path: str, outdir: str, endpoint: str, run_id: str, walker_id: int = 0,
                 parent_pid: int | None = None, workdir: str | None = None):
        self.t0 = time.time()
        self.cfg = load_config(config_path)
        self.opts = dict(self.cfg.extra.get("sidecar", {}))
        self.outdir, self.endpoint, self.run_id, self.walker_id = outdir, endpoint, run_id, int(walker_id)
        self.parent_pid = parent_pid
        self.workdir = workdir or S.default_workdir(outdir)
        os.makedirs(outdir, exist_ok=True)
        os.makedirs(self.workdir, exist_ok=True)
        self._logfh = open(os.path.join(outdir, "sidecar.log"), "a")
        self.incarnation = S.next_incarnation(outdir)
        self.cv_names = [c.name for c in self.cfg.cvs]
        self.periods = [c.period for c in self.cfg.cvs]
        self.method_name = self.opts.get("method", "schedule")
        self.update_stride = int(self.opts.get("update_stride", 1))
        inject = self.opts.get("inject", {}) or {}
        self.inject_delay = {(d["lane"], int(d["step"])): float(d["seconds"]) for d in inject.get("delay", [])}
        self.inject_crash = {(d["lane"], int(d["step"])) for d in inject.get("crash", [])
                             if int(d.get("incarnation", 1)) == self.incarnation}
        # I/O thread state
        self.session = None
        self.session_open = False
        self.expected_seq = None
        self.segment_steps = None
        self.stopping = False
        # lane state (each lane touches only its own)
        self.method = make_method(self.method_name, self.cfg, self.opts)
        self.update_id, self.last_target, self.target_step = 0, None, None
        self.stats = SampleStatistics(self.cv_names, self.periods)
        names = ["results", "commits", "samples"] + (["hills"] if hasattr(self.method, "new_hills") else []) \
            + ([self.method.log_name] if hasattr(self.method, "log_name") else [])  # string: string.jsonl
        self.logs = {n: S.JsonlLog(os.path.join(self.workdir, f"{n}.jsonl"), os.path.join(outdir, f"{n}.jsonl"),
                                   warn=self.log) for n in names}
        self.method_logs = [n for n in names if n != "samples"]
        self.p_stats = os.path.join(self.workdir, "stats.json")
        self.mirror = S.LogMirror(self.logs.values(), [(self.p_stats, os.path.join(outdir, "stats.json"))],
                                  every_s=float(self.opts.get("mirror_every_s", 10.0)), warn=self.log)
        self.queues = {lane: queue.Queue() for lane in LANES}
        self.processing = {lane: None for lane in LANES}
        self.last_emitted = {"result": None, "done": None}  # (session, step) of the last RESULT / CHECKPOINT_DONE queued
        self.biases_json = _json_norm([b.to_dict() for b in self.cfg.biases])
        self.outq = queue.Queue()
        self.zctx = zmq.Context.instance()
        self.wake_addr = f"inproc://om_es_wake_{id(self)}"
        self._tls = threading.local()
        self.timing = {}         # OM_ES_TIMING: sample seq -> {stage: time.monotonic()}

    # ---- logging / output
    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{time.time() - self.t0:8.1f}s inc {self.incarnation}] {msg}\n"
        self._logfh.write(line)
        self._logfh.flush()

    def msg(self, kind: str, session, step=None, **fields) -> dict:
        """`session`: the MD session this message answers (a ctx dict from a lane item, or the raw session)."""
        if isinstance(session, dict):
            session = session["session"]
        return P.make(kind, self.run_id, self.walker_id, session, None, step, incarnation=self.incarnation, **fields)

    def emit(self, ctx: dict, m: dict) -> None:
        """From a lane thread: queue for the I/O thread and wake it."""
        self.outq.put((ctx["ident"], m))
        sock = getattr(self._tls, "push", None)
        if sock is None:
            sock = self._tls.push = self.zctx.socket(zmq.PUSH)
            sock.setsockopt(zmq.LINGER, 0)
            sock.connect(self.wake_addr)
        sock.send(b"")

    # ---- I/O thread
    def on_message(self, ident: bytes, body: list[bytes]) -> None:
        t_recv = time.monotonic() if TIMING else None
        try:
            m = P.decode(body)
        except P.ProtocolError as e:
            self.router.send(ident, self.msg(P.ERROR, None, code="BAD_MESSAGE", detail=str(e), ref_seq=None))
            return
        if m["run_id"] != self.run_id or m["walker_id"] != self.walker_id:
            self.router.send(ident, self.msg(P.ERROR, m["session"], code="BAD_MESSAGE", ref_seq=m["seq"],
                                             detail=f"run {m['run_id']}/{m['walker_id']} != {self.run_id}/{self.walker_id}"))
            return
        kind = m["message"]
        if kind == P.PING:
            # Everything the MD sent before this PING on the same connection has been read by now (in-order
            # delivery), and every RESULT / DONE reported as queued here leaves before the next PONG.
            ours = self.session_open and m["session"] == self.session
            last = {k: (v[1] if v is not None and v[0] == m["session"] else None) for k, v in self.last_emitted.items()}
            self.router.send(ident, self.msg(P.PONG, m["session"], queue={k: q.qsize() for k, q in self.queues.items()},
                                             processing=dict(self.processing), active_session=self.session,
                                             ping_sent_seq=m["sent_seq"],
                                             received_seq=self.expected_seq - 1 if ours else None,
                                             last_result_step=last["result"], last_done_step=last["done"]))
        elif kind == P.BYE:
            if self.session is not None and m["session"] != self.session:
                self.log(f"ignore BYE of stale session {m['session']} (current {self.session})")
                return
            self.log("BYE received")
            self.stopping = True
            for q in self.queues.values():
                q.put(None)
        elif kind == P.HELLO:
            self.on_hello(ident, m)
        else:
            if t_recv is not None:
                m["_t_recv"] = t_recv
            self.on_sequenced(ident, m)

    def on_hello(self, ident: bytes, m: dict) -> None:
        ctx = {"ident": ident, "session": m["session"]}
        err = None
        if m["cv_names"] != self.cv_names:
            err = ("CONFIG_MISMATCH", f"cv_names {m['cv_names']} != sidecar config {self.cv_names}")
        elif int(m["update_stride"]) != self.update_stride:
            err = ("CONFIG_MISMATCH", f"update_stride {m['update_stride']} != sidecar config {self.update_stride}")
        elif m["method"] != self.method_name:
            err = ("CONFIG_MISMATCH", f"method {m['method']!r} != sidecar config {self.method_name!r}")
        elif _json_norm(m["biases"]) != self.biases_json:
            err = ("CONFIG_MISMATCH", "bias definitions of the MD and the sidecar config differ")
        ckpt = None
        if err is None and m["resume_step"] is not None:
            ckpt = m["resume_state"]
            if not isinstance(ckpt, dict) or ckpt.get("schema") != S.STATE_SCHEMA:
                err = ("STATE_CONFLICT", f"resume from step {m['resume_step']} without a {S.STATE_SCHEMA} state")
            elif (ckpt["run_id"], ckpt["walker_id"], ckpt["step"]) != (self.run_id, self.walker_id, m["resume_step"]):
                err = ("STATE_CONFLICT", f"state is run {ckpt['run_id']}/{ckpt['walker_id']} step {ckpt['step']}, "
                                         f"HELLO resumes {self.run_id}/{self.walker_id} step {m['resume_step']}")
            else:
                if ckpt["seq"] != m["resume_seq"]:
                    err = ("STATE_CONFLICT", f"checkpoint {m['resume_step']} is at seq {ckpt['seq']}, MD resumes at {m['resume_seq']}")
                elif ckpt["segment_steps"] != m["segment_steps"]:
                    err = ("CONFIG_MISMATCH", f"segment_steps {m['segment_steps']} != checkpoint {ckpt['segment_steps']}")
                elif (ckpt["method_name"], ckpt["update_stride"]) != (self.method_name, self.update_stride):
                    err = ("CONFIG_MISMATCH", f"checkpoint has method {ckpt['method_name']} stride {ckpt['update_stride']},"
                                              f" config {self.method_name} stride {self.update_stride}")
                elif _json_norm(ckpt.get("biases")) != self.biases_json:  # e.g. a changed sigma would reinterpret old hills
                    err = ("CONFIG_MISMATCH", "bias definitions differ from those the checkpointed state was built with")
        if err:
            self.log(f"HELLO rejected: {err[0]} {err[1]}")
            self.router.send(ident, self.msg(P.ERROR, ctx, code=err[0], detail=err[1], ref_seq=None))
            return
        self.session, self.session_open = m["session"], True
        self.expected_seq = int(m["resume_seq"]) + 1
        self.segment_steps = int(m["segment_steps"])
        self.log(f"HELLO session {m['session']} mode {m['mode']} resume_step {m['resume_step']} resume_seq {m['resume_seq']}")
        j = Joint("hello", m, ctx, ckpt)
        for q in self.queues.values():
            q.put(("hello", m, ctx, j))

    def on_sequenced(self, ident: bytes, m: dict) -> None:
        t_recv = m.pop("_t_recv", None)  # OM_ES_TIMING only; never left in a message that lanes log
        ctx = {"ident": ident, "session": self.session}
        seq = m["seq"]
        if not self.session_open:
            self.router.send(ident, self.msg(P.ERROR, m["session"], code="NEED_HELLO", detail="no open session",
                                             ref_seq=seq))
            return
        if m["session"] != self.session:  # from an abandoned MD socket / session: not part of this timeline
            self.log(f"drop {m['message']} seq {seq} of stale session {m['session']} (current {self.session})")
            return
        if seq < self.expected_seq:
            self.log(f"duplicate seq {seq} ({m['message']} step {m['step']}), expected {self.expected_seq}: re-ACK")
            self.router.send(ident, self.msg(P.ACK, ctx, step=m["step"], ack_seq=seq))
            return
        if seq > self.expected_seq:
            self.log(f"gap: got seq {seq}, expected {self.expected_seq}; session closed until HELLO")
            self.router.send(ident, self.msg(P.ERROR, ctx, code="OUT_OF_ORDER", detail=f"expected seq {self.expected_seq}",
                                             ref_seq=seq, expected_seq=self.expected_seq))
            self.session_open = False
            return
        self.expected_seq += 1
        self.router.send(ident, self.msg(P.ACK, ctx, step=m["step"], ack_seq=seq))
        kind = m["message"]
        if kind == P.CV_SAMPLE:
            if TIMING and m.get("update"):
                self.timing[seq] = {"step": m["step"], "recv": t_recv,
                                    "dispatched": time.monotonic()}
            for q in self.queues.values():
                q.put(("sample", m, ctx, None))
        elif kind == P.COMMITTED:
            self.queues["method"].put(("commit", m, ctx, None))
        elif kind == P.CHECKPOINT:
            j = Joint("checkpoint", m, ctx)
            for q in self.queues.values():
                q.put(("checkpoint", m, ctx, j))

    # ---- lanes
    def lane_loop(self, lane: str) -> None:
        q = self.queues[lane]
        while True:
            item = q.get()
            if item is None:
                return
            kind, m, ctx, j = item
            self.processing[lane] = m.get("step")
            try:
                getattr(self, f"_{lane}_{kind}")(m, ctx, j)
                # snapshot now: the lane goes on mutating its state (async: samples after a CHECKPOINT are already
                # queued), and the joint completes later in the slower lane (review P0-1, 2026-10-16)
                if j is not None and j.put(lane, _snapshot(getattr(self, f"_{lane}_part")(kind))):
                    getattr(self, f"_complete_{j.kind}")(j)
            except Exception as exc:
                tb = traceback.format_exc()
                self.log(f"FATAL in {lane} lane on {kind} step {m.get('step')}:\n{tb}")
                # a CV outside the MetaD grid is the run's error, not a Sidecar crash: the MD stops instead of
                # relaunching (a replay would fail the same way); docs/protocol.md §3
                code = "CV_OUTSIDE_GRID" if isinstance(exc, CVOutsideGridError) else "INTERNAL"
                try:
                    self._fatal(ctx, str(exc) if code == "CV_OUTSIDE_GRID" else tb, m, code)
                    time.sleep(0.2)  # let the I/O thread send it
                finally:
                    os._exit(2)
            self.processing[lane] = None

    def _fatal(self, ctx, tb: str, m: dict, code: str = "INTERNAL") -> None:
        self.emit(ctx, self.msg(P.ERROR, ctx, code=code, detail=tb[-2000:], ref_seq=m.get("seq")))

    def _inject(self, lane: str, step: int) -> None:
        sec = self.inject_delay.get((lane, step))
        if sec:
            self.log(f"inject: {lane} lane sleeps {sec} s at step {step}")
            time.sleep(sec)
        if (lane, step) in self.inject_crash:
            self.log(f"inject: {lane} lane crashes at step {step}")
            self._logfh.flush()
            os._exit(3)

    # method lane
    def _method_hello(self, m, ctx, j):
        if j.data is None:
            self.method = make_method(self.method_name, self.cfg, self.opts)
            self.update_id, self.last_target, self.target_step = 0, None, None
            for n in self.method_logs:
                self.logs[n].truncate(0)
        else:
            part = j.data["lanes"]["method"]
            self.method.load(part["method"])
            self.update_id, self.last_target = part["update_id"], part["last_target"]
            self.target_step = part["target_step"]
            for n in self.method_logs:
                self.logs[n].truncate(part["logs"][n], part.get("tails", {}).get(n))

    def _method_sample(self, m, ctx, j):
        tm = self.timing.get(m["seq"]) if TIMING else None
        if tm is not None:
            tm["lane_start"] = time.monotonic()
        self._inject("method", m["step"])
        self.method.on_sample(m)
        if tm is not None:
            tm["on_sample_done"] = time.monotonic()
        if m["update"]:  # the MD decides which boundaries are update boundaries (it counts segments)
            self._result(m, ctx)  # send first (D3), log after
        if "hills" in self.logs:
            for rec in self.method.new_hills:
                if not isinstance(rec, dict):  # MetaD: [step, time, centre, height, walker]
                    step, t, center, h, walker = rec
                    rec = {"step": step, "time_ps": t, "center": center, "height": h, "walker": walker}
                self.logs["hills"].append(rec)
            self.method.new_hills = []

    def _result(self, m, ctx):
        target = self.method.prepare(m["step"])
        tm = self.timing.get(m["seq"]) if TIMING else None
        if tm is not None:
            tm["prepare_done"] = time.monotonic()
        if target is not None and target != self.last_target:
            self.update_id += 1
            self.last_target = target
        self.target_step = m["step"]
        rec = {"step": m["step"], "sample_seq": m["seq"], "update_id": self.update_id}
        summary = self.method.summary(target) if hasattr(self.method, "summary") and target is not None else None
        self.emit(ctx, self.msg(P.RESULT, ctx, parameters=target, summary=summary, **rec))  # send first (D3), log after
        if tm is not None:
            tm["emitted"] = time.monotonic()
        self.last_emitted["result"] = (ctx["session"], m["step"])
        self.logs["results"].append(dict(rec, summary=summary) if summary is not None else dict(rec, parameters=target))

    def _method_commit(self, m, ctx, j):
        self.method.on_commit(m)
        self.logs["commits"].append({k: m[k] for k in ("seq", "step", "version", "update_id", "produced_at_step")})

    def _method_checkpoint(self, m, ctx, j):
        pass

    def _method_part(self, kind):
        if kind == "hello":
            summary = self.method.summary(self.last_target) \
                if hasattr(self.method, "summary") and self.last_target is not None else None
            return {"update_id": self.update_id, "target": self.last_target, "target_step": self.target_step,
                    "summary": summary}
        return {"method": self.method.state(), "update_id": self.update_id, "last_target": self.last_target,
                "target_step": self.target_step,
                "logs": {n: self.logs[n].lines for n in self.method_logs},
                "tails": {n: self.logs[n].tail for n in self.method_logs}}

    # analysis lane
    def _analysis_hello(self, m, ctx, j):
        if j.data is None:
            self.stats.reset()
            self.logs["samples"].truncate(0)
        else:
            part = j.data["lanes"]["analysis"]
            self.stats.load(part["stats"])
            self.logs["samples"].truncate(part["logs"]["samples"], part.get("tails", {}).get("samples"))

    def _analysis_sample(self, m, ctx, j):
        self._inject("analysis", m["step"])
        self.stats.add(m["step"], m["cv"])
        self.logs["samples"].append({k: m[k] for k in ("seq", "step", "sim_time_ps", "bias_version_used", "cv")})

    def _analysis_checkpoint(self, m, ctx, j):
        pass

    def _analysis_part(self, kind):
        if kind == "hello":
            return {"summary": self.stats.summary()}
        return {"stats": self.stats.state(), "summary": self.stats.summary(),
                "logs": {"samples": self.logs["samples"].lines}, "tails": {"samples": self.logs["samples"].tail}}

    # joint completions (run in the lane that finished last)
    def _complete_hello(self, j: Joint) -> None:
        m = j.msg
        S.write_json_atomic(self.p_stats,  # rolled back with the state (work directory; mirrored)
                            {"step": m["resume_step"], "seq": m["resume_seq"], **j.parts["analysis"]["summary"]})
        self.log(f"READY session {m['session']} at resume_step {m['resume_step']} (update_id {j.parts['method']['update_id']})")
        self.emit(j.ctx, self.msg(P.READY, j.ctx, step=m["resume_step"], resume_step=m["resume_step"],
                                  last_seq=m["resume_seq"], update_id=j.parts["method"]["update_id"],
                                  target=j.parts["method"]["target"], target_step=j.parts["method"]["target_step"],
                                  summary=j.parts["method"]["summary"]))

    def _complete_checkpoint(self, j: Joint) -> None:
        m = j.msg
        step, seq = m["step"], m["seq"]
        analysis = dict(j.parts["analysis"])
        summary = analysis.pop("summary")
        state = {"schema": S.STATE_SCHEMA, "run_id": self.run_id, "walker_id": self.walker_id, "step": step,
                 "seq": seq, "segment_steps": self.segment_steps, "update_stride": self.update_stride,
                 "method_name": self.method_name, "biases": self.biases_json,
                 "lanes": {"method": j.parts["method"], "analysis": analysis},
                 "incarnation": self.incarnation, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
        S.write_json_atomic(self.p_stats, {"step": step, "seq": seq, **summary})  # work directory (fast)
        self.emit(j.ctx, self.msg(P.CHECKPOINT_DONE, j.ctx, step=step, ckpt_seq=seq, state=state))
        self.last_emitted["done"] = (j.ctx["session"], step)

    # ---- main loop
    def run(self) -> int:
        self.log(f"START pid {os.getpid()} endpoint {self.endpoint} method {self.method_name} "
                 f"update_stride {self.update_stride} cvs {self.cv_names} workdir {self.workdir}")
        self.router = RouterChannel(self.endpoint)
        self.mirror.start()
        wake = self.zctx.socket(zmq.PULL)
        wake.bind(self.wake_addr)
        threads = [threading.Thread(target=self.lane_loop, args=(lane,), name=lane, daemon=True) for lane in LANES]
        for t in threads:
            t.start()
        poller = zmq.Poller()
        poller.register(self.router.sock, zmq.POLLIN)
        poller.register(wake, zmq.POLLIN)
        reason = "?"
        try:
            while True:
                ev = dict(poller.poll(1000))
                if self.router.sock in ev:
                    while True:
                        try:
                            ident, *body = self.router.sock.recv_multipart(zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        self.on_message(ident, body)
                if wake in ev:
                    while True:
                        try:
                            wake.recv(zmq.NOBLOCK)
                        except zmq.Again:
                            break
                while True:
                    try:
                        ident, m = self.outq.get_nowait()
                    except queue.Empty:
                        break
                    self.router.send(ident, m)
                    if TIMING and m["message"] == P.RESULT and m["sample_seq"] in self.timing:
                        self.timing[m["sample_seq"]]["sent"] = time.monotonic()
                if self.stopping and not any(t.is_alive() for t in threads) and self.outq.empty():
                    reason = "BYE"
                    break
                if self.parent_pid is not None and not _alive(self.parent_pid):
                    reason = f"parent {self.parent_pid} gone"
                    break
        finally:
            if TIMING:
                with open(os.path.join(self.outdir, "timing.jsonl"), "a") as fh:
                    for seq, tm in sorted(self.timing.items()):
                        fh.write(json.dumps(dict(tm, seq=seq, incarnation=self.incarnation)) + "\n")
            for lg in self.logs.values():
                lg.fh.flush()
            mirrored = self.mirror.stop()
            for lg in self.logs.values():
                lg.close()
            if reason == "BYE" and mirrored:  # clean end, durable mirror complete: a later resume reseeds from it
                S.remove_workdir(self.workdir)
            elif reason == "BYE":
                self.log(f"final mirror failed: work dir {self.workdir} kept")
            self.log(f"END ({reason}) after {time.time() - self.t0:.1f} s")
            self.router.close()
            wake.close(linger=0)
        return 0


def _json_norm(x):
    return json.loads(json.dumps(x))


def _snapshot(x):
    """Deep, JSON-exact copy of a lane's state part at capture time."""
    return json.loads(json.dumps(x, allow_nan=False))


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--workdir")
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--walker-id", type=int, default=0)
    ap.add_argument("--parent-pid", type=int)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if int((cfg.extra.get("sidecar", {}) or {}).get("walkers", 1)) > 1:
        from .multi import MultiWorker
        w = MultiWorker(a.config, a.outdir, a.endpoint, a.run_id, a.walker_id, a.parent_pid, a.workdir)
    else:
        w = Worker(a.config, a.outdir, a.endpoint, a.run_id, a.walker_id, a.parent_pid, a.workdir)
    rc = w.run()
    if a.parent_pid is not None and not _alive(a.parent_pid):
        os._exit(rc)  # lane threads may be blocked; do not wait for them
    return rc


if __name__ == "__main__":
    sys.exit(main())
