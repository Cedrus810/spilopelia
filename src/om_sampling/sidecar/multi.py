"""One Sidecar shared by N walkers (decision D2: ZeroMQ instead of PLUMED's WALKERS_MPI; docs/protocol.md §7,
docs/physics_contract.md §6). Used by sidecar.worker when the config has `sidecar: {walkers: N}` with N > 1.

Differences from the single-walker Worker (whose code paths are untouched):
  * per-walker connection state: session, expected seq, outbox (RESULT / DONE since the last DONE, re-sent when that
    walker re-attaches);
  * start and resume are a barrier: the Sidecar waits for a HELLO from every walker, takes the newest Sidecar state
    any of them brings (the state is shared, so a walker that missed the last DONE gets it in READY), and refuses if a
    walker's MD is behind that state (an MD restarted from an older checkpoint: all walkers must resume from a common
    one; the launcher, runtime.multiwalker, does that);
  * after that, a HELLO from one walker re-attaches it (lost messages): no rollback of the shared state; its expected
    seq continues, its outbox is re-sent;
  * checkpoint barrier: after a walker's CHECKPOINT(c) its further messages are held until every walker has sent
    CHECKPOINT(c); then both lanes get one joint checkpoint. So every Sidecar state is a consistent cut: each walker's
    messages up to its CHECKPOINT(c), nothing after (async walkers that run ahead are held, not lost);
  * deposition (method lane): strict = rounds: the update samples of step b of all walkers, then one round (PLUMED
    WALKERS_MPI: heights on the grid before the round, hills added in walker order), then the same table to every
    walker. async = each walker's hill as its sample arrives;
  * statistics per walker (analysis lane); logs carry the walker id.
Only methods with on_round (metad, string) support several walkers. Optional method hooks: on_walker_sample (every
sample of every walker, before rounds; string) and per_walker_targets (prepare returns {"<walker>": parameters}).
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import deque

from ..transport import protocol as P
from . import state_store as S
from .methods import SampleStatistics, make_method
from .worker import LANES, Joint, Worker, _json_norm

OUTBOX_KINDS = (P.RESULT, P.CHECKPOINT_DONE)


class MultiWorker(Worker):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.nw = int(self.opts["walkers"])
        if not hasattr(self.method, "on_round"):
            raise ValueError(f"method {self.method_name!r} does not support several walkers (no on_round)")
        self.walker_id = -1  # the shared Sidecar; messages carry the walker they are for
        self.W = {w: {"ident": None, "session": None, "open": False, "expected": None} for w in range(self.nw)}
        self.mode = None
        self.loaded = False            # this incarnation has established the shared timeline
        self.hellos = {}               # gather: walker -> (ident, HELLO)
        self.early = {w: [] for w in range(self.nw)}  # gather: messages after a walker's HELLO, before READY
        self.inbox = {w: deque() for w in range(self.nw)}
        self.blocked = {}              # walker -> CHECKPOINT message it is held behind
        self.outbox = {w: [] for w in range(self.nw)}
        self.byes = set()
        self.last_state = None         # newest Sidecar state (for READY on re-attach)
        self.last_emitted = {w: {"result": None, "done": None} for w in range(self.nw)}
        self.rounds = {}               # method lane: step -> {walker: sample}
        self.stats = {w: SampleStatistics(self.cv_names, self.periods) for w in range(self.nw)}
        self.shape = None              # run layout every walker must share (checkpoint_every, start, total)
        self.wlock = threading.Lock()  # send_to (lanes) vs _reattach (I/O): a RESULT is never lost in between

    # ---- output
    def msg(self, kind: str, session, step=None, walker=None, **fields) -> dict:
        if isinstance(session, dict):
            walker = session.get("walker", walker)
            session = session["session"]
        return P.make(kind, self.run_id, -1 if walker is None else walker, session, None, step,
                      incarnation=self.incarnation, **fields)

    def send_to(self, w: int, kind: str, step=None, **fields) -> None:
        """From a lane: to walker w's current session (a re-attached walker gets it on its new session)."""
        with self.wlock:  # either before a re-attach (then in the outbox it re-sends) or after it (new session)
            s = self.W[w]
            m = self.msg(kind, s["session"], step, walker=w, **fields)
            self.emit({"ident": s["ident"]}, m)
            if kind in OUTBOX_KINDS:
                if kind == P.CHECKPOINT_DONE:
                    self.outbox[w] = []
                self.outbox[w].append(m)
                self.last_emitted[w]["result" if kind == P.RESULT else "done"] = (s["session"], step)

    def _fatal(self, ctx, tb: str, m: dict, code: str = "INTERNAL") -> None:
        for w in range(self.nw):
            s = self.W[w]
            if s["ident"] is not None:
                self.emit({"ident": s["ident"]}, self.msg(P.ERROR, s["session"], walker=w, code=code,
                                                          detail=tb[-2000:], ref_seq=None))

    # ---- I/O thread
    def on_message(self, ident: bytes, body: list[bytes]) -> None:
        try:
            m = P.decode(body)
        except P.ProtocolError as e:
            self.router.send(ident, self.msg(P.ERROR, None, code="BAD_MESSAGE", detail=str(e), ref_seq=None))
            return
        w = m["walker_id"]
        if m["run_id"] != self.run_id or not (isinstance(w, int) and 0 <= w < self.nw):
            self.router.send(ident, self.msg(P.ERROR, m["session"], walker=w, code="BAD_MESSAGE", ref_seq=m["seq"],
                                             detail=f"run {m['run_id']}/{w} is not {self.run_id}/0..{self.nw - 1}"))
            return
        kind, s = m["message"], self.W[w]
        if kind == P.PING:
            ours = s["open"] and m["session"] == s["session"]
            # while gathering HELLOs, a walker whose HELLO has arrived must not read the PONG as "HELLO lost"
            active = s["session"] if self.loaded or w not in self.hellos else self.hellos[w][1]["session"]
            last = {k: (v[1] if v is not None and v[0] == m["session"] else None)
                    for k, v in self.last_emitted[w].items()}
            self.router.send(ident, self.msg(P.PONG, m["session"], walker=w,
                                             queue={k: q.qsize() for k, q in self.queues.items()},
                                             processing=dict(self.processing), active_session=active,
                                             ping_sent_seq=m["sent_seq"],
                                             received_seq=s["expected"] - 1 if ours else None,
                                             last_result_step=last["result"], last_done_step=last["done"]))
        elif kind == P.BYE:
            if m["session"] != s["session"]:
                return
            self.byes.add(w)
            self.log(f"BYE from walker {w} ({len(self.byes)}/{self.nw})")
            if len(self.byes) == self.nw:
                self.stopping = True
                for q in self.queues.values():
                    q.put(None)
        elif kind == P.HELLO:
            self.on_hello(ident, m)
        else:
            self.on_sequenced(ident, m)

    def _check_hello(self, m: dict):
        if m["cv_names"] != self.cv_names:
            return "CONFIG_MISMATCH", f"cv_names {m['cv_names']} != sidecar config {self.cv_names}"
        if int(m["update_stride"]) != self.update_stride:
            return "CONFIG_MISMATCH", f"update_stride {m['update_stride']} != sidecar config {self.update_stride}"
        if m["method"] != self.method_name:
            return "CONFIG_MISMATCH", f"method {m['method']!r} != sidecar config {self.method_name!r}"
        if _json_norm(m["biases"]) != self.biases_json:
            return "CONFIG_MISMATCH", "bias definitions of the MD and the sidecar config differ"
        if self.mode is not None and m["mode"] != self.mode:
            return "CONFIG_MISMATCH", f"mode {m['mode']} != the other walkers' {self.mode}"
        if self.loaded and m.get("shape") != self.shape:  # re-attach; at the start the gather compares all of them
            return "CONFIG_MISMATCH", f"run layout {m.get('shape')} != the other walkers' {self.shape}"
        st = m["resume_state"]
        if m["resume_step"] is not None:
            if not isinstance(st, dict) or st.get("schema") != S.STATE_SCHEMA or st.get("walkers") != self.nw:
                return "STATE_CONFLICT", f"resume from step {m['resume_step']} without a {self.nw}-walker state"
            if (st["run_id"], st["step"]) != (self.run_id, m["resume_step"]):
                return "STATE_CONFLICT", f"state is run {st['run_id']} step {st['step']}, HELLO {self.run_id} {m['resume_step']}"
            if (st["method_name"], st["update_stride"], st["segment_steps"]) != \
                    (self.method_name, self.update_stride, m["segment_steps"]) or _json_norm(st.get("biases")) != self.biases_json:
                return "CONFIG_MISMATCH", "method / stride / segment length / bias definitions differ from the state's"
        return None

    def _reject(self, ident, m, err) -> None:
        self.log(f"HELLO of walker {m['walker_id']} rejected: {err[0]} {err[1]}")
        self.router.send(ident, self.msg(P.ERROR, m["session"], walker=m["walker_id"], code=err[0], detail=err[1],
                                         ref_seq=None))

    def on_hello(self, ident: bytes, m: dict) -> None:
        w = m["walker_id"]
        err = self._check_hello(m)
        if err:
            self._reject(ident, m, err)
            return
        if self.loaded:
            with self.wlock:
                self._reattach(ident, m)
            return
        self.hellos[w] = (ident, m)
        self.mode = self.mode or m["mode"]
        self.log(f"HELLO walker {w} session {m['session']} resume_step {m['resume_step']} "
                 f"({len(self.hellos)}/{self.nw} walkers)")
        if len(self.hellos) < self.nw:
            return
        states = [hm["resume_state"] for _, hm in self.hellos.values() if hm["resume_step"] is not None]
        base = max(states, key=lambda st: st["step"]) if states else None
        seqs = {w2: (base["seq"][str(w2)] if base else 0) for w2 in range(self.nw)}
        behind = [w2 for w2, (_, hm) in self.hellos.items() if hm["sent_seq"] < seqs[w2]]
        if behind:
            err = ("STATE_CONFLICT", f"walker(s) {behind} restart behind the newest shared state (step {base['step']}):"
                                     " resume all walkers from a common checkpoint")
            for _, hm in self.hellos.values():
                self._reject(self.hellos[hm["walker_id"]][0], hm, err)
            self.hellos, self.mode, self.shape = {}, None, None  # rejected: the next gather starts over
            return
        segs = {hm["segment_steps"] for _, hm in self.hellos.values()}
        shapes = {json.dumps(hm.get("shape"), sort_keys=True) for _, hm in self.hellos.values()}
        if len(segs) != 1 or len(shapes) != 1:  # else rounds / checkpoint barriers never meet (review P2-1)
            err = ("CONFIG_MISMATCH", f"walkers differ in segment_steps {sorted(segs)} or run layout "
                                      f"(checkpoint_every, start, total) {sorted(shapes)}")
            for ident2, hm in self.hellos.values():
                self._reject(ident2, hm, err)
            self.hellos, self.mode, self.shape = {}, None, None  # rejected: the next gather starts over
            return
        self.segment_steps = segs.pop()
        self.shape = json.loads(shapes.pop())
        for w2, (ident2, hm) in self.hellos.items():
            self.W[w2] = {"ident": ident2, "session": hm["session"], "open": True, "expected": seqs[w2] + 1}
        own = {w2: hm["resume_step"] for w2, (_, hm) in self.hellos.items()}
        self.hellos = {}
        self.loaded = True
        self.last_state = base
        j = Joint("hello", {"base": base, "own": own, "seqs": seqs}, {}, base)
        for q in self.queues.values():
            q.put(("hello", j.msg, {}, j))
        early, self.early = self.early, {w2: [] for w2 in range(self.nw)}
        for w2 in range(self.nw):
            for ident2, em in early[w2]:
                if em["session"] == self.W[w2]["session"]:
                    self.on_sequenced(ident2, em)

    def _reattach(self, ident: bytes, m: dict) -> None:
        w, s = m["walker_id"], self.W[m["walker_id"]]
        processed = (s["expected"] - 1) if s["expected"] is not None else 0
        if m["sent_seq"] < processed:
            self._reject(ident, m, ("STATE_CONFLICT", f"walker {w} restarted behind the shared state (its seq "
                                                      f"{m['sent_seq']} < {processed} already processed): resume all "
                                                      "walkers from a common checkpoint"))
            return
        self.W[w] = {"ident": ident, "session": m["session"], "open": True, "expected": processed + 1}
        st = self.last_state
        newer = st is not None and (m["resume_step"] is None or st["step"] > m["resume_step"])
        self.log(f"walker {w} re-attached (session {m['session']}), expects seq {processed + 1}; "
                 f"re-sending {len(self.outbox[w])} messages")
        self.router.send(ident, self.msg(P.READY, m["session"], walker=w, step=st["step"] if newer else m["resume_step"],
                                         resume_step=st["step"] if newer else m["resume_step"],
                                         last_seq=st["seq"][str(w)] if newer else m["resume_seq"], update_id=None,
                                         target=None, target_step=None, summary=None, state=st if newer else None))
        for old in self.outbox[w]:
            self.router.send(ident, dict(old, session=m["session"]))

    def on_sequenced(self, ident: bytes, m: dict) -> None:
        w, seq = m["walker_id"], m["seq"]
        s = self.W[w]
        if not s["open"] and not self.loaded and w in self.hellos and m["session"] == self.hellos[w][1]["session"]:
            self.early[w].append((ident, m))  # its HELLO is waiting for the other walkers: keep, do not NEED_HELLO
            return
        if not s["open"]:
            self.router.send(ident, self.msg(P.ERROR, m["session"], walker=w, code="NEED_HELLO",
                                             detail="no open session", ref_seq=seq))
            return
        if m["session"] != s["session"]:
            return
        if seq < s["expected"]:
            self.router.send(ident, self.msg(P.ACK, s["session"], walker=w, step=m["step"], ack_seq=seq))
            return
        if seq > s["expected"]:
            self.log(f"walker {w} gap: got seq {seq}, expected {s['expected']}; session closed until HELLO")
            self.router.send(ident, self.msg(P.ERROR, s["session"], walker=w, code="OUT_OF_ORDER",
                                             detail=f"expected seq {s['expected']}", ref_seq=seq,
                                             expected_seq=s["expected"]))
            s["open"] = False
            return
        s["expected"] += 1
        self.router.send(ident, self.msg(P.ACK, s["session"], walker=w, step=m["step"], ack_seq=seq))
        self.inbox[w].append(m)
        self._pump()

    def _pump(self) -> None:
        """Dispatch accepted messages to the lanes in per-walker order, holding a walker after its CHECKPOINT(c) until
        every walker has sent CHECKPOINT(c)."""
        progress = True
        while progress:
            progress = False
            for w in range(self.nw):
                while self.inbox[w] and w not in self.blocked:
                    m = self.inbox[w].popleft()
                    progress = True
                    if m["message"] == P.CHECKPOINT:
                        self.blocked[w] = m
                    elif m["message"] == P.CV_SAMPLE:
                        for q in self.queues.values():
                            q.put(("sample", m, {"walker": w}, None))
                    elif m["message"] == P.COMMITTED:
                        self.queues["method"].put(("commit", m, {"walker": w}, None))
            if len(self.blocked) == self.nw:
                steps = {cm["step"] for cm in self.blocked.values()}
                if len(steps) != 1:
                    raise RuntimeError(f"walkers checkpoint at different steps {sorted(steps)} (same checkpoint_every "
                                       "and segment_steps are required)")
                c = steps.pop()
                cm = {"step": c, "seqs": {w: self.blocked[w]["seq"] for w in range(self.nw)}}
                self.blocked = {}
                j = Joint("checkpoint", cm, {})
                for q in self.queues.values():
                    q.put(("checkpoint", cm, {}, j))
                progress = True

    # ---- lanes: method
    def _method_hello(self, m, ctx, j):
        self.rounds = {}
        if j.data is None:
            self.method = make_method(self.method_name, self.cfg, self.opts)
            self.update_id, self.last_target, self.target_step = 0, None, None
            for n in self.method_logs:
                self.logs[n].truncate(0)
        else:
            part = j.data["lanes"]["method"]
            self.method.load(part["method"])
            self.update_id, self.last_target, self.target_step = part["update_id"], part["last_target"], part["target_step"]
            for n in self.method_logs:
                self.logs[n].truncate(part["logs"][n], part.get("tails", {}).get(n))

    def _method_sample(self, m, ctx, j):
        self._inject("method", m["step"])
        w = ctx["walker"]
        if hasattr(self.method, "on_walker_sample"):  # methods that use every sample, not only rounds (string)
            self.method.on_walker_sample(m)
        if not m["update"]:
            return
        if self.mode == "strict":
            r = self.rounds.setdefault(m["step"], {})
            r[w] = m
            if len(r) < self.nw:
                return
            del self.rounds[m["step"]]
            members = [r[k] for k in range(self.nw)]
            self.method.on_round(members, rescale=True)
        else:
            members = [m]
            self.method.on_round(members, rescale=False)
        target = self.method.prepare(m["step"])
        if target is not None and target != self.last_target:
            self.update_id += 1
            self.last_target = target
        self.target_step = m["step"]
        summary = self.method.summary(target) if target is not None else None
        per_walker = getattr(self.method, "per_walker_targets", False)  # string: {"<walker>": its own parameters}
        for s in members:
            params = target[str(s["walker_id"])] if per_walker and target is not None else target
            self.send_to(s["walker_id"], P.RESULT, step=s["step"], sample_seq=s["seq"], update_id=self.update_id,
                         parameters=params, summary=summary)
        self.logs["results"].append({"step": m["step"], "walkers": [s["walker_id"] for s in members],
                                     "update_id": self.update_id, "summary": summary})
        if "hills" in self.logs:
            for step, t, center, h, walker in self.method.new_hills:
                self.logs["hills"].append({"step": step, "time_ps": t, "center": center, "height": h, "walker": walker})
            self.method.new_hills = []
        log_name = getattr(self.method, "log_name", None)
        if log_name is not None:  # string: one record per completed iteration
            for rec in self.method.new_records:
                self.logs[log_name].append(rec)
            self.method.new_records = []

    def _method_commit(self, m, ctx, j):
        self.method.on_commit(m)
        self.logs["commits"].append({"walker": ctx["walker"], **{k: m[k] for k in
                                                                  ("seq", "step", "version", "update_id", "produced_at_step")}})

    def _method_part(self, kind):
        if kind == "hello":
            return {"update_id": self.update_id, "target": self.last_target, "target_step": self.target_step,
                    "summary": self.method.summary(self.last_target) if self.last_target is not None else None}
        if self.rounds:
            raise RuntimeError(f"incomplete deposition rounds {sorted(self.rounds)} at a checkpoint cut")
        return super()._method_part(kind)

    # ---- lanes: analysis
    def _analysis_hello(self, m, ctx, j):
        if j.data is None:
            for st in self.stats.values():
                st.reset()
            self.logs["samples"].truncate(0)
        else:
            part = j.data["lanes"]["analysis"]
            for w, st in self.stats.items():
                st.load(part["stats"][str(w)])
            self.logs["samples"].truncate(part["logs"]["samples"], part.get("tails", {}).get("samples"))

    def _analysis_sample(self, m, ctx, j):
        self._inject("analysis", m["step"])
        w = ctx["walker"]
        self.stats[w].add(m["step"], m["cv"])
        self.logs["samples"].append({"walker": w, **{k: m[k] for k in
                                                     ("seq", "step", "sim_time_ps", "bias_version_used", "cv")}})

    def _analysis_part(self, kind):
        if kind == "hello":
            return {"summary": {str(w): st.summary() for w, st in self.stats.items()}}
        return {"stats": {str(w): st.state() for w, st in self.stats.items()},
                "summary": {str(w): st.summary() for w, st in self.stats.items()},
                "logs": {"samples": self.logs["samples"].lines}, "tails": {"samples": self.logs["samples"].tail}}

    # ---- joint completions
    def _complete_hello(self, j: Joint) -> None:
        base, own, seqs = j.msg["base"], j.msg["own"], j.msg["seqs"]
        step = base["step"] if base else None
        S.write_json_atomic(self.p_stats, {"step": step, "summary": j.parts["analysis"]["summary"]})
        mp = j.parts["method"]
        self.log(f"READY {self.nw} walkers at step {step} (update_id {mp['update_id']})")
        for w in range(self.nw):
            newer = base is not None and own[w] != step
            target = mp["target"]
            if target is not None and getattr(self.method, "per_walker_targets", False):
                target = target[str(w)]  # string: each walker gets its own centres
            self.send_to(w, P.READY, step=step, resume_step=step, last_seq=seqs[w], update_id=mp["update_id"],
                         target=target, target_step=mp["target_step"], summary=mp["summary"],
                         state=base if newer else None)

    def _complete_checkpoint(self, j: Joint) -> None:
        cm = j.msg
        analysis = dict(j.parts["analysis"])
        summary = analysis.pop("summary")
        state = {"schema": S.STATE_SCHEMA, "run_id": self.run_id, "walkers": self.nw, "walker_id": None,
                 "step": cm["step"], "seq": {str(w): s for w, s in cm["seqs"].items()},
                 "segment_steps": self.segment_steps, "update_stride": self.update_stride, "mode": self.mode,
                 "method_name": self.method_name, "biases": self.biases_json,
                 "lanes": {"method": j.parts["method"], "analysis": analysis},
                 "incarnation": self.incarnation, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
        S.write_json_atomic(self.p_stats, {"step": cm["step"], "summary": summary})
        self.last_state = state
        for w in range(self.nw):
            self.send_to(w, P.CHECKPOINT_DONE, step=cm["step"], ckpt_seq=cm["seqs"][w], state=state)
