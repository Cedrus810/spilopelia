"""Message schema `esc.v2` (docs/protocol.md). Plain JSON, no tensors or pickles (v0.3 §1.3, §6.1), no hashes.

v2 (Phase 3, decision D3): the Sidecar keeps no checkpoint files. CHECKPOINT_DONE carries the Sidecar state, the MD
stores it inside its own checkpoint, and HELLO hands it back on resume. READY carries the current target.
"""
from __future__ import annotations

import json
import time

PROTOCOL = "esc.v2"

# MD -> Sidecar
HELLO, CV_SAMPLE, COMMITTED, CHECKPOINT, PING, BYE = "HELLO", "CV_SAMPLE", "COMMITTED", "CHECKPOINT", "PING", "BYE"
SEQUENCED = (CV_SAMPLE, COMMITTED, CHECKPOINT)
CONTROL = (HELLO, PING, BYE)
# Sidecar -> MD
READY, ACK, RESULT, CHECKPOINT_DONE, PONG, ERROR = "READY", "ACK", "RESULT", "CHECKPOINT_DONE", "PONG", "ERROR"
TO_MD = (READY, ACK, RESULT, CHECKPOINT_DONE, PONG, ERROR)

ERROR_CODES = ("NEED_HELLO", "OUT_OF_ORDER", "BAD_MESSAGE", "CONFIG_MISMATCH", "STATE_CONFLICT", "INTERNAL",
               "CV_OUTSIDE_GRID")

REQUIRED = {
    HELLO: ("resume_step", "resume_seq", "resume_state", "sent_seq", "cv_names", "segment_steps", "update_stride", "mode",
            "method", "biases"),
    CV_SAMPLE: ("sim_time_ps", "bias_version_used", "cv", "cv_units", "initial", "update"),
    COMMITTED: ("version", "update_id", "produced_at_step"),
    CHECKPOINT: (),
    PING: ("sent_seq",), BYE: (),
    READY: ("resume_step", "last_seq", "update_id", "target", "target_step"),
    ACK: ("ack_seq",),
    RESULT: ("sample_seq", "update_id", "parameters"),
    CHECKPOINT_DONE: ("ckpt_seq", "state"),
    PONG: ("queue", "processing", "active_session", "ping_sent_seq", "received_seq", "last_result_step",
           "last_done_step"),
    ERROR: ("code", "detail", "ref_seq"),
}
ENVELOPE = ("protocol", "message", "run_id", "walker_id", "session", "seq", "step", "sent_at")


# optional fields: HELLO "shape" (several walkers); READY "state" (several walkers); RESULT / READY "summary"


class ProtocolError(ValueError):
    pass


def make(message: str, run_id: str, walker_id: int, session: int | None, seq: int | None = None,
         step: int | None = None, **fields) -> dict:
    m = {"protocol": PROTOCOL, "message": message, "run_id": run_id, "walker_id": int(walker_id), "session": session,
         "seq": seq, "step": step, "sent_at": time.time()}
    m.update(fields)
    validate(m)
    return m


def validate(m: dict) -> dict:
    if not isinstance(m, dict):
        raise ProtocolError(f"message is not an object: {type(m).__name__}")
    missing = [k for k in ENVELOPE if k not in m]
    if missing:
        raise ProtocolError(f"missing envelope fields {missing}")
    if m["protocol"] != PROTOCOL:
        raise ProtocolError(f"protocol {m['protocol']!r} != {PROTOCOL!r}")
    kind = m["message"]
    if kind not in REQUIRED:
        raise ProtocolError(f"unknown message {kind!r}")
    missing = [k for k in REQUIRED[kind] if k not in m]
    if missing:
        raise ProtocolError(f"{kind}: missing fields {missing}")
    if kind in SEQUENCED:
        if not isinstance(m["seq"], int) or m["seq"] < 1:
            raise ProtocolError(f"{kind}: seq must be an int >= 1, got {m['seq']!r}")
        if not isinstance(m["step"], int):
            raise ProtocolError(f"{kind}: step must be an int, got {m['step']!r}")
    elif kind in CONTROL and m["seq"] is not None:
        raise ProtocolError(f"{kind}: control messages carry seq = null")
    if kind in TO_MD and "incarnation" not in m:
        raise ProtocolError(f"{kind}: Sidecar messages carry incarnation")
    if kind == ERROR and m["code"] not in ERROR_CODES:
        raise ProtocolError(f"unknown error code {m['code']!r}")
    return m


def encode(m: dict) -> bytes:
    return json.dumps(m, allow_nan=False).encode()


def decode(b: bytes) -> dict:
    try:
        m = json.loads(b.decode())
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ProtocolError(f"not JSON: {e}") from None
    return validate(m)
