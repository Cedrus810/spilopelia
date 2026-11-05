"""Message schema `esc.v2` (docs/protocol.md). JSON, no tensors or pickles (v0.3 §1.3, §6.1), no hashes; large 1-D
float tables of RESULT / READY ride in raw float64 frames after the JSON frame (2026-11-05, see encode()).

v2 (Phase 3, decision D3): the Sidecar keeps no checkpoint files. CHECKPOINT_DONE carries the Sidecar state, the MD
stores it inside its own checkpoint, and HELLO hands it back on resume. READY carries the current target.
"""
from __future__ import annotations

import json
import time

import numpy as np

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


# Table frames (2026-11-05, docs/protocol.md §1 "Framing"): the 1-D float tables in RESULT.parameters and READY.target
# travel as raw little-endian float64 frames after the JSON frame; the JSON keeps {"$frame": k} (k >= 1) in their place.
# decode() turns them back into Python lists of floats, so every consumer sees exactly what plain JSON gave (float64
# round-trips bitwise in both). Messages without tables stay one JSON frame. JSON encode/decode of a 23k-point table
# cost ~25 + 5 ms per update in a strict run (experiments/2026-11-02_perf_sidecar/RESULTS.md).
TABLE_FIELDS = {RESULT: "parameters", READY: "target"}
FRAME_KEY = "$frame"
_F64 = np.dtype("<f8")


def _table_array(v):
    """A 1-D list of numbers that decodes back to the same Python floats -> float64 array; else None (stays JSON)."""
    if not isinstance(v, list) or len(v) < 2 or not isinstance(v[0], float):
        return None
    a = np.asarray(v)
    if a.dtype != np.float64 or a.ndim != 1:
        return None
    if not np.isfinite(a).all():
        raise ValueError("Out of range float values are not JSON compliant")  # = json.dumps(allow_nan=False)
    return a.astype(_F64, copy=False)


def encode(m: dict) -> list[bytes]:
    """Frames of one message: [JSON] or [JSON, table 1, table 2, ...]."""
    field = TABLE_FIELDS.get(m.get("message"))
    tables = m.get(field) if field else None
    frames = []
    if isinstance(tables, dict):
        repl = {}
        for k, v in tables.items():
            a = _table_array(v)
            if a is None:
                repl[k] = v
            else:
                frames.append(a.tobytes())
                repl[k] = {FRAME_KEY: len(frames)}
        if frames:
            m = dict(m, **{field: repl})
    return [json.dumps(m, allow_nan=False).encode()] + frames


def decode(frames) -> dict:
    """Inverse of encode(); also takes a single bytes frame (plain JSON, as before 2026-11-05)."""
    if isinstance(frames, (bytes, bytearray, memoryview)):
        frames = [frames]
    try:
        m = json.loads(bytes(frames[0]).decode())
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ProtocolError(f"not JSON: {e}") from None
    if not isinstance(m, dict):
        raise ProtocolError(f"message is not an object: {type(m).__name__}")
    extra = frames[1:]
    field = TABLE_FIELDS.get(m.get("message"))
    tables = m.get(field) if field else None
    used = 0
    if isinstance(tables, dict):
        for k, v in tables.items():
            if isinstance(v, dict) and set(v) == {FRAME_KEY}:
                i = v[FRAME_KEY]
                if not isinstance(i, int) or not 1 <= i <= len(extra) or len(extra[i - 1]) % 8:
                    raise ProtocolError(f"{m.get('message')}: bad table frame {i!r} for {k!r} ({len(extra)} frames)")
                tables[k] = np.frombuffer(bytes(extra[i - 1]), dtype=_F64).tolist()
                used += 1
    if used != len(extra):
        raise ProtocolError(f"{m.get('message')}: {len(extra)} table frames, {used} referenced")
    return validate(m)
