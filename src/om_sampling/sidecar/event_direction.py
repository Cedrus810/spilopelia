"""Streaming form of analysis.events for a Sidecar method (2026-12-22, T150 / T151): the same reference, scores, limit, events and
directions, one update sample at a time, in memory that does not grow with the run. Frames = update samples, counted from 0.

After the calibration end every alarm belongs to an event; best() is the direction of the event with the highest peak so far (the one
still open included), or None. state() / load() resume it exactly.
"""
from __future__ import annotations

import numpy as np

from ..analysis.events import reference

DEFAULTS = {"ridge": 1.0, "width": 20, "factor": 2.0, "gap": 20, "background": 100}   # chosen on ND3 development seeds (T151)
REQUIRED = ("reference", "calibrate")


def check_parameters(p: dict) -> dict:
    p = dict(p)
    unknown, missing = set(p) - {*DEFAULTS, *REQUIRED}, [k for k in REQUIRED if k not in p]
    if unknown or missing:
        raise ValueError(f"subspace_events: unknown {sorted(unknown)}, missing {missing}")
    ref = [int(x) for x in p["reference"]]
    out = {"reference": tuple(ref), "calibrate": int(p["calibrate"])}
    for k, v in DEFAULTS.items():
        out[k] = type(v)(p.get(k, v))
    if len(ref) != 2 or not 0 <= ref[0] < ref[1] or ref[1] + out["width"] > out["calibrate"]:
        raise ValueError(f"subspace_events: need 0 <= a < b (reference), b + width <= calibrate, got {out}")
    if out["ridge"] <= 0 or out["factor"] <= 0 or min(out["width"], out["background"]) < 1 or out["gap"] < 0:
        raise ValueError(f"subspace_events: ridge, factor > 0, width, background >= 1, gap >= 0, got {out}")
    return out


class EventDirection:
    def __init__(self, n: int, p: dict):
        self.n, self.p = int(n), check_parameters(p)
        self.t, self.hist = 0, np.zeros((0, self.n))              # frames seen; the last ones (all of them up to the reference's end)
        self.mean, self.isd, self.H = np.zeros(self.n), np.zeros(self.n), np.zeros((self.n, self.n))
        self.limit, self.events = 0.0, 0
        self.cur, self.top = None, None                           # open event; the closed one with the highest peak

    def add(self, x) -> None:
        p, t = self.p, self.t
        (a, b), w = p["reference"], p["width"]
        self.hist = np.vstack([self.hist, np.asarray(x, dtype=np.float64)[None]])
        self.t += 1
        if self.t < b:
            return
        if self.t == b:
            r = reference(self.hist[a:b], p["ridge"])
            self.mean, self.isd, self.H = r["mean"], 1.0 / r["sd"], r["H"]
        self.hist = self.hist[-(p["background"] + w):]
        if t < b + w - 1:
            return
        y = (self.hist[-w:].mean(0) - self.mean) * self.isd
        q = float(y @ self.H @ y)
        if t < p["calibrate"]:
            self.limit = max(self.limit, p["factor"] * q)
            return
        on, c = q > self.limit, self.cur
        if c is not None and t - c["last"] > p["gap"] + 1:        # more than gap quiet frames: the event is over
            self._close()
            c = None
        if c is None:
            if on:
                self.events += 1
                before = self.hist[:-w]                           # up to `background` frames before the event's first window
                self.cur = {"first": t, "last": t, "peak": q, "sum": self.hist[-1].copy(), "wait": np.zeros(self.n),
                            "before": before.mean(0) if len(before) else np.full(self.n, np.nan)}
            return
        c["wait"] = c["wait"] + self.hist[-1]                     # frames after the last alarm count once the next one comes
        if on:
            c.update(last=t, peak=max(c["peak"], q), sum=c["sum"] + c["wait"], wait=np.zeros(self.n))

    def _close(self) -> None:
        if self.top is None or self.cur["peak"] > self.top["peak"]:
            self.top = self.cur
        self.cur = None

    def best(self):
        """{"first", "last", "peak", "direction", "shift"} or None; direction: coefficients on the samples' readouts, unit sd over the
        reference; shift: how far the event's mean lies from the frames before it along the direction"""
        e = max((q for q in (self.top, self.cur) if q is not None), key=lambda q: q["peak"], default=None)
        if e is None:
            return None
        d = (e["sum"] / (e["last"] - e["first"] + 1) - e["before"]) * self.isd
        w = self.H @ d
        s = float(d @ w)
        if not s > 0:                                             # equal to its background, or nothing before it
            return None
        return {"first": e["first"], "last": e["last"], "peak": e["peak"], "direction": w * self.isd / np.sqrt(s), "shift": float(np.sqrt(s))}

    def state(self) -> dict:
        ev = lambda e: None if e is None else {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in e.items()}   # noqa: E731
        return {"t": self.t, "hist": self.hist.copy(), "mean": self.mean.copy(), "isd": self.isd.copy(), "H": self.H.copy(),
                "limit": self.limit, "events": self.events, "cur": ev(self.cur), "top": ev(self.top)}

    def load(self, st: dict) -> None:
        arr = lambda v: np.array(v, dtype=np.float64)                                                                     # noqa: E731
        ev = lambda e: None if e is None else {k: (int(v) if k in ("first", "last") else float(v) if k == "peak" else arr(v)) for k, v in e.items()}   # noqa: E731
        self.t, self.limit, self.events = int(st["t"]), float(st["limit"]), int(st["events"])
        self.hist, self.H = arr(st["hist"]).reshape(-1, self.n), arr(st["H"]).reshape(self.n, self.n)
        self.mean, self.isd, self.cur, self.top = arr(st["mean"]), arr(st["isd"]), ev(st["cur"]), ev(st["top"])
