"""Passages of ions or water through a channel, returns and incomplete events (2026-12-23, TODOLIST 15). MDTraj.

    PYTHONPATH=src python -m om_sampling.analysis.permeation TRAJ --top PDB --lower "sel:..." --upper "sel:..." --radius R
        [--half-length H] [--particles "sel:water element=O"] [--dt-ps X] [--stride 1] [--out permeation.json]

The axis runs from the geometric centre of --lower to that of --upper (atom groups of the protein at the two mouths) and is
rebuilt in every frame, so drift and rotation of the protein do not count as motion. z = position along the axis from the middle
between the two centres, r = distance from the axis; the channel is |z| <= H (default: half the distance of the two centres,
frame by frame) and r <= R. One particle per molecule (water oxygens, ions).

An event begins when a particle enters the channel and ends when it leaves the slab |z| <= H. Leaving sideways (r > R inside the
slab) does not end it; "lateral" marks events that entered or left that way.
  up / down        entered from below and left above / the reverse: a complete passage
  return_lower / return_upper   left on the side it came from; z_min, z_max say how far it got
  cut_start / cut_end           already in the channel at the first frame / still in it at the last one: not counted as anything else
Sides are followed with the image a particle jumps to (nearest to its last position), so going around through the periodic
boundary is no passage. jumps_up / jumps_down: from one side to the other within one frame, through the channel's cross section:
the frames are too far apart to see the passage; they are reported apart and are not in the events.

Rates: count / time, standard error sqrt(count) / time (independent passages). Times in ps with --dt-ps (spacing of the frames in the file),
else in frames of the file. No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np

from ._traj import centre, frames, mic, select, topology


def channel(x, lower, upper, box):
    """(middle, unit axis, half the distance) from the coordinates of the two mouth groups"""
    a = centre(x[lower], box)
    d = mic(centre(x[upper], box) - a, box)
    n = float(np.linalg.norm(d))
    return a + 0.5 * d, d / n, 0.5 * n


class Tracker:
    """events of n particles, fed frame by frame"""

    def __init__(self, n, radius, half=None):
        self.R, self.half, self.n = float(radius), half, n
        self.prev = None
        self.on = np.zeros(n, dtype=bool)
        self.side = np.zeros(n, dtype=int)                    # last side seen outside the slab (0 = none yet)
        self.ev = {}
        self.events, self.jumps = [], []
        self.k = None

    def _close(self, p, k, exit_side, cut_end=False):
        e = self.ev.pop(p)
        if cut_end:
            kind = "cut_end"
        elif e["entry"] == 0:
            kind = "cut_start"
        elif e["entry"] == exit_side:
            kind = "return_lower" if exit_side < 0 else "return_upper"
        else:
            kind = "up" if exit_side > 0 else "down"
        e.update(kind=kind, exit=int(exit_side), end=k)
        self.events.append(e)

    def add(self, k, mid, u, h, x, box):
        h = h if self.half is None else float(self.half)
        rel = mic(x - mid, box)
        z = rel @ u
        r = np.linalg.norm(rel - z[:, None] * u, axis=1)
        out = np.where(z < -h, -1, np.where(z > h, 1, 0))
        core = (out == 0) & (r <= self.R)
        first = self.prev is None
        if not first:
            p_rel, p_u, p_h, p_out, p_r = self.prev
            step = rel - p_rel
            shift = mic(step, box) - step                     # nonzero: the particle went through the periodic boundary
            wrapped = np.abs(shift).max(1) > 1e-9
            pz = (p_rel - shift) @ p_u                        # where it was, in the image it is in now
            pside = np.where(pz < -p_h, -1, np.where(pz > p_h, 1, 0))
            pperp = np.linalg.norm((p_rel - shift) - pz[:, None] * p_u, axis=1)
            j = (pside * out == -1) & (pperp <= self.R) & (r <= self.R)
            for p in np.flatnonzero(j & ~self.on):
                self.jumps.append({"particle": int(p), "frame": k, "direction": "up" if out[p] > 0 else "down"})
            self.side = np.where(wrapped & (pside != 0), pside, self.side)
            left = self.on & (out != 0)
            for p in np.flatnonzero(left):
                e = self.ev[p]
                e["lateral"] |= bool(p_r[p] > self.R)
                # leaving through the boundary of the box: the side in the image it was in
                zz = float((p_rel[p] + mic(step, box)[p]) @ u)
                self._close(p, k, -1 if zz < 0 else 1)
            self.on &= ~left
        for p in np.flatnonzero(core & ~self.on):
            e = {"particle": int(p), "start": k, "entry": 0 if first else int(self.side[p]), "z_min": math.inf, "z_max": -math.inf,
                 "lateral": bool(not first and pside[p] == 0)}
            self.ev[int(p)] = e
            self.on[p] = True
        for p in np.flatnonzero(core & self.on):
            e = self.ev[int(p)]
            e["z_min"], e["z_max"] = min(e["z_min"], float(z[p])), max(e["z_max"], float(z[p]))
        self.side = np.where(out != 0, out, self.side)
        self.prev, self.k = (rel, u, h, out, r), k
        return int(core.sum())

    def finish(self):
        for p in list(self.ev):
            self._close(p, self.k, 0, cut_end=True)
        self.events.sort(key=lambda e: (e["start"], e["particle"]))
        return self.events


def summary(events, jumps, n_frames, time) -> dict:
    kinds = ("up", "down", "return_lower", "return_upper", "cut_start", "cut_end")
    c = {k: sum(e["kind"] == k for e in events) for k in kinds}
    n = c["up"] + c["down"]
    return {"frames": n_frames, "time": time, "counts": c, "lateral_passages": sum(e["lateral"] for e in events if e["kind"] in ("up", "down")),
            "jumps_up": sum(j["direction"] == "up" for j in jumps), "jumps_down": sum(j["direction"] == "down" for j in jumps),
            "rate": {k: {"value": m / time, "se": math.sqrt(m) / time} for k, m in (("up", c["up"]), ("down", c["down"]), ("both", n))}
            if time > 0 else None}


def run(traj, top, lower, upper, radius, half_length=None, particles="sel:water element=O", dt_ps=None, stride=1) -> dict:
    t = topology(top)
    omm = t.to_openmm()
    lo, up, pt = select(lower, omm), select(upper, omm), select(particles, omm)
    tr = Tracker(len(pt), radius, half_length)
    il, iu = np.arange(len(lo)), len(lo) + np.arange(len(up))
    occ, ks = [], []
    for k, x, box in frames(traj, top, np.concatenate([lo, up, pt]), stride):
        mid, u, h = channel(x, il, iu, box)
        occ.append(tr.add(k, mid, u, h, x[len(lo) + len(up):], box))
        ks.append(k)
    dt = dt_ps or 1.0
    ev = tr.finish()
    for e in ev + tr.jumps:
        a = t.atom(int(pt[e["particle"]]))
        e.update(atom=int(a.index), residue=int(a.residue.index), resname=a.residue.name)
        del e["particle"]
    for e in ev:
        e["duration"] = (e["end"] - e["start"]) * dt
    return {"traj": str(traj), "radius": float(radius), "half_length": half_length, "stride": stride, "time_unit": "ps" if dt_ps else "frames",
            **summary(ev, tr.jumps, len(ks), (ks[-1] - ks[0]) * dt if ks else 0.0),
            "mean_in_channel": float(np.mean(occ)) if occ else None, "events": ev, "jumps": tr.jumps}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("traj")
    ap.add_argument("--top", required=True)
    ap.add_argument("--lower", required=True)
    ap.add_argument("--upper", required=True)
    ap.add_argument("--radius", type=float, required=True)
    ap.add_argument("--half-length", type=float, default=None)
    ap.add_argument("--particles", default="sel:water element=O")
    ap.add_argument("--dt-ps", type=float, default=None)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    r = run(a.traj, a.top, a.lower, a.upper, a.radius, a.half_length, a.particles, a.dt_ps, a.stride)
    txt = json.dumps(r, indent=1)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt + "\n")
        print(json.dumps({k: v for k, v in r.items() if k not in ("events", "jumps")}))
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
