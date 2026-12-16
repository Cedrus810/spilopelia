"""Build a cvpath (path CV in the space of other CVs) from a reactive stretch of a run (2026-12-16, TODOLIST 1215 H15;
no OpenMM, no torch).

    PYTHONPATH=src python -m om_sampling.analysis.make_path RUN_DIR --args x,y --from "A:x=-2,-0.5" \
        --to "B:x=0.5,2" [--frames 12] [--smooth 5] [--coefficients 1,1] [--name path] [--out path.yaml]

The reactive stretch is the first core-to-core passage A -> B in colvar.dat: from the last frame inside A before the
first frame inside B, to that frame (opes_dg.parse_state boxes). Its points in the --args CVs are optionally smoothed
by a centred moving average of --smooth frames (shorter windows at the ends), unwrapped for periodic CVs (period from the run's
config), and resampled to --frames points equally spaced in arc length (then 20 rounds of re-spacing on the frames' own polyline,
as in the string method, so neighbouring frames are about equally far apart) in the cvpath metric
D(a, b) = sum_j (c_j diff(a_j, b_j))^2 (c_j = --coefficients, default 1 / sd_j over the stretch, so every CV counts in
units of its own spread; spec/cv.py cvpath squares c_j exactly like this). lambda = 2.3 / mean D between neighbouring
frames (the usual PLUMED rule of thumb: neighbouring frames weigh e^-2.3 ~ 0.1). Periodic frame values are wrapped back
into (-pi, pi]. Output YAML: `cvs:` with <name>s (component s) and <name>z (component z), ready to paste next to the
argument CVs; plus the stretch's rows and the spacing statistics. No conclusions are written.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

from .opes_dg import in_state, parse_state, read_colvar


def reactive_stretch(names, data, a_box, b_box):
    """(i0, i1): last frame in A before the first frame in B, and that frame."""
    a, b = in_state(names, data, a_box), in_state(names, data, b_box)
    hits = np.flatnonzero(b)
    for i1 in hits:
        prev = np.flatnonzero(a[:i1])
        if len(prev):
            return int(prev[-1]), int(i1)
    raise ValueError("no A -> B passage in the colvar")


def build(points: np.ndarray, periods, n_frames: int, coef=None, smooth: int = 1):
    """frames (n_frames, m), coefficients (m,), lambda, neighbour-distance stats from stretch points (T, m)."""
    P = np.array(points, dtype=np.float64)
    for j, per in enumerate(periods):                     # unwrap periodic CVs along the stretch
        if per > 0:
            P[:, j] = np.unwrap(P[:, j], period=per)
    if smooth > 1 and len(P) > smooth:                   # centred moving average, shorter windows at the ends
        k = np.ones(smooth)
        cnt = np.convolve(np.ones(len(P)), k, mode="same")
        P = np.column_stack([np.convolve(P[:, j], k, mode="same") / cnt for j in range(P.shape[1])])
    c = (1.0 / np.maximum(P.std(0), 1e-12)) if coef is None else np.asarray(coef, dtype=np.float64)
    seg = np.sqrt((((np.diff(P, axis=0)) * c) ** 2).sum(1))
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    if arc[-1] <= 0:
        raise ValueError("the stretch does not move in the chosen CVs")
    targets = np.linspace(0.0, arc[-1], n_frames)
    F = np.column_stack([np.interp(targets, arc, P[:, j]) for j in range(P.shape[1])])
    for _ in range(20):                                   # reparametrize on the frames' own polyline (string-method
        a2 = np.concatenate([[0.0], np.cumsum(np.sqrt(((np.diff(F, axis=0) * c) ** 2).sum(1)))])   # style): equal
        F = np.column_stack([np.interp(np.linspace(0.0, a2[-1], n_frames), a2, F[:, j])            # chords
                             for j in range(F.shape[1])])
    d2 = ((np.diff(F, axis=0) * c) ** 2).sum(1)
    lam = 2.3 / float(d2.mean())
    for j, per in enumerate(periods):
        if per > 0:
            F[:, j] = (F[:, j] + per / 2) % per - per / 2
    return F, c, lam, d2


def main(argv=None) -> int:
    import yaml
    from ..spec.config import load_config
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--args", required=True)
    ap.add_argument("--from", dest="frm", required=True)
    ap.add_argument("--to", required=True)
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--smooth", type=int, default=1)
    ap.add_argument("--coefficients", default=None)
    ap.add_argument("--name", default="path")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    args = [x.strip() for x in a.args.split(",") if x.strip()]
    names, data = read_colvar(os.path.join(a.run_dir, "colvar.dat"))
    cfg = load_config(os.path.join(a.run_dir, "config.resolved.yaml"))
    period = {c.name: c.period for c in cfg.cvs}
    bad = [x for x in args if x not in names]
    if bad:
        raise SystemExit(f"--args {bad} not in colvar columns {names}")
    i0, i1 = reactive_stretch(names, data, parse_state(a.frm)[1], parse_state(a.to)[1])
    pts = data[i0:i1 + 1][:, [names.index(x) for x in args]]
    coef = None if a.coefficients is None else [float(v) for v in a.coefficients.split(",")]
    F, c, lam, d2 = build(pts, [period.get(x, 0.0) for x in args], a.frames, coef, a.smooth)
    base = {"kind": "cvpath", "args": args, "frames": F.tolist(), "coefficients": [float(v) for v in c],
            "lambda": lam}
    out = {"cvs": [dict(base, name=f"{a.name}s", component="s"), dict(base, name=f"{a.name}z", component="z")],
           "make_path": {"run_dir": a.run_dir, "rows": [int(i0), int(i1)], "steps": [int(data[i0, names.index("step")]),
                                                                                  int(data[i1, names.index("step")])],
                         "neighbour_D_mean": float(d2.mean()), "neighbour_D_cv": float(d2.std() / d2.mean())}}
    txt = yaml.safe_dump(out, sort_keys=False)
    if a.out:
        open(a.out, "w").write(txt)
    else:
        sys.stdout.write(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
