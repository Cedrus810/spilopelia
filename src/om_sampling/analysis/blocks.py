"""Block averaging of colvar columns (2026-12-16, TODOLIST 1215 H13; Flyvbjerg & Petersen, J. Chem. Phys. 91, 461
(1989)); no OpenMM, no torch.

    PYTHONPATH=src python -m om_sampling.analysis.blocks RUN_DIR --cv x [--cv y ...] [--discard 0.1]
        [--weights none|opes|static] [--out blocks.json]

For each column: the (weighted) mean of the kept frames and its standard error from contiguous blocks, for block
counts n = 2, 4, 8, ... (blocks of equal length, the remainder dropped): se(n) = sd of the n block means (weighted
block means with --weights) / sqrt(n). The plateau of se as blocks get longer (n smaller) is the error estimate; the
tool reports the whole curve and, as a summary, the largest se over n >= 16 (a conservative plateau read: with n
blocks the se itself scatters by ~1/sqrt(2(n-1)), 18 % at n = 16; with fewer than 16 blocks there is no summary). Weights: none; static = exp(U_static/kT) of the run's static biases
(opes_dg.static_energy, e.g. an umbrella window to unbias); opes = the OPES final-bias weights of opes_dg (final
bias + static, the run's own Sidecar state). The integrated autocorrelation time of the unweighted series, from the
plateau, is tau ~ (se_plateau^2 n_frames / var) / 2 rows. No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

from .opes_dg import read_colvar, static_energy


def block_curve(x: np.ndarray, w: np.ndarray | None = None):
    """[(n_blocks, block_len, mean, se)] for n = 2, 4, 8, ... while each block has >= 1 frame."""
    out = []
    n = 2
    while len(x) // n >= 1:
        L = len(x) // n
        xs = x[: n * L].reshape(n, L)
        if w is None:
            bm = xs.mean(1)
            mean = float(x[: n * L].mean())
        else:
            ws = w[: n * L].reshape(n, L)
            bm = (xs * ws).sum(1) / ws.sum(1)
            mean = float((xs * ws).sum() / ws.sum())
        out.append((n, L, mean, float(bm.std(ddof=1) / math.sqrt(n))))
        n *= 2
    return out


def run(run_dir, cvs, discard=0.1, weights="none") -> dict:
    from ..spec.config import load_config
    names, data = read_colvar(os.path.join(run_dir, "colvar.dat"))
    k0 = int(math.floor(discard * len(data)))
    w = None
    if weights != "none":
        cfg = load_config(os.path.join(run_dir, "config.resolved.yaml"))
        t = (cfg.extra.get("run") or {}).get("temperature_K")
        kt = 0.0083144626 * float(t)
        if weights == "static":
            lw = static_energy(cfg, names, data)[0] / kt
        else:
            from .opes_dg import final_bias, load_method
            comps, _, _ = load_method(run_dir)
            lw = sum(final_bias(m, data[:, [names.index(c) for c in m.bias.cvs]]) for m in comps)
            lw = (lw + static_energy(cfg, names, data)[0]) / comps[0].kbt
        lw = lw[k0:]
        w = np.exp(lw - lw.max())
    res = {}
    for cv in cvs:
        if cv not in names:
            raise ValueError(f"{cv!r} not in colvar columns {names}")
        x = data[k0:, names.index(cv)]
        curve = block_curve(x, w)
        plateau = [c[3] for c in curve if c[0] >= 16]
        se = max(plateau) if plateau else None
        var = float(x.var())
        res[cv] = {"mean": curve[0][2] if curve else None, "se": se, "frames": int(len(x)),
                   "tau_rows": None if (se is None or var == 0 or w is not None) else float(se * se * len(x) / var / 2),
                   "curve": [{"blocks": c[0], "block_len": c[1], "se": c[3]} for c in curve]}
    return {"run_dir": run_dir, "weights": weights, "discard": discard, "cvs": res}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--cv", action="append", required=True)
    ap.add_argument("--discard", type=float, default=0.1)
    ap.add_argument("--weights", choices=("none", "static", "opes"), default="none")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = run(a.run_dir, a.cv, a.discard, a.weights)
    txt = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
