"""Offline breakdown of one OPES Sidecar update (CPU, no MD): what the strict RESULT wait is made of.

Input: the 2D OPES smoke (experiments/2026-11-02_hydration_chi1_opes/run_smoke), its final Sidecar state (11 kernels,
211 x 111 grid) and its last update sample. Each stage is timed separately, repeated, median reported.
Usage: PYTHONPATH=src python experiments/2026-11-02_perf_sidecar/offline_update_cost.py
"""
import copy
import json
import os
import socket
import statistics
import sys
import time

import numpy as np

from om_sampling.sidecar.methods import make_method
from om_sampling.spec.config import load_config
from om_sampling.transport import protocol as P

RUN = os.path.join(os.path.dirname(__file__), "..", "2026-11-02_hydration_chi1_opes", "run_smoke")
REPS = 7


def timed(fn, reps=REPS):
    ts, out = [], None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), min(ts), max(ts), out


def main():
    cfg = load_config(os.path.join(RUN, "sidecar", "config.yaml"))
    st = json.load(open(os.path.join(RUN, "state.json")))
    mstate = st["sidecar"]["state"]["lanes"]["method"]["method"]
    samples = [json.loads(l) for l in open(os.path.join(RUN, "sidecar", "samples.jsonl"))]
    sample = dict(samples[-1], update=True, initial=False)  # samples.jsonl does not log the flags; the last one is an update
    print(f"host {socket.gethostname()}  numpy {np.__version__}  kernels in state {len(mstate['kernels'])}  "
          f"sample step {sample['step']}")

    def fresh():
        m = make_method("opes", cfg, {})
        m.load(copy.deepcopy(mstate))
        return m

    m = fresh()
    print(f"grid nodes {int(np.prod(m.grid.nbin))}  d {m.d}")
    rows = []

    def deposit():
        mm_ = fresh()
        t0 = time.perf_counter()
        mm_.on_sample(sample)
        return time.perf_counter() - t0
    ts = [deposit() for _ in range(REPS)]
    rows.append(("on_sample (deposit, kernel sums, Zed)", statistics.median(ts), min(ts), max(ts)))

    m = fresh(); m.on_sample(sample)
    r = timed(m.grid_values); rows.append(("grid_values (full grid x all kernels)", *r[:3]))
    m.grid.value = r[3]
    r = timed(m.grid.table_values); rows.append(("table_values (numpy -> list of float)", *r[:3]))
    target = {m.bias.name: r[3]}
    last = {m.bias.name: list(r[3])}
    r = timed(lambda: target != last); rows.append(("target != last_target (list compare)", *r[:3]))
    msg = P.make(P.RESULT, "run", 0, "s", None, sample["step"], incarnation=1, parameters=target,
                 summary=m.summary(target), sample_seq=1, update_id=1)
    r = timed(lambda: P.encode(msg)); rows.append(("P.encode (json.dumps)", *r[:3]))
    b = r[3]
    r = timed(lambda: P.decode(b)); rows.append(("P.decode (json.loads + validate)", *r[:3]))
    print(f"RESULT message {len(b)/1e3:.0f} kB")

    # lower bound of an incremental update: only the kernels that changed (here: one new kernel) on the full grid
    g = m.grid
    mesh = np.meshgrid(*g.axes, indexing="ij")
    pts = np.stack([mm.transpose(*range(g.d)[::-1]).ravel() for mm in mesh], axis=1)
    H, C, S = np.array([m.kernels[-1][0]]), np.array([m.kernels[-1][1]]), np.array([m.kernels[-1][2]])

    def one_kernel():
        norm2 = np.zeros((len(pts), 1))
        for i in range(m.d):
            di = g.difference(i, C[None, :, i], pts[:, None, i]) / S[None, :, i]
            norm2 += di * di
        val = H[None, :] * (np.exp(-0.5 * norm2) - m.val_at_cutoff)
        return np.where(norm2 < m.cutoff2, val, 0.0).sum(axis=1)
    r = timed(one_kernel); rows.append(("[reference] one kernel on the full grid", *r[:3]))

    try:
        import openmm as mm_
        sh = m.grid.table_shape()
        fn = mm_.Continuous2DFunction(sh[0], sh[1], list(target[m.bias.name]), 0, 1, 0, 1, False)
        vals = target[m.bias.name]

        def md_set():
            v = [float(x) for x in vals]
            fn.setFunctionParameters(sh[0], sh[1], v, 0, 1, 0, 1)
        r = timed(md_set); rows.append(("MD: float list + setFunctionParameters (no Context)", *r[:3]))
    except ImportError as e:
        print("openmm not importable:", e)

    print(f"{'stage':55s} {'median ms':>10s} {'min':>8s} {'max':>8s}")
    for name, med, lo, hi in rows:
        print(f"{name:55s} {med*1e3:10.2f} {lo*1e3:8.2f} {hi*1e3:8.2f}")


if __name__ == "__main__":
    sys.exit(main())
