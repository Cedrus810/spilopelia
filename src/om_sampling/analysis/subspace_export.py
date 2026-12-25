"""The frozen subspace of a lowrank_opes run as subspace_W for the next run (2026-12-22; T151: directions found in one run, used from new
starts). No OpenMM, no torch.

    PYTHONPATH=src:/path/to/molink python -m om_sampling.analysis.subspace_export RUN [--out W.yaml]

Prints the two keys for the next config's bias (same cvs in the same order, same scale):
    subspace: dz
    subspace_W: [[...], ...]
RUN's bias needs subspace mode. With subspace_estimator event the W in use is in the run's state (and event_used is printed: the update samples
and score of the event it came from, null = none was seen); otherwise the rows are an orthonormal basis of the frames' common row space, scaled
to unit sd over the reservoir: the same subspace, not the same rows. A run that is not frozen yet is refused: its subspace still changes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


def export(run: str) -> dict:
    from molink.runtime.sidecar_runner import read_checkpoint_state

    from ..spec.config import load_config
    bias = [b for b in load_config(os.path.join(run, "config.resolved.yaml")).biases if b.kind == "lowrank_opes" and b.parameters.get("subspace")]
    if len(bias) != 1:
        raise ValueError(f"{run}: no lowrank_opes bias in subspace mode")
    st = read_checkpoint_state(os.path.join(run, "state.json"))["sidecar"]["state"]["lanes"]["method"]["method"]
    if not st["frozen"]:
        raise ValueError(f"{run}: not frozen yet (freeze_after {bias[0].parameters['freeze_after']})")
    dz = int(bias[0].parameters["subspace"])
    if st.get("W_used") is not None:
        W = np.asarray(st["W_used"], dtype=np.float64).reshape(dz, -1)
    else:
        Q = np.asarray(st["Q"], dtype=np.float64)                              # Q_k = W^T R_k: every frame spans the row space of W
        W = np.linalg.svd(Q[0], full_matrices=False)[0].T
        U = np.asarray(st["res_u"], dtype=np.float64).reshape(-1, W.shape[1])
        W = W / (U @ W.T).std(0)[:, None]
    return {"cvs": list(bias[0].cvs), "scale": list(bias[0].parameters["scale"]), "subspace": dz, "subspace_W": W.tolist(), "event_used": st.get("event_used")}


def main(argv=None) -> int:
    import yaml
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    r = export(a.run)
    print(json.dumps({"cvs": len(r["cvs"]), "event_used": r["event_used"]}), file=sys.stderr)
    txt = yaml.safe_dump({k: r[k] for k in ("subspace", "subspace_W")}, default_flow_style=None, sort_keys=False)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt)
    else:
        sys.stdout.write(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
