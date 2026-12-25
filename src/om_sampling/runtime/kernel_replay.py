"""Replay frames through a fixed kernel table: native module against an independent CPU reference (2026-12-22, plan 12-16
ticket T131).

    PYTHONPATH=src:/path/to/molink python -m om_sampling.runtime.kernel_replay CONFIG [--frames frames.npz] [--out r.json]

CONFIG: an api.Job config with one bias of kind kernel_table (its other biases are ignored). frames.npz: positions
(m, N, 3) in nm; default the loader's positions, one frame. Per frame:
  * energy: the module on CUDA (double Context) vs bias/kernel_table.py at the CV values of the TorchForce CV graph
    (float64, CPU);
  * forces on the atoms: the module vs sum_i -dB/dr_i dr_i/dx with dB/dr_i from numpy and dr_i/dx from the TorchForce CV
    graph (a `linear` bias on every feature, Reference platform).
The module reads float32 positions, so the frames are rounded to float32 first and both sides see the same numbers; the
module returns forces in float32. Reported: values and differences, per frame and the largest. No pass / fail.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def _context(system, platform, box, props):
    import openmm as mm
    import openmm.unit as u
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(platform), props)
    if box is not None:
        ctx.setPeriodicBoxVectors(*(box * u.nanometer))
    return ctx


def _nm(x):
    import openmm.unit as u
    if x is None:
        return None
    if isinstance(x, u.Quantity):
        x = x.value_in_unit(u.nanometer)
    return np.array([[float(v.value_in_unit(u.nanometer)) if u.is_quantity(v) else float(v) for v in row] for row in x])


def replay(system, topology, cvs, spec, table, frames, box) -> list:
    """one dict per frame; frames (m, N, 3) nm, box (3, 3) nm or None. `system` supplies particles and periodicity."""
    import openmm as mm
    import openmm.unit as u
    from ..spec.bias import BiasSpec
    from .molink_force import KernelTableBias, PathAMolink
    from .openmm_torchforce import PathABias
    n_in = len(table.cvs)
    xml = mm.XmlSerializer.serialize(system)
    s_nat, s_ref = mm.XmlSerializer.deserialize(xml), mm.XmlSerializer.deserialize(xml)
    pa = PathAMolink(cvs, [], s_nat, topology)
    KernelTableBias(pa, spec, table, s_nat).force.setForceGroup(31)
    lin = BiasSpec("lin", "linear", table.cvs, {"kappa": [0.0] * n_in, "at": [0.0] * n_in})
    pr = PathABias(cvs, [lin], s_ref, topology, cuda_graphs=False, readout_device="cpu")
    s_ref.getForce(pr.force_index).setForceGroup(31)
    c_nat, c_ref = _context(s_nat, "CUDA", box, {"Precision": "double"}), _context(s_ref, "Reference", box, {})
    col = [pr.cv_names.index(cv) for cv in table.cvs]
    unit = u.kilojoule_per_mole / u.nanometer
    out = []
    for k, x in enumerate(np.asarray(frames, dtype=np.float32).astype(np.float64)):
        r = pr.evaluate_cvs(x, box if pr.use_pbc else None)[col]
        e_ref, g = table.energy(r)
        for cv, v in zip(table.cvs, g[0]):
            c_ref.setParameter(lin.global_name("kappa", cv), float(v))
        res = []
        for c in (c_nat, c_ref):
            c.setPositions(x * u.nanometer)
            st = c.getState(getEnergy=True, getForces=True, groups={31})
            res.append((st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
                        st.getForces(asNumpy=True).value_in_unit(unit)))
        fmax = float(np.abs(res[1][1]).max())
        out.append({"frame": k, "cv": [float(v) for v in r], "energy_native": res[0][0], "energy_reference": float(e_ref[0]),
                    "above_floor_kJmol": float(e_ref[0] - table.pref * table.log_eps),
                    "energy_diff": abs(res[0][0] - float(e_ref[0])), "force_max": fmax,
                    "force_diff_max": float(np.abs(res[0][1] - res[1][1]).max())})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("--frames", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    from ..bias.kernel_table import KernelTable
    from ..spec.config import load_config
    from .api import _load_system
    cfg = load_config(a.config)
    specs = [b for b in cfg.biases if b.kind == "kernel_table"]
    if len(specs) != 1:
        ap.error(f"{a.config}: exactly one kernel_table bias needed, got {[b.name for b in specs]}")
    table = KernelTable.load(specs[0].parameters["file"])
    b = _load_system(cfg, None, None, 1)
    frames = _nm(b["positions"])[None] if a.frames is None else np.load(a.frames)["positions"]
    rows = replay(b["system"], b.get("topology"), cfg.cvs, specs[0], table, frames, _nm(b.get("box")))
    r = {"config": a.config, "kernels": table.n, "kernel_dimensions": table.d, "features": list(table.cvs),
         "energy_diff_max": max(x["energy_diff"] for x in rows), "force_diff_max": max(x["force_diff_max"] for x in rows),
         "force_max": max(x["force_max"] for x in rows), "frames": rows}
    txt = json.dumps(r, indent=1)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    print(txt if not a.out else json.dumps({k: v for k, v in r.items() if k != "frames"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
