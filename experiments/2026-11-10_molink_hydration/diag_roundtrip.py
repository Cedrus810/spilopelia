"""Diagnosis of the readout-vs-numpy failure in test_parity_and_determinism (frame 0 only, 7e-6): do positions read
back from a fresh mixed CUDA Context differ from the ones set, for the first setPositions only? Plain DHFR System (no
bias), same frames as the test (default_rng(11)); max |x_state - x_set| after removing whole box vectors (wrapping)."""
import os
import sys

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tests"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tests", "molink"))
from test_molink_rmsd import _dhfr  # noqa: E402

prm, pos0, box = _dhfr()
rng = np.random.default_rng(11)
frames = [pos0 + rng.normal(0, 0.02, pos0.shape) for _ in range(4)]
inv = np.linalg.inv(box)
for prec in ("mixed", "double"):
    system = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": prec})
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    for k, x in enumerate(frames + [frames[0]]):
        ctx.setPositions(x * u.nanometer)
        y = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
        d = y - x
        d -= np.round(d @ inv) @ box
        print(f"{prec:6s} set #{k} (frame {k % 4}): max |x_state - x_set| = {np.abs(d).max():.2e} nm")
    del ctx
