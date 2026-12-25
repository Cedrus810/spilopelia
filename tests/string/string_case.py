"""Shared setup of the string MD tests: one particle on the Mueller-Brown surface (models.MullerBrown2D) with four
fixed anchors (mass 0) at (+-L, 0, 0) and (0, +-L, 0); the CVs x = (dA^2 - dB^2) / (4L), y = (dC^2 - dD^2) / (4L) are the
particle's exact x and y (COMBINE of anchor distances), so dtheta/dr = unit vectors and M = I / m. Reference platform."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

L = 2.0
N_SEG = 25            # segment steps
MASS = 12.0           # particle mass (Da)


def config_dict(n_images, kappa=2000.0, h=None, discard=50, stride=8, points=None):
    c = 1.0 / (4 * L)
    cvs = [{"name": "dA", "kind": "distance", "atoms": [1, 0]}, {"name": "dB", "kind": "distance", "atoms": [2, 0]},
           {"name": "dC", "kind": "distance", "atoms": [3, 0]}, {"name": "dD", "kind": "distance", "atoms": [4, 0]},
           {"name": "x", "kind": "combine", "args": ["dA", "dB"], "coefficients": [c, -c], "powers": [2, 2]},
           {"name": "y", "kind": "combine", "args": ["dC", "dD"], "coefficients": [c, -c], "powers": [2, 2]}]
    pts = points or [[-0.279, 0.721], [0.3115, 0.014]]          # near the two deep minima (nm)
    h = h if h is not None else 0.3 / (kappa / MASS)            # step fraction 0.3 for M = I / m
    return {"cvs": cvs,
            "biases": [{"name": "st", "kind": "harmonic", "cvs": ["x", "y"], "kappa": [kappa, kappa], "at": list(pts[0])}],
            "sidecar": {"method": "string", "walkers": n_images, "update_stride": stride,
                        "string": {"bias": "st", "points": pts, "h": h, "discard_steps": discard}}}


def system():
    from om_sampling.models import MullerBrown2D
    s = MullerBrown2D().create_system(mass=MASS)
    for _ in range(4):
        s.addParticle(0.0)
    return s


def anchors():
    import openmm as mm
    return [mm.Vec3(-L, 0, 0), mm.Vec3(L, 0, 0), mm.Vec3(0, -L, 0), mm.Vec3(0, L, 0)]


def image_start(cfg_dict, k):
    from om_sampling.sidecar.methods.string_method import linear_string
    so = cfg_dict["sidecar"]["string"]
    return linear_string(np.array(so["points"]), cfg_dict["sidecar"]["walkers"], [1.0, 1.0], [0.0, 0.0])[k]


def setup(cfg, k, positions=True, z0=None, integrator="langevin", seed=0):
    """seed (2026-12-24): independent replicas of the same images, 0 = the streams of the 2026-10-21 runs (Langevin 20261021 + k, velocities 11 + k).
    integrator "verlet" (no random numbers) for the bitwise protocol tests: on the Reference platform all Contexts of
    one process draw from one random-number stream (2026-10-21: a Langevin Context's trajectory changes when another
    Context of the same process steps in between), so an in-process multi-image reference cannot reproduce walkers
    that run in separate processes unless the integrator is deterministic."""
    import openmm as mm
    import openmm.unit as u
    from om_sampling.runtime.openmm_torchforce import PathABias
    s = system()
    pa = PathABias.from_config(cfg, s, None, readout_device="cpu", cuda_graphs=False)
    if integrator == "verlet":
        integ = mm.VerletIntegrator(0.002 * u.picoseconds)
    else:
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261021 + 1000 * seed + k)
    ctx = mm.Context(s, integ, mm.Platform.getPlatformByName("Reference"))
    if positions:
        ctx.setPositions([mm.Vec3(float(z0[0]), float(z0[1]), 0.0)] + anchors())
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 11 + 1000 * seed + k)
    return pa, ctx
