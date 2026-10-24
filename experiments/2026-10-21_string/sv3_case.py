"""S-V3 setup (docs/design_string.md §3, metric check): the Mueller-Brown particle with polar CVs about the in-plane
point P: r = distance(P0, particle), phi = torsion(Aref, P0, P1, particle) with anchors (mass 0) P0 = (P, 0),
P1 = (P, 1) (the axis along z) and Aref = P0 + (cos alpha0, sin alpha0, 0) (phi = 0 direction). phi is the azimuth
about the axis, independent of z; r is the 3D distance, so z is confined stiffly (KZ; the library has no
cylindrical-radius CV): <r - rho> ~ kT / (2 KZ rho). M = diag(1/m, 1/(m rho^2)) from the readout Jacobian.
Reference platform. Parameters come from sv3_reference.json (the run reads the same P, alpha0, kappa, scales, h)."""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

N_SEG = 25
MASS = 12.0
KZ = 60000.0          # kJ/mol/nm^2: sigma_z 0.0064 nm


def config_dict(ref: dict, n_images: int, discard: int, stride: int, fixed_metric=None):
    """fixed_metric: d x d matrix for the wrong-metric negative control (StringMethod option), else the readout M."""
    P, a0 = ref["P"], ref["alpha0"]
    so_extra = {} if fixed_metric is None else {"fixed_metric": [list(map(float, row)) for row in fixed_metric]}
    return {"cvs": [{"name": "r", "kind": "distance", "atoms": [1, 0]},
                    {"name": "phi", "kind": "torsion", "atoms": [3, 1, 2, 0]}],
            "biases": [{"name": "st", "kind": "harmonic", "cvs": ["r", "phi"], "kappa": list(ref["kappa"]),
                        "at": list(ref["ends_polar"][0])}],
            "sidecar": {"method": "string", "walkers": n_images, "update_stride": stride,
                        "string": {"bias": "st", "points": ref["ends_polar"], "h": ref["h"], "discard_steps": discard,
                                   "scales": list(ref["scales"]), **so_extra}},
            "_sv3": {"P": P, "alpha0": a0, "kz": KZ, "mass": MASS}}


def system():
    from om_sampling.models import MullerBrown2D
    s = MullerBrown2D(kz=KZ).create_system(mass=MASS)
    for _ in range(3):
        s.addParticle(0.0)
    return s


def anchors(cd):
    import openmm as mm
    (px, py), a0 = cd["_sv3"]["P"], cd["_sv3"]["alpha0"]
    return [mm.Vec3(px, py, 0.0), mm.Vec3(px, py, 1.0), mm.Vec3(px + math.cos(a0), py + math.sin(a0), 0.0)]


def polar_to_xy(cd, rp):
    (px, py), a0 = cd["_sv3"]["P"], cd["_sv3"]["alpha0"]
    return np.array([px + rp[0] * math.cos(rp[1] + a0), py + rp[0] * math.sin(rp[1] + a0)])


def image_start(cd, k):
    from om_sampling.sidecar.methods.string_method import linear_string
    so = cd["sidecar"]["string"]
    return linear_string(np.array(so["points"]), cd["sidecar"]["walkers"], so["scales"], [0.0, 2 * math.pi])[k]


def setup(cfg, cd, k, positions=True, z0=None, integrator="langevin"):
    import openmm as mm
    import openmm.unit as u
    from om_sampling.runtime.openmm_torchforce import PathABias
    s = system()
    pa = PathABias.from_config(cfg, s, None, readout_device="cpu", cuda_graphs=False)
    if integrator == "verlet":
        integ = mm.VerletIntegrator(0.002 * u.picoseconds)
    else:
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261022 + k)
    ctx = mm.Context(s, integ, mm.Platform.getPlatformByName("Reference"))
    if positions:
        xy = polar_to_xy(cd, z0)
        ctx.setPositions([mm.Vec3(float(xy[0]), float(xy[1]), 0.0)] + anchors(cd))
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 11 + k)
    return pa, ctx


def load_reference(path=None):
    return json.load(open(path or os.path.join(HERE, "sv3_reference.json")))
