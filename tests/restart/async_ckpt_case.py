"""Shared setup of tests/restart/test_async_checkpoint.py (also imported by its kill -9 child process).

Strict WT-MetaD with a Sidecar on the analytic double well (as tests/metad/test_metad_nonperiodic.py: one particle,
two fixed anchors, CV x written as a COMBINE of two distances), Reference platform, TorchForce on CPU: no GPU, no
PLUMED. Segments of 25 steps, MetaD every 2 segments (PACE 50), checkpoints every 3 segments (75 steps).
"""
import json
import os
import shutil

import numpy as np
import openmm as mm
import openmm.unit as u

L = 2.0
N, STRIDE, TOTAL, CK = 25, 2, 600, 3


def cfg():
    from om_sampling.spec import config_from_dict
    c = 1.0 / (4 * L)
    cvs = [{"name": "dA", "kind": "distance", "atoms": [1, 0]}, {"name": "dB", "kind": "distance", "atoms": [2, 0]},
           {"name": "x", "kind": "combine", "args": ["dA", "dB"], "coefficients": [c, -c], "powers": [2, 2]}]
    b = {"name": "mtd", "kind": "metad", "cvs": ["x"], "sigma": [0.05], "height": 1.0, "pace": N * STRIDE,
         "biasfactor": 8.0, "temperature": 300.0, "grid_min": [-1.0], "grid_max": [1.0], "grid_bin": [80]}
    return config_from_dict({"cvs": cvs, "biases": [b], "sidecar": {"method": "metad", "update_stride": STRIDE}})


def setup(config, positions=True):
    from om_sampling.models import DoubleWell2D
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD
    system = DoubleWell2D().create_system()
    for _ in range(2):
        system.addParticle(0.0)
    pa = PathABias.from_config(config, system, None, readout_device="cpu", cuda_graphs=False)
    mt = PathBMetaD(pa, config.biases[0], system, cuda_graphs=False, force_group=1)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(20261106)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    if positions:
        ctx.setPositions([mm.Vec3(-0.5, 0.0, 0.0), mm.Vec3(-L, 0, 0), mm.Vec3(L, 0, 0)])
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)
    return pa, mt, ctx


def outdir(base, name):
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    d = os.path.join(base, name)
    shutil.rmtree(d, ignore_errors=True)
    remove_workdir(default_workdir(os.path.join(d, "sidecar")))
    return d


def runner(cls, ctx, pa, mt, d, config, **kw):
    return cls(ctx, pa, N, d, run_id="A", checkpoint_every=CK, config=config, metad=mt, **kw)


def final(ctx):
    st = ctx.getState(getPositions=True, getVelocities=True)
    return st.getPositions(asNumpy=True)._value, st.getVelocities(asNumpy=True)._value


def read(path):
    return open(path).read()


def state(d):
    st = json.load(open(os.path.join(d, "state.json")))
    st.pop("written")                      # wall clock of the MD checkpoint
    st["sidecar"]["state"].pop("written")  # wall clock of the Sidecar state
    return st


def same_run(ref_dir, ref_pv, d, pv) -> dict:
    files = {f: read(os.path.join(ref_dir, f)) == read(os.path.join(d, f)) for f in ("colvar.dat", "bias_versions.jsonl")}
    files["hills.jsonl"] = read(os.path.join(ref_dir, "sidecar", "hills.jsonl")) == read(os.path.join(d, "sidecar", "hills.jsonl"))
    return {"dpos": float(np.abs(ref_pv[0] - pv[0]).max()), "dvel": float(np.abs(ref_pv[1] - pv[1]).max()), **files}
