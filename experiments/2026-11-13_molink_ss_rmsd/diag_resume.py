"""Is the non-bitwise DHFR resume of test_molink_secondary::test_runner_resume_bitwise specific to A4? Same runner flow
(200 steps once vs 100 + resume to 200, DeterministicForces, mixed) with different biases; prints the first differing
colvar row and max |dpos| for each."""
import os, shutil, sys
sys.path[:0] = ["tests/molink", "tests"]
import numpy as np, openmm as mm, openmm.app as app, openmm.unit as u
from test_molink_secondary import _dhfr
from om_sampling.runtime.molink_force import PathAMolink
from om_sampling.runtime.openmm_torchforce import PathABias, SegmentRunner
from om_sampling.spec import config_from_dict

prm, pos, box = _dhfr()
OUT = "experiments/2026-11-13_molink_ss_rmsd/diag_resume"
variants = {
    "molink_distance": (PathAMolink, {"name": "a", "kind": "distance", "atoms": [4, 400]}, 1.5),
    "torch_distance": (PathABias, {"name": "a", "kind": "distance", "atoms": [4, 400]}, 1.5),
    "molink_alpha_drmsd": (PathAMolink, {"name": "a", "kind": "alpharmsd", "residues": list(range(60)), "type": "drmsd"}, 14.0),
    "molink_alpha_optimal": (PathAMolink, {"name": "a", "kind": "alpharmsd", "residues": list(range(60)), "type": "optimal"}, 12.0),
}
for name, (cls, cv, at) in variants.items():
    cfg = config_from_dict({"cvs": [cv], "biases": [{"name": "us", "kind": "harmonic", "cvs": ["a"], "kappa": [5.0], "at": [at]}]})

    def run(d, steps, fresh):
        system = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
        kw = {"cuda_graphs": False} if cls is PathABias else {}
        pa = cls(cfg.cvs, cfg.biases, system, prm.topology, force_group=1, readout_device="cpu", **kw)
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261113)
        ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed", "DeterministicForces": "true"})
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        if fresh:
            ctx.setPositions(pos * u.nanometer)
            ctx.setVelocitiesToTemperature(300 * u.kelvin, 7)
        SegmentRunner(ctx, pa, 25, d, run_id="d1", checkpoint_every=2, config=cfg).run(steps)
        return ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)

    base = os.path.join(OUT, name)
    shutil.rmtree(base, ignore_errors=True)
    a, b = os.path.join(base, "once"), os.path.join(base, "resumed")
    pa_ = run(a, 200, True); run(b, 100, True); pb = run(b, 200, False)
    ra = [l for l in open(os.path.join(a, "colvar.dat")) if not l.startswith("#")]
    rb = [l for l in open(os.path.join(b, "colvar.dat")) if not l.startswith("#")]
    first = next((i for i, (x, y) in enumerate(zip(ra, rb)) if x != y), None)
    print(f"RESULT {name}: max |dpos| {np.abs(pa_ - pb).max():.1e}; first differing colvar row "
          f"{first if first is None else ra[first].split()[0]}", flush=True)
