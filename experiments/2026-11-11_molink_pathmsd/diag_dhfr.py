"""Diagnose the DHFR parity failure of test_molink_pathmsd (v1): each CV of that test alone (harmonic kappa 2, at -10,
so s = sqrt(E) - 10), MOLINK double vs TorchForce double on the same frames. Also qs with uniform weights."""
import sys
sys.path[:0] = ["tests/molink", "tests"]
import numpy as np, openmm.app as app, openmm.unit as u
from test_molink_pathmsd import _frames_along, _lam
from test_molink_rmsd import _dhfr, _context, _eval
from om_sampling.cv.path import path_cv
from om_sampling.spec import BiasSpec, CVSpec
from om_sampling.runtime.molink_force import PathAMolink
from om_sampling.runtime.openmm_torchforce import PathABias

prm, pos0, box = _dhfr()
atoms = list(prm.topology.atoms())
ca = [a.index for a in atoms if a.residue.index < 120 and a.name == "CA"]
heavy = [a.index for a in atoms if a.residue.index < 45 and a.element.symbol != "H"]
rng = np.random.default_rng(11)
delta = rng.normal(0, 0.04, pos0.shape)
f1 = _frames_along(pos0[ca], delta[ca], 5, rng, 0.005)
f2 = _frames_along(pos0[heavy], delta[heavy], 4, rng, 0.005)
lam1, lam2 = _lam(f1), _lam(f2)
align2 = [1.0 if atoms[i].name == "CA" else 0.1 for i in heavy]
allcv = (list(path_cv("p", ca, lam=lam1, frames=[f.tolist() for f in f1]))
         + list(path_cv("q", heavy, lam=lam2, frames=[f.tolist() for f in f2], align=align2))
         + list(path_cv("u", heavy, lam=lam2, frames=[f.tolist() for f in f2]))
         + [CVSpec("r", "rmsd", tuple(ca), True, {"type": "optimal", "reference": f1[2].tolist()})])
frames = [pos0 + t * delta + rng.normal(0, 0.01, pos0.shape) for t in np.linspace(-0.5, 4.5, 6)]
make = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
for name in ["ps", "pz", "qs", "qz", "us", "uz", "r"]:
    b = [BiasSpec("h", "harmonic", (name,), {"kappa": [2.0], "at": [-10.0]})]
    vals = {}
    for leg, cls in (("torch", PathABias), ("molink", PathAMolink)):
        s = make()
        kw = {"cuda_graphs": False} if leg == "torch" else {}
        pa = cls(allcv, b, s, prm.topology, force_group=1, readout_device="cpu", **kw)
        ctx = _context(s, "double", True, box=box)
        ctx.setPositions(pos0 * u.nanometer)
        vals[leg] = [np.sqrt(_eval(ctx, x, forces=False)) - 10.0 for x in frames]
        del ctx
    print(name, "torch", np.round(vals["torch"], 6), "molink", np.round(vals["molink"], 6), flush=True)
