"""Parity of the PLUMED hydration input (hyd_plumed.py) before any timing (user 2026-11-10 "对拍 然后对比").
Quantity: the hydration CV N (contract §1.4), its harmonic bias energy and the bias forces, on DHFR frames (W = 7023
water oxygens; L = 25 / 64 / 256, the cases of compare_hyd.py; r_on 0.325, r_off 0.375).
References: CV values -> numpy (cv/reference.py, np.prod, double); energy / forces -> TorchForce path A on CUDA double
(exp(sum log max(q, 1e-30)), the same floor as the PLUMED input). Also listed: MOLINK 0.5.0 mixed (float32 input).
Frames: crd + N(0, 0.02 nm), written to xyz and read back (12 decimals), so every program sees the same coordinates.
Run on 181 (plumed4dev).
"""
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "src"), os.path.join(ROOT, "tests"), os.path.join(ROOT, "tests", "molink")]

import openmm as mm  # noqa: E402
import openmm.app as app  # noqa: E402
import openmm.unit as u  # noqa: E402

from hyd_plumed import hydration_restraint_input  # noqa: E402
from om_sampling.cv import reference as cref  # noqa: E402
from om_sampling.diagnostics.plumed_driver import PLUMED_ROOT, read_xyz, write_xyz  # noqa: E402
from om_sampling.runtime.molink_force import PathAMolink  # noqa: E402
from om_sampling.runtime.openmm_torchforce import PathABias  # noqa: E402
from om_sampling.spec import BiasSpec, CVSpec  # noqa: E402
from test_molink_rmsd import _dhfr  # noqa: E402

LS, AT, KAPPA = (25, 64, 256), 10.0, 1.0
wd = os.path.join(HERE, "parity_plumed")
os.makedirs(wd, exist_ok=True)
prm, pos0, box = _dhfr()
atoms = list(prm.topology.atoms())
water_o = [x.index for x in atoms if x.residue.name in ("WAT", "HOH") and x.element.symbol == "O"]
heavy = [x.index for x in atoms if x.residue.index >= 20 and x.residue.name not in ("WAT", "HOH", "Na+", "Cl-")
         and x.element is not None and x.element.symbol != "H"]
rng = np.random.default_rng(20261110)
frames = write_xyz(os.path.join(wd, "frames.xyz"), [pos0 + rng.normal(0, 0.02, pos0.shape) for _ in range(4)], box)
cases = [(f"h{L}", water_o, heavy[:L], 0.325, 0.375, AT, KAPPA) for L in LS]
with open(os.path.join(wd, "plumed.dat"), "w") as fh:
    fh.write(hydration_restraint_input(cases))
for f in ("COLVAR", "forces.dat"):
    if os.path.exists(os.path.join(wd, f)):
        os.remove(os.path.join(wd, f))
env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(PLUMED_ROOT, "lib") + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""))
cmd = [os.path.join(PLUMED_ROOT, "bin", "plumed"), "driver", "--ixyz", "frames.xyz", "--plumed", "plumed.dat",
       "--dump-forces", "forces.dat", "--dump-forces-fmt", "%.15e"]
r = subprocess.run(cmd, cwd=wd, env=env, capture_output=True, text=True)
open(os.path.join(wd, "driver.log"), "w").write(r.stdout + r.stderr)
if r.returncode != 0:
    sys.exit(f"plumed driver rc={r.returncode}, see {wd}/driver.log")
col = np.atleast_2d(np.loadtxt(os.path.join(wd, "COLVAR"), comments="#"))
s_pl, e_pl = col[:, 1:1 + len(LS)], col[:, 1 + len(LS):].sum(1)
f_pl = read_xyz(os.path.join(wd, "forces.dat"))

cvs = [CVSpec(f"h{L}", "hydration", (tuple(water_o), tuple(heavy[:L])), True, {"r_on": 0.325, "r_off": 0.375})
       for L in LS]
biases = [BiasSpec("b", "harmonic", tuple(c.name for c in cvs), {"kappa": [KAPPA] * len(LS), "at": [AT] * len(LS)})]
make = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
legs = {}
for leg, cls, prec in (("torch double", PathABias, "double"), ("torch mixed", PathABias, "mixed"),
                       ("molink mixed", PathAMolink, "mixed")):
    system = make()
    kw = {"cuda_graphs": False} if cls is PathABias else {}
    pa = cls(cvs, biases, system, prm.topology, force_group=1, readout_device="cpu", **kw)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": prec})
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in box])
    ctx.setPositions(pos0 * u.nanometer)          # first setPositions on a mixed Context keeps ~float32 (diag_roundtrip)
    E, F = [], []
    for x in frames:
        ctx.setPositions(x * u.nanometer)
        st = ctx.getState(getEnergy=True, getForces=True, groups={1})
        E.append(st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
        F.append(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
    legs[leg] = (np.array(E), np.array(F), pa)
    del ctx
s_np = np.array([[cref.evaluate(legs["torch double"][2].cvs, x, box, None)[c.name] for c in cvs] for x in frames])
e_np = (0.5 * KAPPA * (s_np - AT) ** 2).sum(1)
E_ref, F_ref = legs["torch double"][0], legs["torch double"][1]
print(f"W = {len(water_o)}, L = {LS}; {len(frames)} frames; N ranges " +
      ", ".join(f"h{L} {s_np[:, i].min():.4f}..{s_np[:, i].max():.4f}" for i, L in enumerate(LS)))
print(f"|E| <= {np.abs(E_ref).max():.3f} kJ/mol, |F| <= {np.abs(F_ref).max():.3f} kJ/mol/nm")
print(f"CV:     PLUMED vs numpy max |dN| = {np.abs(s_pl - s_np).max():.2e}  (per CV: " +
      ", ".join(f"{np.abs(s_pl[:, i] - s_np[:, i]).max():.1e}" for i in range(len(LS))) + ")")
print(f"energy: PLUMED vs numpy harmonic {np.abs(e_pl - e_np).max():.2e}; PLUMED vs TorchForce double "
      f"{np.abs(e_pl - E_ref).max():.2e}")
for leg in ("torch mixed", "molink mixed"):
    print(f"energy: {leg} vs TorchForce double {np.abs(legs[leg][0] - E_ref).max():.2e}")
print(f"forces: PLUMED vs TorchForce double max |dF| = {np.abs(f_pl - F_ref).max():.2e}")
for leg in ("torch mixed", "molink mixed"):
    print(f"forces: {leg} vs TorchForce double max |dF| = {np.abs(legs[leg][1] - F_ref).max():.2e}")
nz = np.abs(F_ref).max(2) > 0
print(f"atoms with a nonzero bias force (TorchForce double): {int(nz.sum(1).min())}..{int(nz.sum(1).max())} per frame")
