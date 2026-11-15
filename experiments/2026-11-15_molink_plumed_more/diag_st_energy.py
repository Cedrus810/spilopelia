"""parity_st: MOLINK energies exceeded the double floor by 2-4x for q6ab / lq6 (forces fine). Same frames: per frame
Q_readout (CVSet float64), Q from the MOLINK energy (at + sign * sqrt(2E/k)), Q from the TorchForce-leg energy (CUDA
double, PathABias), and the energies vs PLUMED. Separates "module's internal Q" from "OpenMM energy path / bound"."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parity_st import CASES, AT, KAPPA, N, BOX, spec, HERE
import openmm as mm, openmm.unit as u
from om_sampling.runtime.molink_force import PathAMolink
from om_sampling.runtime.openmm_torchforce import PathABias
ref = np.load(os.path.join(HERE, "ref_st.npz"))
for name in CASES:
    cvs, biases = spec(name)
    res = {}
    for leg, cls in (("molink", PathAMolink), ("torch", PathABias)):
        s = mm.System()
        for _ in range(N):
            s.addParticle(1.0)
        s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
        z = mm.CustomNonbondedForce("0.0"); z.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
        z.setCutoffDistance(1.0 * u.nanometer)
        for _ in range(N):
            z.addParticle([])
        s.addForce(z)
        kw = {"cuda_graphs": False} if leg == "torch" else {}
        pa = cls(cvs, biases, s, None, force_group=1, readout_device="cpu", **kw)
        ctx = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "double"})
        E, Qr = [], []
        for f in ref[f"{name}_frames"]:
            ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX]); ctx.setPositions(f * u.nanometer)
            E.append(ctx.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
            Qr.append(pa.cv_values(ctx)[0])
        res[leg] = (np.array(E), np.array(Qr))
        del ctx
    pc, pb = ref[f"{name}_cv"], ref[f"{name}_bias"]
    sign = np.sign(pc - AT)
    for leg in ("molink", "torch"):
        E, Qr = res[leg]
        Qe = AT + sign * np.sqrt(2 * E / KAPPA)
        print(f"{name:5s} {leg:6s}: |E - E_plumed| max {np.abs(E - pb).max():.1e}; Q(from E) - Q_plumed max {np.abs(Qe - pc).max():.1e}; "
              f"Q_readout - Q_plumed max {np.abs(Qr - pc).max():.1e}")
