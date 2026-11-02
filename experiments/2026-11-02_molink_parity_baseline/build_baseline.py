"""Parity baseline for a second force backend (MOLINKForce, molink request 2026-11-02 item 4; user: "对的 我们慢慢新增"):
the TorchForce leg's CV values, bias energies and forces on a fixed set of frames, to compare another leg against.

Case = the 10-28 performance ledger's path A phi/psi umbrella (experiments/2026-10-28_perf_ledger/ledger_protein.py):
DHFR (openmmtools JAC.prmtop/inpcrd, PME 0.9 nm, HBonds; 23,558 atoms), phi/psi of the middle protein residue,
harmonic bias kappa [200, 150] kJ/mol/rad^2 at [-1.2, 2.9] rad. Two global-parameter sets: P0 = those, P1 = kappa
[300, 100] at [0.5, -0.5] (exercises setParameter).
Frames: 20, one every 1000 steps of a CUDA mixed path A run (LangevinMiddle 300 K, 1/ps, 2 fs) after a 200-step
minimization; positions as returned by getState (continuous, not wrapped), box per frame.
Per frame and parameter set:
  numpy float64 reference: CV values (cv/reference.py) and bias energy (bias/reference.py);
  the float64 CV readout (CVSet on the readout device, contract §5.5);
  TorchForce on CUDA in mixed and in double precision: energy and forces of the bias force group only (group 1).
The mixed - double difference is the noise scale of the TorchForce leg in mixed precision (tolerances are derived
from it, plan §11); nothing here is a pass/fail threshold.

    PYTHONPATH=src python experiments/2026-11-02_molink_parity_baseline/build_baseline.py
"""
import json
import os
import socket
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N_FRAMES, STRIDE, SEED = 20, 1000, 20261102
P0 = {"phi": (200.0, -1.2), "psi": (150.0, 2.9)}
P1 = {"phi": (300.0, 0.5), "psi": (100.0, -0.5)}


def main():
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    import openmmtools
    import torch
    from om_sampling.bias import reference as bref
    from om_sampling.cv import reference as cref
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec import BiasSpec, CVSpec

    data = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
    prm = app.AmberPrmtopFile(os.path.join(data, "JAC.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(data, "JAC.inpcrd"))
    make_system = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer,
                                           constraints=app.HBonds)
    prot = [r for r in prm.topology.residues() if any(x.name == "CA" for x in r.atoms())]
    mid = prot[len(prot) // 2].index
    pp = [CVSpec("phi", "torsion", f"phi:{mid}", True, {}), CVSpec("psi", "torsion", f"psi:{mid}", True, {})]
    pp_bias = [BiasSpec("us", "harmonic", ("phi", "psi"),
                        {"kappa": [P0["phi"][0], P0["psi"][0]], "at": [P0["phi"][1], P0["psi"][1]]})]

    def build(precision):
        system = make_system()
        pa = PathABias(pp, pp_bias, system, prm.topology, cuda_graphs=True, force_group=1)
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(SEED)
        ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": precision})
        ctx.setPeriodicBoxVectors(*crd.boxVectors)
        ctx.setPositions(crd.positions)
        return system, pa, ctx

    # frames
    system, pa, ctx = build("mixed")
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, SEED)
    pos, box, steps = [], [], []
    for k in range(N_FRAMES):
        ctx.getIntegrator().step(STRIDE)
        st = ctx.getState(getPositions=True)
        pos.append(st.getPositions(asNumpy=True).value_in_unit(u.nanometer))
        box.append(st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))
        steps.append(ctx.getStepCount())
    pos, box = np.array(pos, dtype=np.float64), np.array(box, dtype=np.float64)
    masses = pa.masses
    cv_atoms = {c.name: [int(i) for i in c.atoms] for c in pa.cvs}
    gname = lambda what, cv: pa.biases[0].global_name(what, cv)
    psets = []
    for P in (P0, P1):
        psets.append({gname("kappa", cv): P[cv][0] for cv in ("phi", "psi")}
                     | {gname("at", cv): P[cv][1] for cv in ("phi", "psi")})
    del ctx

    # numpy reference and float64 readout
    periods = {c.name: c.period for c in pa.cvs}
    cv_np = np.array([[cref.evaluate(pa.cvs, pos[f], box[f], masses)[n] for n in ("phi", "psi")] for f in range(N_FRAMES)])
    e_np = np.array([[bref.energy(pa.biases, dict(zip(("phi", "psi"), cv_np[f])), periods, ps) for f in range(N_FRAMES)]
                     for ps in psets])
    cv_ro = np.array([pa.evaluate_cvs(pos[f], box[f]) for f in range(N_FRAMES)], dtype=np.float64)

    # TorchForce leg, mixed and double
    out = {}
    for prec in ("mixed", "double"):
        system, pa_p, ctx = build(prec)
        E = np.zeros((len(psets), N_FRAMES))
        F = np.zeros((len(psets), N_FRAMES, pos.shape[1], 3))
        for i, ps in enumerate(psets):
            pa_p.set_parameters(ctx, ps)
            for f in range(N_FRAMES):
                ctx.setPeriodicBoxVectors(*(mm.Vec3(*r) for r in box[f]))
                ctx.setPositions(pos[f] * u.nanometer)
                st = ctx.getState(getEnergy=True, getForces=True, groups={1})
                E[i, f] = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
                F[i, f] = st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
        out[prec] = (E, F)
        del ctx

    em, fm = out["mixed"]
    ed, fd = out["double"]
    cv_set = sorted({i for v in cv_atoms.values() for i in v})
    off = np.ones(pos.shape[1], bool)
    off[cv_set] = False
    np.savez_compressed(os.path.join(HERE, "baseline_dhfr_pp.npz"), positions_nm=pos, box_nm=box, steps=np.array(steps),
                        cv_names=np.array(["phi", "psi"]), cv_numpy=cv_np, cv_readout=cv_ro,
                        param_names=np.array(list(psets[0])), param_values=np.array([list(p.values()) for p in psets]),
                        energy_numpy=e_np, energy_mixed=em, energy_double=ed, forces_mixed=fm, forces_double=fd,
                        cv_atoms=np.array(cv_set))
    fscale = np.abs(fd).max()
    summary = {
        "host": socket.gethostname(), "gpu": torch.cuda.get_device_name(0), "openmm": mm.__version__,
        "torch": torch.__version__, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "system": "DHFR JAC.prmtop/inpcrd, PME 0.9 nm, HBonds", "atoms": int(pos.shape[1]), "residue": mid,
        "cv_atoms": cv_atoms, "frames": N_FRAMES, "steps": steps, "param_sets": psets,
        "cv_readout_vs_numpy_max_rad": float(np.abs(cv_ro - cv_np).max()),
        "energy_double_vs_numpy_max_kJmol": float(np.abs(ed - e_np).max()),
        "energy_mixed_vs_double_max_kJmol": float(np.abs(em - ed).max()),
        "energy_range_kJmol": [float(ed.min()), float(ed.max())],
        "forces_mixed_vs_double_max_kJmolnm": float(np.abs(fm - fd).max()),
        "forces_max_abs_kJmolnm": float(fscale),
        "forces_nonzero_outside_cv_atoms": int(np.count_nonzero(fd[:, :, off]) + np.count_nonzero(fm[:, :, off])),
    }
    json.dump(summary, open(os.path.join(HERE, "baseline_summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
