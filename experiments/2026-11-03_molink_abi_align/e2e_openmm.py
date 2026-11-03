"""End-to-end run of the aligned module inside OpenMM: MOLINKForce("abi.module") built from Python through molink's SWIG
wrapper (molink/docs/ABI_MODULE_LOADER_DESIGN.md §2.5, §2.6 A), on the openmm-ES parity baseline
(experiments/2026-11-02_molink_parity_baseline: DHFR path A phi/psi, 20 frames x 2 global-parameter sets).

The System is built as in build_baseline.py (JAC.prmtop, PME 0.9 nm, HBonds); the bias is a MOLINKForce in force group
1 with setModuleConfig({"torsions": ...}) and the four global parameters under the baseline's names. CUDA mixed and
double; per parameter set (switched with context.setParameter) and frame: box + positions set, energy and forces of
group 1. Compared with the baseline's TorchForce double / mixed and with the ctypes run of the same module
(abi_smoke_out.npz). Prints numbers; no pass/fail thresholds (plan §11: the noise scale is the baseline's mixed vs
double).

    PYTHONPATH=<molink build>/cuda/python OPENMM_KOKKOS_PLUGIN_DIR=<molink build>/cuda/plugins python e2e_openmm.py
"""
import importlib.util
import json
import os
import socket
import time

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u

import molinkforce

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "..", "2026-11-02_molink_parity_baseline")
LIB = os.path.join(HERE, "libost_torsion_umbrella.so")
GLOBALS = ["us_kappa_phi", "us_kappa_psi", "us_at_phi", "us_at_psi"]   # buffer order [kappa_0.., at_0..]


def main():
    loaded = mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
    assert any("OpenMMMOLINKCuda" in x for x in loaded), loaded
    b = np.load(os.path.join(BASE, "baseline_dhfr_pp.npz"))
    summ = json.load(open(os.path.join(BASE, "baseline_summary.json")))
    torsions = [summ["cv_atoms"]["phi"], summ["cv_atoms"]["psi"]]
    pnames = [str(x) for x in b["param_names"]]
    psets = [[float(b["param_values"][i][pnames.index(k)]) for k in GLOBALS] for i in range(2)]
    pos_all, box_all = b["positions_nm"], b["box_nm"]
    nf, n = pos_all.shape[:2]
    data = os.path.join(os.path.dirname(importlib.util.find_spec("openmmtools").origin), "data", "dhfr")
    prm = app.AmberPrmtopFile(os.path.join(data, "JAC.prmtop"))
    cuda = mm.Platform.getPlatformByName("CUDA")
    ctypes_out = np.load(os.path.join(HERE, "abi_smoke_out.npz"))

    res = {"host": socket.gethostname(), "date": time.strftime("%Y-%m-%d %H:%M:%S"), "openmm": mm.__version__,
           "molinkforce": molinkforce.__file__, "module": LIB, "atoms": n, "frames": nf}
    off = np.ones(n, bool)
    off[sorted({a for t in torsions for a in t})] = False
    for prec in ("mixed", "double"):
        system = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
        f = molinkforce.MOLINKForce("abi.module")
        f.setModuleLibrary(LIB)
        f.setModuleConfig(json.dumps({"torsions": torsions}))
        for name, v in zip(GLOBALS, psets[0]):
            f.addGlobalParameter(name, v)
        f.setForceGroup(1)
        system.addForce(f)
        ctx = mm.Context(system, mm.VerletIntegrator(0.001), cuda, {"Precision": prec})
        E = np.zeros((2, nf))
        F = np.zeros((2, nf, n, 3))
        for i, p in enumerate(psets):
            for name, v in zip(GLOBALS, p):
                ctx.setParameter(name, v)
            for k in range(nf):
                ctx.setPeriodicBoxVectors(*(mm.Vec3(*r) for r in box_all[k]))
                ctx.setPositions(pos_all[k] * u.nanometer)
                st = ctx.getState(getEnergy=True, getForces=True, groups={1})
                E[i, k] = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
                F[i, k] = st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
        del ctx
        res[prec] = {
            "energy_vs_torch_double_max_kJmol": float(np.abs(E - b["energy_double"]).max()),
            "forces_vs_torch_double_max_kJmolnm": float(np.abs(F - b["forces_double"]).max()),
            "energy_vs_torch_mixed_max_kJmol": float(np.abs(E - b["energy_mixed"]).max()),
            "forces_vs_torch_mixed_max_kJmolnm": float(np.abs(F - b["forces_mixed"]).max()),
            "energy_vs_ctypes_module_max_kJmol": float(np.abs(E - ctypes_out["energy"]).max()),
            "forces_vs_ctypes_module_max_kJmolnm": float(np.abs(F - ctypes_out["forces"]).max()),
            "forces_nonzero_outside_cv_atoms": int(np.count_nonzero(F[:, :, off])),
            "energy_P1_minus_P0_frame0_kJmol": float(E[1, 0] - E[0, 0]),
        }
    # a failed create surfaces the module's reason through molink's loader (molink_module_create_error, design §2.5)
    system = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    f = molinkforce.MOLINKForce("abi.module")
    f.setModuleLibrary(LIB)
    f.setModuleConfig(json.dumps({"torsions": [[0, 1, 2, n + 5], torsions[1]]}))
    for name, v in zip(GLOBALS, psets[0]):
        f.addGlobalParameter(name, v)
    system.addForce(f)
    try:
        mm.Context(system, mm.VerletIntegrator(0.001), cuda, {"Precision": "mixed"})
        res["create_error_through_loader"] = {"raised": False}
    except Exception as e:
        msg = str(e)
        res["create_error_through_loader"] = {"raised": True, "message": msg,
                                              "has_reason": f"torsion atom {n + 5} >= n_atoms {n}" in msg}
    res["baseline_noise"] = {"energy_torch_mixed_vs_double_max_kJmol": summ["energy_mixed_vs_double_max_kJmol"],
                             "forces_torch_mixed_vs_double_max_kJmolnm": summ["forces_mixed_vs_double_max_kJmolnm"],
                             "forces_max_abs_kJmolnm": summ["forces_max_abs_kJmolnm"]}
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(HERE, "e2e_openmm.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
