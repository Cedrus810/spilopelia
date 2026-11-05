"""Split the MOLINK path-B table commit (PathBMolink.set_values) into stages and time each one.

Handover 2026-11-05 "待查": on 181 the commit took 21.8 ms (MOLINK) vs 5.7 ms (TorchForce PathBMetaD), 101x101 periodic
table, DHFR. Stages: (1) spline_coefficients (host, OpenMM SplineFitter via ctypes), (2) coefficients -> Python list,
(3) MOLINKForce.setTableValues (SWIG list -> std::vector<double>), (4) updateParametersInContext, (5) one getState
(energy) to wait for the GPU. Also: the same for TorchForce PathBMetaD (setFunctionParameters + updateParametersInContext)
and alternatives for (2)/(3) (ndarray.tolist(), passing the ndarray itself).

Same system / grid as compare.py --pathb (DHFR, 2D phi/psi, grid_bin 100 -> 101x101 periodic). Host wall time, 20 reps.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--precision", default="mixed")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "breakdown.log"), "w")

    def log(msg):
        print(msg, flush=True)
        print(msg, file=logf, flush=True)

    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    import openmmtools
    mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
    from om_sampling.runtime.molink_force import PathBMolink, spline_coefficients
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD
    from om_sampling.spec import config_from_dict

    data = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
    prm = app.AmberPrmtopFile(os.path.join(data, "JAC.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(data, "JAC.inpcrd"))
    prot = [r for r in prm.topology.residues() if any(x.name == "CA" for x in r.atoms())]
    mid = prot[len(prot) // 2].index
    mtd = config_from_dict({
        "cvs": [{"name": "phi", "kind": "torsion", "atoms": f"phi:{mid}"},
                {"name": "psi", "kind": "torsion", "atoms": f"psi:{mid}"}],
        "biases": [{"name": "mtd", "kind": "metad", "cvs": ["phi", "psi"], "sigma": [0.35, 0.35], "height": 1.2,
                    "pace": 500, "biasfactor": 6.0, "temperature": 300.0, "grid_min": ["-pi", "-pi"],
                    "grid_max": ["pi", "pi"], "grid_bin": [100, 100]}]})
    plat = mm.Platform.getPlatformByName("CUDA")

    def table_values(shape, phase=0.0):  # = compare.py
        x, y = np.linspace(-np.pi, np.pi, shape[0]), np.linspace(-np.pi, np.pi, shape[1])
        X, Y = np.meshgrid(x, y, indexing="ij")
        v = 5.0 * np.cos(X + phase) + 3.0 * np.cos(Y - 0.5) + 2.0 * np.cos(X + Y)
        v[-1, :], v[:, -1] = v[0, :], v[:, 0]
        return v.T.reshape(-1).tolist()

    def build(kind):
        system = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
        pa = PathABias(mtd.cvs, [], system, prm.topology, add_to_system=False, readout_device="cpu")
        pb = (PathBMetaD(pa, mtd.biases[0], system, cuda_graphs=True, force_group=1) if kind == "torch"
              else PathBMolink(pa, mtd.biases[0], system, force_group=1))
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        ctx = mm.Context(system, integ, plat, {"Precision": a.precision})
        ctx.setPeriodicBoxVectors(*crd.boxVectors)
        ctx.setPositions(crd.positions)
        integ.step(10)
        ctx.getState(getEnergy=True)
        return pb, ctx

    T = time.perf_counter
    ms = lambda t0: 1e3 * (T() - t0)
    res = {}

    # --- MOLINK, stage by stage ---
    pb, ctx = build("molink")
    shape, lims, per = pb.grid_shape, pb._limits(), all(pb.periodic)
    vals = [table_values(shape, 0.01 * k) for k in range(a.reps + 1)]
    pb.set_values(ctx, vals[0]); ctx.getState(getEnergy=True)
    st = {k: [] for k in ("coeffs", "tolist_comp", "tolist_np", "setTable_list", "setTable_ndarray", "update",
                          "getState", "total_set_values")}
    for k in range(1, a.reps + 1):
        t0 = T(); c = spline_coefficients([float(v) for v in vals[k]], shape, lims, per); st["coeffs"].append(ms(t0))
        t0 = T(); lc = [float(x) for x in c]; st["tolist_comp"].append(ms(t0))
        t0 = T(); ln = c.tolist(); st["tolist_np"].append(ms(t0))
        assert lc == ln
        t0 = T(); pb.force.setTableValues(pb.table_index, lc); st["setTable_list"].append(ms(t0))
        try:
            t0 = T(); pb.force.setTableValues(pb.table_index, c); st["setTable_ndarray"].append(ms(t0))
        except Exception as e:  # SWIG may refuse an ndarray
            st["setTable_ndarray"].append(float("nan"))
            if k == 1:
                log(f"setTableValues(ndarray) refused: {type(e).__name__}: {e}")
        back = np.asarray(pb.force.getTableValues(pb.table_index), dtype=np.float64)
        if not np.array_equal(back, c):
            raise SystemExit(f"setTableValues(ndarray) stored different values: max |d| {np.abs(back - c).max()}")
        t0 = T(); pb.force.updateParametersInContext(ctx); st["update"].append(ms(t0))
        t0 = T(); ctx.getState(getEnergy=True); st["getState"].append(ms(t0))
    for k in range(1, a.reps + 1):  # the production call as compare.py timed it
        t0 = T(); pb.set_values(ctx, vals[k]); ctx.getState(getEnergy=True); st["total_set_values"].append(ms(t0))
    n_coeff = len(c)
    res["molink"] = {k: float(np.median(v)) for k, v in st.items()}
    log(f"MOLINK ({n_coeff} coefficients, {shape}): " + ", ".join(f"{k} {v:.3f}" for k, v in res["molink"].items()))
    del ctx

    # --- TorchForce PathBMetaD ---
    pb, ctx = build("torch")
    pb.set_values(ctx, vals[0]); ctx.getState(getEnergy=True)
    st = {k: [] for k in ("set_values", "getState", "total")}
    for k in range(1, a.reps + 1):
        t0 = T(); pb.set_values(ctx, vals[k]); st["set_values"].append(ms(t0))
        t0 = T(); ctx.getState(getEnergy=True); st["getState"].append(ms(t0))
    for k in range(1, a.reps + 1):
        t0 = T(); pb.set_values(ctx, vals[k]); ctx.getState(getEnergy=True); st["total"].append(ms(t0))
    res["torch"] = {k: float(np.median(v)) for k, v in st.items()}
    log("TorchForce PathBMetaD: " + ", ".join(f"{k} {v:.3f}" for k, v in res["torch"].items()))
    json.dump(res, open(os.path.join(a.out, "breakdown.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
