"""Does the MOLINK leg apply the same OPES bias as the TorchForce leg on this exact configuration? (user 2026-11-17:
"可以你就在181做", after the H-start dF disagreed with OuterUS.)

Same System (sert_case.build), same CV/bias spec (sert_case.ours_config), legs built the way api.Job builds them
(TorchForce: PathABias + PathBMetaD; MOLINK: PathAMolink + PathBMolink), bias in force group 1. Table = the final
OPES bias of our H production (kernels in prod_fulda/molink_H/state.json, summed with OuterUS analyze_opes.bias_V on
the grid nodes, first CV fastest = the order the Sidecar commits). Frames: full-system frames of the two start reps'
pre_equilibration.dcd (with their boxes). Compared per frame: group-1 energy and per-atom forces.
Legs: torch double (reference), torch mixed (noise scale), molink mixed with / without hydration neighbour list,
molink double with list. Bound as in tests/molink: 3 x (torch mixed vs double) + 1e3 eps64 floor.
    python parity_bias.py   (needs OM_ES_MOLINK_BUILD / OPENMM_KOKKOS_PLUGIN_DIR; writes parity_bias.json)
"""
import gc
import json
import os
import sys
from pathlib import Path

import numpy as np
import openmm as mm
import openmm.unit as u

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/home/ruigengji/OuterUS/experiments/2026-11-08_opes")
import sert_case as sc  # noqa: E402
from analyze_opes import bias_V, opes_params  # noqa: E402

mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
from om_sampling.runtime.molink_force import PathAMolink, PathBMolink  # noqa: E402
from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD  # noqa: E402
from om_sampling.spec import config_from_dict  # noqa: E402

EPS64 = np.finfo(np.float64).eps
cfgd = sc.ours_config("H", "molink")
cfg = config_from_dict({"cvs": cfgd["cvs"], "biases": cfgd["biases"]})
spec = cfg.biases[0]

# final OPES bias of the H production on the grid nodes (x = dleu fastest)
st = json.loads((HERE / "prod_fulda" / "molink_H" / "state.json").read_text())
side = st["sidecar"]["state"]
m = side["lanes"]["method"]["method"]
b = side["biases"][0]
pf, eps, cut2 = opes_params(b)
g = [np.linspace(b["grid_min"][k], b["grid_max"][k], b["grid_bin"][k] + 1) for k in range(2)]
X, Y = np.meshgrid(g[0], g[1])
table = bias_V(np.c_[X.ravel(), Y.ravel()], m["kernels"], m["sum_weights"], m["zed"], pf, eps, cut2)
print(f"table: {len(m['kernels'])} kernels, nodes {len(table)}, V in [{table.min():.2f}, {table.max():.2f}] kJ/mol",
      flush=True)

# frames (full system) from both start reps
import mdtraj as md  # noqa: E402
frames = []
for rep, idx in ((7, [0, 60, 120, 180, 211]), (1, [0, 50, 100, 139])):
    d = sc.RUNS / f"rep{rep}"
    for i in idx:
        fr = md.load_frame(str(d / "pre_equilibration.dcd"), i, top=str(d / "topology.cif"))
        frames.append((f"rep{rep}:{i}", fr.xyz[0].astype(np.float64), fr.unitcell_vectors[0].astype(np.float64)))


def run_leg(leg, prec, nl=True):
    bundle = sc.build(7, 211, 1)
    system = bundle["system"]
    if leg == "torch":
        pa = PathABias(cfg.cvs, [], system, None, readout_device="cpu", add_to_system=False)
        pb = PathBMetaD(pa, spec, system, cuda_graphs=False, force_group=1)
    else:
        pa = PathAMolink(cfg.cvs, [], system, None, hydration_neighbor_list=nl)
        pb = PathBMolink(pa, spec, system, force_group=1, hydration_neighbor_list=nl)
    assert tuple(pb.grid_shape) == (121, 161), pb.grid_shape
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": prec})
    pb.set_values(ctx, list(table))
    E, F, S = [], [], []
    for name, x, box in frames:
        ctx.setPeriodicBoxVectors(*(box * u.nanometer))
        ctx.setPositions(x * u.nanometer)
        s = ctx.getState(getEnergy=True, getForces=True, groups={1})
        E.append(s.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
        F.append(s.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
        if leg == "torch" and prec == "double":
            S.append(np.asarray(pa.evaluate_cvs(x, box), dtype=float).ravel()[:2].tolist())
    del ctx, pb, pa, system
    gc.collect()
    return np.array(E), np.array(F), S


res = {}
cvs = None
for key in (("torch", "double", True), ("torch", "mixed", True), ("molink", "mixed", True),
            ("molink", "mixed", False), ("molink", "double", True)):
    E, F, S = run_leg(*key)
    res[key] = (E, F)
    if S:
        cvs = S
    print(f"done {key}", flush=True)

ref_e, ref_f = res[("torch", "double", True)]
noise_e = np.abs(res[("torch", "mixed", True)][0] - ref_e).max()
noise_f = np.abs(res[("torch", "mixed", True)][1] - ref_f).max()
floor_e, floor_f = 1e3 * EPS64 * np.abs(ref_e).max(), 1e3 * EPS64 * np.abs(ref_f).max()
out = {"frames": [f[0] for f in frames], "cv_dleu_nw": cvs, "E_torch_double": ref_e.tolist(),
       "noise_torch_mixed_vs_double": {"E": noise_e, "F": noise_f}, "bound": {"E": 3 * noise_e + floor_e,
                                                                              "F": 3 * noise_f + floor_f}, "legs": {}}
print(f"\nframes (dleu, nw): " + "  ".join(f"{n} ({c[0]:.3f}, {c[1]:.2f})" for n, c in zip(out["frames"], cvs)))
print(f"torch double E per frame: " + " ".join(f"{e:.3f}" for e in ref_e))
print(f"torch mixed vs double: E {noise_e:.2e}, F {noise_f:.2e}  -> bound E {3 * noise_e + floor_e:.2e}, "
      f"F {3 * noise_f + floor_f:.2e}")
for key in (("molink", "mixed", True), ("molink", "mixed", False), ("molink", "double", True)):
    E, F = res[key]
    de, df = np.abs(E - ref_e).max(), np.abs(F - ref_f).max()
    ok = de <= 3 * noise_e + floor_e and df <= 3 * noise_f + floor_f
    out["legs"][f"{key[0]} {key[1]} nl={key[2]}"] = {"dE_max": float(de), "dF_max": float(df), "within": bool(ok),
                                                     "E": E.tolist()}
    print(f"{key[0]} {key[1]} nl={key[2]} vs torch double: E {de:.2e}, F {df:.2e}  {'WITHIN' if ok else 'OUTSIDE'} bound")
(HERE / "parity_bias.json").write_text(json.dumps(out, indent=1, default=float))
