"""Split the §5.5 boundary readout on DHFR (23,558 atoms, phi/psi residue 79): getState(positions), positions to numpy
(nm), the float64 CVSet graph on cuda (current default) / on cpu / on cuda with only the CV atoms gathered on the host.
Median of 50, host wall time. Also checks the CV values of the variants against the current path (bitwise)."""
import os, sys, time
import numpy as np
import openmm as mm, openmm.app as app, openmm.unit as u
import openmmtools, torch
from om_sampling.runtime.openmm_torchforce import PathABias
from om_sampling.spec import CVSpec
d = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
prm = app.AmberPrmtopFile(os.path.join(d, "JAC.prmtop")); crd = app.AmberInpcrdFile(os.path.join(d, "JAC.inpcrd"))
system = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
cvs = [CVSpec("phi", "torsion", "phi:79", True, {}), CVSpec("psi", "torsion", "psi:79", True, {})]
pa_gpu = PathABias(cvs, [], system, prm.topology, add_to_system=False, readout_device="cuda")
pa_cpu = PathABias(cvs, [], system, prm.topology, add_to_system=False, readout_device="cpu")
integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
ctx.setPeriodicBoxVectors(*crd.boxVectors); ctx.setPositions(crd.positions); integ.step(10)
T = time.perf_counter; st = {k: [] for k in ("getState", "positions_np", "box_np", "cvset_cuda", "cvset_cpu", "cv_values_from_state_cuda", "cv_values_from_state_cpu")}
for _ in range(50):
    integ.step(5)
    t = T(); s = ctx.getState(getPositions=True); st["getState"].append(T() - t)
    t = T(); x = s.getPositions(asNumpy=True).value_in_unit(u.nanometer); st["positions_np"].append(T() - t)
    t = T(); b = s.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer); st["box_np"].append(T() - t)
    t = T(); g = pa_gpu.evaluate_cvs(x, b); st["cvset_cuda"].append(T() - t)
    t = T(); c = pa_cpu.evaluate_cvs(x, b); st["cvset_cpu"].append(T() - t)
    t = T(); g2 = pa_gpu.cv_values_from_state(s); st["cv_values_from_state_cuda"].append(T() - t)
    t = T(); c2 = pa_cpu.cv_values_from_state(s); st["cv_values_from_state_cpu"].append(T() - t)
    assert np.array_equal(g, g2) and np.array_equal(c, c2)
    st.setdefault("cpu_minus_cuda_max", []).append(float(np.abs(c - g).max()))
for k, v in st.items():
    print(f"{k:28s} {('%.3f ms' % (1e3 * np.median(v))) if k != 'cpu_minus_cuda_max' else ('max %.3e rad' % max(v))}")
