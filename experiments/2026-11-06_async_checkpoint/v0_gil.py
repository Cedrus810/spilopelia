"""V0 (docs/design_async_checkpoint.md): does integrator.step release the GIL? A background thread counts in a pure-Python
loop; the main thread runs step(N) + getState (sync). Counter increments during the call vs during an equally long
time.sleep (which releases the GIL) tell the answer. Also: a background thread writing + fsync-free closing a 4 MB file
to the project NFS while step runs (does the write overlap the step?). DHFR, CUDA mixed."""
import os, sys, threading, time
import numpy as np
import openmm as mm, openmm.app as app, openmm.unit as u
import openmmtools
d = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
prm = app.AmberPrmtopFile(os.path.join(d, "JAC.prmtop")); crd = app.AmberInpcrdFile(os.path.join(d, "JAC.inpcrd"))
system = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
ctx.setPeriodicBoxVectors(*crd.boxVectors); ctx.setPositions(crd.positions); integ.step(100); ctx.getState(getEnergy=True)
count = [0]; stop = [False]
def spin():
    while not stop[0]:
        count[0] += 1
th = threading.Thread(target=spin, daemon=True); th.start(); time.sleep(0.2)
for n in (2000, 5000):
    c0 = count[0]; t = time.perf_counter(); integ.step(n); ctx.getState(getEnergy=True); dt = time.perf_counter() - t; c_step = count[0] - c0
    c0 = count[0]; time.sleep(dt); c_sleep = count[0] - c0
    print(f"step({n}) + getState {dt*1e3:.0f} ms: background counter +{c_step} during the call vs +{c_sleep} during sleep of the same length -> ratio {c_step / max(c_sleep, 1):.2f}")
stop[0] = True; th.join()
# overlap of a real write with step
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
blob = os.urandom(4 * 1024 * 1024)
def write(path, res):
    t = time.perf_counter()
    with open(path, "wb") as fh:
        fh.write(blob)
    res.append(time.perf_counter() - t)
t = time.perf_counter(); integ.step(5000); ctx.getState(getEnergy=True); t_step = time.perf_counter() - t
r = []; write(os.path.join(out, "w_alone.bin"), r); t_write = r[0]
r = []; th = threading.Thread(target=write, args=(os.path.join(out, "w_overlap.bin"), r))
t = time.perf_counter(); th.start(); integ.step(5000); ctx.getState(getEnergy=True); t_main = time.perf_counter() - t; th.join(); t_both = time.perf_counter() - t
print(f"step(5000) alone {t_step*1e3:.0f} ms; 4 MB write alone {t_write*1e3:.0f} ms; together: main thread {t_main*1e3:.0f} ms, write {r[0]*1e3:.0f} ms, both done {t_both*1e3:.0f} ms")
for f in ("w_alone.bin", "w_overlap.bin"):
    os.remove(os.path.join(out, f))
