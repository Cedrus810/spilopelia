"""Which side carries the 3.6e-7 double-precision force difference in test_mixed: torch or the native mirror?
Compare both against PLUMED (independent, double) per atom, and per CV kind by building single-term configs."""
import os, sys
ROOT = "/home/ruigengji/openmm-ES"; sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "tests")]
import numpy as np
import conftest, ala2_case
from ala2_case import context, energy_forces
from om_sampling.diagnostics.native_mirror import native_force
from om_sampling.diagnostics.plumed_driver import run_driver
from om_sampling.runtime.openmm_torchforce import PathABias
A = ala2_case.load()
def run(cvs, biases, tag):
    pl = run_driver(os.path.join(ROOT, "experiments/2026-10-15_phase1/diag_plumed", tag), A.frames, A.box, A.masses, cvs, biases)
    out = {}
    for kind in ("torch", "native"):
        s = A.make_system()
        if kind == "native":
            f = native_force(cvs, biases, A.masses); f.setForceGroup(1); s.addForce(f)
        else:
            PathABias(cvs, biases, s, A.topology, force_group=1)
        c = context(s, "double")
        out[kind] = np.array([energy_forces(c, f, A.box)[1] for f in pl["frames"]])
    dt, dn = np.abs(out["torch"] - pl["forces"]), np.abs(out["native"] - pl["forces"])
    print(f"{tag:28s} |F|max {np.abs(pl['forces']).max():9.1f}  torch-plumed {dt.max():.1e}  native-plumed {dn.max():.1e}"
          f"  (worst native atom {np.unravel_index(dn.argmax(), dn.shape)[1]})", flush=True)
bias = {b.name: b for b in A.biases}
cv = {c.name: c for c in A.cvs}
run([c for c in A.cvs if c.name != "cenm"], [b for b in A.biases if b.name != "rcen"], "all_but_cenm")
for bname in ("us", "rd", "uw", "lw", "rc"):
    b = bias[bname]
    need = set(b.cvs) | ({"dintra", "phi"} if "comb" in b.cvs else set())
    run([c for c in A.cvs if c.name in need], [b], bname)
