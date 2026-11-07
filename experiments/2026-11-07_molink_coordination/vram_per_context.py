"""GPU memory of this process after k Contexts, each with one PathAMolink (harmonic on a distance), evaluated once.
Hypothesis under test: geomBiasKernel's per-thread stack (19.6 KB in <= 0.3.0-pre, 176 B after moving its arrays to
shared memory) makes CUDA reserve ~stack x max resident threads of local memory per Context.
    python vram_per_context.py MODULE_DIR|none K   (none: no MOLINKForce, OpenMM only)"""
import os, subprocess, sys
import numpy as np
import openmm as mm, openmm.unit as u
mod, K = sys.argv[1], int(sys.argv[2])
if mod != "none":
    os.environ["OM_ES_MOLINK_MODULES"] = mod
from om_sampling.spec import config_from_dict
from om_sampling.runtime.molink_force import PathAMolink

def used():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return sum(int(l.split(",")[1]) for l in out.splitlines() if l.split(",")[0].strip() == str(os.getpid()))

cfg = config_from_dict({"cvs": [{"name": "d", "kind": "distance", "atoms": [0, 1]}],
                        "biases": [{"name": "h", "kind": "harmonic", "cvs": ["d"], "kappa": [10.0], "at": [0.5]}]})
ctxs, rows = [], []
for k in range(K):
    s = mm.System()
    for _ in range(4):
        s.addParticle(12.0)
    if mod != "none":
        PathAMolink(cfg.cvs, cfg.biases, s, None, readout_device="cpu")
    else:
        f = mm.CustomBondForce("r"); f.addBond(0, 1, []); s.addForce(f)
    c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    c.setPositions(np.random.default_rng(k).uniform(0, 1, (4, 3)) * u.nanometer)
    c.getState(getEnergy=True, getForces=True)
    ctxs.append(c)
    rows.append(used())
print(f"{mod}: MiB after 1..{K} contexts: {rows}; per extra context {(rows[-1] - rows[0]) / max(K - 1, 1):.0f}")
