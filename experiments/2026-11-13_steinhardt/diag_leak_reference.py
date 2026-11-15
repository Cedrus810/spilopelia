"""Fix candidate for the create-error tests: the same failing / good MOLINK configs on the Reference platform (no CUDA
context). Prints the error text (must be the module's reason) and GPU memory after each."""
import json, subprocess, sys
sys.path[:0] = ["tests/molink", "tests"]
import openmm as mm
from test_molink_steinhardt import GOOD
from test_molink_rmsd import _free_system


def used():
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.split()[0])


def make(cfg):
    from om_sampling.runtime.molink_force import module_library, molinkforce
    s = _free_system(4, False)
    f = molinkforce().MOLINKForce("abi.module")
    f.setModuleLibrary(module_library("ost_geom_bias"))
    f.setModuleConfig(json.dumps(cfg))
    f.addGlobalParameter("k", 1.0)
    f.addGlobalParameter("a", 0.0)
    s.addForce(f)
    return mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))


print("start", used(), "MiB", flush=True)
for k in range(6):
    try:
        make(dict(GOOD, st_l=[5]))
        msg = "created?!"
    except Exception as e:
        msg = str(e)[-70:]
    print(f"failed create {k}: {used()} MiB ({msg})", flush=True)
ctx = make(GOOD)
print("good config creates on Reference:", ctx.getPlatform().getName(), used(), "MiB", flush=True)
