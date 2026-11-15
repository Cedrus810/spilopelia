"""Control for diag_leak.py: does a Context whose creation fails in plain OpenMM (a CustomExternalForce with an unknown
function, no MOLINK) leak GPU memory too? 8 failing creates, GPU memory after each."""
import subprocess
import openmm as mm


def used():
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.split()[0])


print("start", used(), "MiB", flush=True)
for k in range(8):
    s = mm.System()
    for _ in range(4):
        s.addParticle(12.0)
    f = mm.CustomExternalForce("nosuchfunction(x)")
    for i in range(4):
        f.addParticle(i, [])
    s.addForce(f)
    try:
        mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
        msg = "created?!"
    except Exception as e:
        msg = str(e)[:60]
    print(f"failed create {k}: {used()} MiB ({msg})", flush=True)
