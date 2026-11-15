"""Do Contexts whose MOLINK module create fails leak GPU memory? 12 failing creates (bad st_l), then 12 successful
creates (deleted), in one process; GPU memory used (nvidia-smi, this GPU) after each."""
import json, subprocess, sys
sys.path[:0] = ["tests/molink", "tests"]
from test_molink_steinhardt import GOOD
from test_molink_rmsd import _module_context


def used():
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.split()[0])


print("start", used(), "MiB", flush=True)
for k in range(12):
    try:
        _module_context(dict(GOOD, st_l=[5]))
    except Exception as e:
        msg = str(e)[-60:]
    print(f"failed create {k}: {used()} MiB ({msg})", flush=True)
for k in range(12):
    ctx = _module_context(GOOD)
    del ctx
    print(f"ok create {k}: {used()} MiB", flush=True)
