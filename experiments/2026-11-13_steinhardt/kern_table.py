"""Per-step µs of stCentreKernel / stForceKernel / all kernels from nsys_181_<tag>/q6w2000_<mode>_kern.csv."""
import csv, os, sys
HOST = os.environ.get("HOSTTAG", "181")
for tag in sys.argv[1:]:
    for m in ("list", "all"):
        rows = [r for r in csv.reader(open(f"nsys_{HOST}_{tag}/q6w2000_{m}_kern.csv")) if len(r) > 8 and r[1][:1].isdigit()]
        n = float(rows[0][2]); g = {r[8].split("(")[0].split("::")[-1]: float(r[3]) / 1e3 for r in rows}
        print(f"{tag:7s} {m:4s} centre {g.get('stCentreKernel', 0):7.1f}  force {g.get('stForceKernel', 0):7.1f}  "
              f"all kernels {sum(float(r[1]) for r in rows) / n / 1e3:7.1f} us/step")
