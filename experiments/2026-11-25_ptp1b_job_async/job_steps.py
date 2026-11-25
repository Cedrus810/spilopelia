"""Read-only: per-step statistics of a job's nsys sqlite (steps split at integrateLangevinMiddlePart1, first 1,000
skipped): mean / median wall, the steps longer than median + 50 us and how often they come, and for the median step
each MOLINKForce's chain (gatherKernel .. scatterKernel / asyncJoinKernel): span and summed kernel time.
    python job_steps.py prof.sqlite"""
import bisect
import sqlite3
import sys

import numpy as np

c = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
names = dict(c.execute("select id, value from StringIds"))
ks = [(s, e, names[n], st) for s, e, n, st in
      c.execute("select start, end, shortName, streamId from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
ms = list(c.execute("select start, end, streamId, bytes from CUPTI_ACTIVITY_KIND_MEMSET order by start"))
p1 = [s for s, e, n, st in ks if n == "integrateLangevinMiddlePart1"][1000:]
w = np.diff(p1) / 1000.0
med = float(np.median(w))
long_ = w > med + 50
print(f"steps {len(w)}: mean {w.mean():.1f} us, median {med:.1f}, p10 {np.percentile(w, 10):.1f}, p90 "
      f"{np.percentile(w, 90):.1f}; steps > median + 50 us: {long_.sum()} ({100 * long_.mean():.1f} %), their mean "
      f"{w[long_].mean() if long_.any() else 0:.1f} us, contributing {(w[long_] - med).sum() / len(w):.1f} us/step "
      f"over the median")
gaps = np.diff(np.where(long_)[0])
if len(gaps):
    vals, cnt = np.unique(gaps, return_counts=True)
    top = sorted(zip(cnt, vals), reverse=True)[:4]
    print("  spacing of long steps (steps between them, count):", [(int(v), int(n)) for n, v in top])
mstart = [m[0] for m in ms]
i = int(np.argsort(w)[len(w) // 2])
a, b = p1[i], p1[i + 1]
starts = [k[0] for k in ks]
j0, j1 = bisect.bisect_left(starts, a), bisect.bisect_left(starts, b)
mol = ("gatherKernel", "scatterKernel", "asyncJoinKernel")
forces, cur = [], None
for s, e, n, st in ks[j0:j1]:
    if n == "gatherKernel":
        cur = {"start": s, "end": e, "busy": 0.0, "n": 0, "streams": set()}
        forces.append(cur)
    if cur is not None and n not in ("computeNonbonded", "computeBondedForces", "gridSpreadCharge", "gridInterpolateForce",
                                     "reciprocalConvolution") and not n.startswith("regular_fft"):
        cur["end"] = max(cur["end"], e)
        cur["busy"] += (e - s) / 1000.0
        cur["n"] += 1
        cur["streams"].add(st)
    if n in ("scatterKernel",):
        cur = None
m0, m1 = bisect.bisect_left(mstart, a), bisect.bisect_left(mstart, b)
print(f"  median step ({w[i]:.1f} us): {len(forces)} MOLINK chains; memsets {[(round((m[1]-m[0])/1000, 1), m[3]) for m in ms[m0:m1]]}")
for k, f in enumerate(forces):
    print(f"    force {k}: {f['n']} kernels, span {(f['end'] - f['start']) / 1000:.1f} us (from {(f['start'] - a) / 1000:.1f}), "
          f"kernel time {f['busy']:.1f} us, streams {sorted(f['streams'])}")
