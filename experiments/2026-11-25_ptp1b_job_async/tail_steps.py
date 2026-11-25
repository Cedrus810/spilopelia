"""Read-only: steps longer than 1 ms in a job nsys sqlite (first 1,000 steps skipped): count, spacing, mean length,
contribution per step, and whether they hold torch kernels (names without the OpenMM / MOLINK ones).
    python tail_steps.py prof.sqlite"""
import bisect
import sqlite3
import sys

import numpy as np

c = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
names = dict(c.execute("select id, value from StringIds"))
ks = [(s, names[n]) for s, n in c.execute("select start, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
p1 = [s for s, n in ks if n == "integrateLangevinMiddlePart1"][1000:]
w = np.diff(p1) / 1000.0
med = float(np.median(w))
t = np.where(w > 1000)[0]
starts = [k[0] for k in ks]
torch_like = 0
for i in t:
    j0, j1 = bisect.bisect_left(starts, p1[i]), bisect.bisect_left(starts, p1[i + 1])
    if any(n.startswith(("fused_", "reduce_kernel", "gemm", "elementwise_kernel", "vectorized_elementwise")) for _, n in ks[j0:j1]):
        torch_like += 1
sp = np.diff(t)
print(f"steps > 1 ms: {len(t)} of {len(w)}; mean {w[t].mean() if len(t) else 0:.0f} us; contribute "
      f"{(w[t] - med).sum() / len(w):.1f} us/step; spacing (median) {np.median(sp) if len(sp) else 0:.0f}; "
      f"with torch kernels: {torch_like}")
