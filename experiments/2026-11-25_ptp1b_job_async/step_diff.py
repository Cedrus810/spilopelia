"""Read-only: kernels / memsets / memcpys of a typical long step vs the median step (job nsys sqlite).
    python step_diff.py prof.sqlite [min_extra_us]  -> long step = the median-length step among steps > median + X"""
import bisect
import collections
import sqlite3
import sys

import numpy as np

c = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
X = float(sys.argv[2]) if len(sys.argv) > 2 else 50.0
names = dict(c.execute("select id, value from StringIds"))
ks = [(s, e, names[n], st) for s, e, n, st in
      c.execute("select start, end, shortName, streamId from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
other = []
for tab, kind in (("CUPTI_ACTIVITY_KIND_MEMSET", "memset"), ("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy")):
    other += [(s, e, f"{kind}:{b}", st) for s, e, st, b in c.execute(f"select start, end, streamId, bytes from {tab}")]
sync = [(s, e, "sync", 0) for s, e in c.execute("select start, end from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION")]
p1 = [s for s, e, n, st in ks if n == "integrateLangevinMiddlePart1"][1000:]
w = np.diff(p1) / 1000.0
med = np.median(w)
idx_long = np.where(w > med + X)[0]
il = int(idx_long[np.argsort(w[idx_long])[len(idx_long) // 2]])
im = int(np.argsort(w)[len(w) // 2])
starts = [k[0] for k in ks]


def content(i):
    a, b = p1[i], p1[i + 1]
    j0, j1 = bisect.bisect_left(starts, a), bisect.bisect_left(starts, b)
    cnt = collections.Counter(k[2] for k in ks[j0:j1])
    dur = collections.defaultdict(float)
    for k in ks[j0:j1]:
        dur[k[2]] += (k[1] - k[0]) / 1000
    oth = [(round((o[0] - a) / 1000, 1), round((o[1] - o[0]) / 1000, 1), o[2], o[3]) for o in other if a <= o[0] < b]
    return a, b, cnt, dur, oth


a, b, cl, dl, ol = content(il)
_, _, cm, dm, om = content(im)
print(f"median step {w[im]:.1f} us, long step {w[il]:.1f} us (of {len(idx_long)} steps > median + {X:.0f})")
for n in sorted(set(cl) | set(cm), key=lambda n: -(dl.get(n, 0) - dm.get(n, 0))):
    if cl[n] != cm[n] or abs(dl.get(n, 0) - dm.get(n, 0)) > 3:
        print(f"  {n:40s} long: {cl[n]} x, {dl.get(n, 0):7.1f} us | median: {cm[n]} x, {dm.get(n, 0):7.1f} us")
print("  long step memsets / memcpys:", ol[:12])
print("  median step memsets / memcpys:", om[:12])
# biggest idle gap in the long step
ev = sorted([(k[0], k[1]) for k in ks if a <= k[0] < b] + [(o[0], o[1]) for o in other if a <= o[0] < b])
gap, at, end = 0, None, a
for s, e in ev:
    if s - end > gap:
        gap, at = s - end, end
    end = max(end, e)
print(f"  largest GPU idle gap in the long step: {gap / 1000:.1f} us at {(at - a) / 1000 if at else 0:.1f} us")
