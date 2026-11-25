"""Read-only: per-step timeline of a median-length steady step (steps split at integrateLangevinMiddlePart1, 300 skipped).
Usage: python timeline.py <prof.sqlite> [--rank k]  (k-th step around the median, default 0)."""
import bisect, sqlite3, sys
import numpy as np
c = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
names = dict(c.execute("select id, value from StringIds"))
ks = [(s, e, names[n], st) for s, e, n, st in
      c.execute("select start, end, shortName, streamId from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
p1 = [s for s, e, n, st in ks if n == "integrateLangevinMiddlePart1"][300:]
w = np.diff(p1)
order = np.argsort(w)
i = order[len(order) // 2]
a, b = p1[i], p1[i + 1]
starts = [k[0] for k in ks]
j0, j1 = bisect.bisect_left(starts, a), bisect.bisect_left(starts, b)
print(f"step {i}: wall {(b - a) / 1000:.1f} us (median {np.median(w) / 1000:.1f})")
for s, e, n, st in ks[j0:j1]:
    print(f"{(s - a) / 1000:7.1f} {(e - a) / 1000:7.1f} {(e - s) / 1000:6.1f}  s{st:<3} {n[:60]}")
