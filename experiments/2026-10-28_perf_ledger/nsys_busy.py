"""GPU busy time (union of kernel + memcpy intervals) vs wall time per NVTX range of an nsys sqlite export; plus
the host time spent in synchronizing CUDA API calls and their count, per step. Usage: python nsys_busy.py DB STEPS"""
import sqlite3, sys
db, steps = sys.argv[1], int(sys.argv[2])
con = sqlite3.connect(db)
names = dict(con.execute("SELECT id, value FROM StringIds"))
rngs = con.execute("SELECT text, start, end FROM NVTX_EVENTS WHERE text IS NOT NULL AND end IS NOT NULL").fetchall()
for text, t0, t1 in rngs:
    iv = con.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start >= ? AND end <= ? "
                     "UNION ALL SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start >= ? AND end <= ? "
                     "ORDER BY 1", (t0, t1, t0, t1)).fetchall()
    busy, cur_s, cur_e = 0, None, None
    for s, e in iv:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        busy += cur_e - cur_s
    wall = t1 - t0
    sync = con.execute("SELECT nameId, count(*), sum(end-start) FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE start >= ? AND "
                       "end <= ? GROUP BY nameId", (t0, t1)).fetchall()
    syncs = [(names[n], c, d) for n, c, d in sync if "ynchronize" in names[n]]
    print(f"{text:14s} wall {wall / steps / 1e3:7.1f} us/step  GPU busy {busy / steps / 1e3:7.1f} us/step  "
          f"GPU idle {(wall - busy) / steps / 1e3:7.1f} us/step ({100 * (wall - busy) / wall:4.1f} %)  "
          f"sync calls/step: " + ", ".join(f"{n} {c / steps:.0f} ({d / steps / 1e3:.0f} us)" for n, c, d in syncs))
