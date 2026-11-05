"""Offline: RESULT with a MetaD-size (101x101) and the OPES (211x111) table, old JSON codec vs frames.
Round trip must give the identical Python list; host wall time, median of 30."""
import json, sys, time
import numpy as np
sys.path.insert(0, "src")
from om_sampling.transport import protocol as P
rng = np.random.default_rng(1)
for n in (101 * 101, 211 * 111):
    tab = (rng.random(n) * 50).tolist()
    m = P.make(P.RESULT, "r", 0, 123, step=500, sample_seq=2, update_id=3, parameters={"mtd": tab}, summary=None, incarnation=1)
    old_e, old_d, new_e, new_d = [], [], [], []
    for _ in range(30):
        t = time.perf_counter(); b = json.dumps(m, allow_nan=False).encode(); old_e.append(time.perf_counter() - t)
        t = time.perf_counter(); json.loads(b.decode()); old_d.append(time.perf_counter() - t)
        t = time.perf_counter(); f = P.encode(m); new_e.append(time.perf_counter() - t)
        t = time.perf_counter(); back = P.decode(f); new_d.append(time.perf_counter() - t)
    assert back == m and back["parameters"]["mtd"] == tab and all(type(x) is float for x in back["parameters"]["mtd"])
    med = lambda x: 1e3 * float(np.median(x))
    print(f"{n} points: JSON encode {med(old_e):.2f} decode {med(old_d):.2f} ms ({len(b)} B) | frames encode "
          f"{med(new_e):.2f} decode {med(new_d):.2f} ms ({sum(map(len, f))} B, {len(f)} frames); round trip identical")
# NaN still refused; plain single-frame JSON still decodes
try:
    P.encode(dict(m, parameters={"mtd": [1.0, float("nan")]})); print("NaN NOT refused")
except ValueError as e:
    print("NaN refused:", e)
print("single frame:", P.decode(json.dumps(m).encode()) == m)
