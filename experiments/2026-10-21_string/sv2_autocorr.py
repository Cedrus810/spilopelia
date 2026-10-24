"""S-V2 diagnostic: are the 4 blocks of the plateau average (iterations >= FIRST) independent? Integrated
autocorrelation time tau (iterations; Sokal window c = 5) of each image's per-iteration normal offset from the W_kappa
reference, and the SE from tau (std * sqrt(2 tau / n)) next to the 4-block SE. Run: PYTHONPATH=src python
experiments/2026-10-21_string/sv2_autocorr.py [FIRST]"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sv2_analyze as A
HERE = os.path.dirname(os.path.abspath(__file__))
first = int(sys.argv[1]) if len(sys.argv) > 1 else 75
recs = [json.loads(l) for l in open(os.path.join(HERE, "sv2_run", "sidecar", "string.jsonl"))]
zr = np.array(json.load(open(os.path.join(HERE, "sv2_reference_k2000_n16.json")))["string"])
dn = np.array([A._offsets(np.array(r["z"]), zr)[0] for r in recs if r["iteration"] >= first])   # (iters, images)
n = len(dn)
def tau_int(x):
    x = x - x.mean()
    f = np.fft.rfft(x, 2 * len(x))
    acf = np.fft.irfft(f * np.conj(f))[:len(x)]
    acf /= acf[0]
    t = 0.5
    for m in range(1, len(x)):
        t += acf[m]
        if m >= 5 * t:
            break
    return t
_, se4, _ = A._blocks(dn, 4)
print(f"iterations {first}-{recs[-1]['iteration']} (n = {n})")
print(f"  {'img':>3} {'mean nm':>9} {'std nm':>8} {'tau it':>7} {'SE(tau)':>8} {'SE(4 blk)':>9} {'z(tau)':>7}")
zs = []
for i in range(dn.shape[1]):
    t = tau_int(dn[:, i]); se = dn[:, i].std(ddof=1) * np.sqrt(2 * t / n); m = dn[:, i].mean()
    zs.append(m / se)
    print(f"  {i:3d} {m:9.5f} {dn[:, i].std(ddof=1):8.5f} {t:7.1f} {se:8.5f} {se4[i]:9.5f} {m / se:7.2f}")
zs = np.array(zs)
print(f"  rms z(tau) {np.sqrt((zs ** 2).mean()):.2f}, max |z(tau)| {np.abs(zs).max():.2f}; n / (2 tau) independent samples "
      f"per image: median {np.median([n / (2 * tau_int(dn[:, i])) for i in range(dn.shape[1])]):.1f}")
