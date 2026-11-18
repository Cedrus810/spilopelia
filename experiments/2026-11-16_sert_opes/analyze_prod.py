"""Leu434 dF(trans - g-) of our MOLINK production vs OuterUS round 1 (TorchForce), same analysis function for both:
OuterUS experiments/2026-11-08_opes/opes_row.analyze (imported read-only; nothing is written into OuterUS).
Quantity: dF(B - A) with A = g- (dleu < 0.355 nm), B = trans (> 0.355), hysteresis 0.345 / 0.365 for transitions
(OuterUS analyze_opes.py round-1 settings); (1) final-bias reweighting w = exp(V/kT), first 20 % dropped, + 4 blocks;
(2) bias-based F = -V / (1 - 1/gamma). F(nw) curves on 2-wide bins from -2 to 30. -> analyze_prod.json
    python analyze_prod.py [H] [L]      (default: the starts whose production has finished)
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUTERUS = Path("/home/ruigengji/OuterUS/experiments/2026-11-08_opes")
sys.path.insert(0, str(OUTERUS))
from opes_row import analyze  # noqa: E402

LO, SPLIT, HI = 0.345, 0.355, 0.365
EDGES = np.arange(-2.0, 30.0 + 1e-9, 2.0)
starts = sys.argv[1:] or ["H"]
rep = {}
for s in starts:
    ours = HERE / "prod_fulda" / f"molink_{s}"
    if (HERE / "prod_fulda" / f"molink_{s}_local").exists():   # L finished on fulda local disk after the NFS failure
        ours = HERE / "prod_fulda" / f"molink_{s}_local"
    for leg, rd in (("molink (ours)", ours), ("torch (OuterUS r1)", OUTERUS / "runs" / s)):
        o = analyze(rd, "dleu", LO, SPLIT, HI, "nw", EDGES)
        rep[f"{s} {leg}"] = o
        blk = " / ".join("NA" if v is None else f"{v:+.2f}" for v in o["dF_reweight_blocks"])
        print(f"== {s} {leg}: {o['ns']:.1f} ns, {o['kernels']} kernels, transitions {o['transitions']}, "
              f"biased frac trans {o['frac_B_biased']:.2f}")
        print(f"   dF(trans - g-) reweight {o['dF_reweight_kept']:+.2f} kT (4 blocks: {blk}); bias-based {o['dF_bias']:+.2f} kT")
        print("   F(nw) reweight: " + "  ".join(f"{e:.0f}:{v}" for e, v in zip(o["cv2_bin_left"], o["F_cv2_reweight"])
                                                 if v is not None))
(HERE / "analyze_prod.json").write_text(json.dumps(rep, indent=1))
