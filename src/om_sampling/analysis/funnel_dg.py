"""Standard binding free energy from a free-energy profile along a funnel axis (Limongelli, Bonomi & Parrinello,
PNAS 110, 6358 (2013), eqs. 2-3); 2026-12-16, TODOLIST 1215 H67. No OpenMM, no torch.

    PYTHONPATH=src python -m om_sampling.analysis.funnel_dg FES.json --site=lo,hi --unbound=lo,hi --rcyl R \
        [--temperature 300] [--c0 0.60221]

FES.json: a 1-D profile W(z) along the funnel axis z (nm) from this package's analyses: {"bins", "F"} (umbrella /
remd / hrex / gamd) or {"fes": {"bins", "F_mean"}} (opes_dg --fes); kJ/mol, null bins skipped. With the funnel's
cylinder radius R_cyl (nm; spec/bias.py funnel r_cyl) and W_ub = the mean of W over --unbound (the flat region where
the ligand is in the cylinder, outside the site):
    K_b = pi R_cyl^2 * integral_site exp(-(W(z) - W_ub) / kT) dz        (nm^3; trapezoid over the bin centres)
    dG0 = -kT ln(C0 K_b),  C0 = 1 mol/L = 0.60221 nm^-3.
The cylinder's lateral restraint must be the only one acting in the unbound region (as in the funnel construction).
Output JSON: K_b, dG0, W_ub, the bins used. No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np

KB = 0.0083144626
C0_NM3 = 0.60221


def funnel_dg(z, W, site, unbound, rcyl, kt, c0=C0_NM3) -> dict:
    z, W = np.asarray(z, dtype=np.float64), np.asarray(W, dtype=np.float64)
    ok = np.isfinite(W)
    ub = ok & (z >= unbound[0]) & (z <= unbound[1])
    st = ok & (z >= site[0]) & (z <= site[1])
    if ub.sum() < 1 or st.sum() < 2:
        raise ValueError(f"funnel_dg: {int(ub.sum())} unbound / {int(st.sum())} site bins with finite W (need >= 1 / 2)")
    w_ub = float(W[ub].mean())
    zz, ww = z[st], W[st]
    f = np.exp(-(ww - w_ub) / kt)
    integral = float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(zz)))
    kb = math.pi * rcyl ** 2 * integral
    return {"K_b_nm3": kb, "dG0_kJmol": -kt * math.log(c0 * kb), "W_unbound": w_ub, "site_bins": int(st.sum()),
            "unbound_bins": int(ub.sum()), "rcyl_nm": rcyl, "kT": kt, "c0_nm-3": c0}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("fes")
    ap.add_argument("--site", required=True)
    ap.add_argument("--unbound", required=True)
    ap.add_argument("--rcyl", type=float, required=True)
    ap.add_argument("--temperature", type=float, default=300.0)
    ap.add_argument("--c0", type=float, default=C0_NM3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    d = json.load(open(a.fes))
    if "fes" in d and isinstance(d["fes"], dict):
        z, F = d["fes"]["bins"], d["fes"]["F_mean"]
    else:
        z, F = d["bins"], d["F"]
    W = [np.nan if v is None else v for v in F]
    rng = lambda t: tuple(float(v) for v in t.split(","))                    # noqa: E731
    res = funnel_dg(z, W, rng(a.site), rng(a.unbound), a.rcyl, KB * a.temperature, a.c0)
    txt = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
