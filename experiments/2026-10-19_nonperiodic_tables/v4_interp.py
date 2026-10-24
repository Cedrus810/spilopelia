"""V4 (docs/design_nonperiodic_tables.md §6): between grid nodes, how far are the MD's OpenMM table (natural cubic
spline through the node values, clamped argument) and PLUMED's grid spline (Hermite with stored derivatives) from the
exact truncated-kernel sum, in interior cells vs the two cells at each grid edge; and with INTERVAL, MD vs PLUMED in
the cell next to a limit. A quantified, stated difference (v0.3 §7.2), not a pass/fail.

Hills: 1D non-periodic grid [-1, 1], 80 bins (dx 0.025), sigma 0.05, WT (biasfactor 8, 300 K), 300 centres from a
reflected random walk that visits the edges. OpenMM: Continuous1DFunction on Reference (double) through the runtime's
CustomCVForce expression (S1 showed it equals scipy's natural spline to 1e-15).
Run: PYTHONPATH=src python experiments/2026-10-19_nonperiodic_tables/v4_interp.py  (writes v4.log next to it)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import openmm as mm

from om_sampling.sidecar.methods.metad import DP2CUTOFF, STRETCH_A, STRETCH_B, MetaDMethod
from om_sampling.spec import config_from_dict

OUT = Path(__file__).resolve().parent
GMIN, GMAX, NBIN, SIG = -1.0, 1.0, 80, 0.05


def cfg(interval=None):
    b = {"name": "mtd", "kind": "metad", "cvs": ["x"], "sigma": [SIG], "height": 1.0, "pace": 50, "biasfactor": 8.0,
         "temperature": 300.0, "grid_min": [GMIN], "grid_max": [GMAX], "grid_bin": [NBIN]}
    if interval:
        b["interval"] = list(interval)
    return config_from_dict({"cvs": [{"name": "x", "kind": "distance", "atoms": [0, 1]}], "biases": [b]})


def walk(n, seed=3):
    rng = np.random.default_rng(seed)
    x, out = 0.0, []
    for _ in range(n):
        x += rng.normal(0, 0.15)
        x = 2 * GMIN - x if x < GMIN else (2 * GMAX - x if x > GMAX else x)
        out.append(min(max(x, GMIN), GMAX))
    return out


def openmm_table(vals, lo, hi):
    system = mm.System()
    system.addParticle(1.0)
    ext = mm.CustomExternalForce("x")
    ext.addParticle(0, [])
    cv = mm.CustomCVForce(f"tab(min(max(s, {lo!r}), {hi!r}))")
    cv.addCollectiveVariable("s", ext)
    cv.addTabulatedFunction("tab", mm.Continuous1DFunction(vals, GMIN, GMAX, False))
    system.addForce(cv)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))

    def ev(x):
        ctx.setPositions([mm.Vec3(x, 0, 0)])
        st = ctx.getState(getEnergy=True, getForces=True)
        return st.getPotentialEnergy()._value, -st.getForces()[0][0]._value
    return ev


def exact(hills, x, interval=None):
    xe = x if interval is None else min(max(x, interval[0]), interval[1])
    v = g = 0.0
    for _, _, c, h, _w in hills:
        dp = (xe - c[0]) / SIG
        dp2 = 0.5 * dp * dp
        if dp2 < DP2CUTOFF:
            e = h * np.exp(-dp2)
            v += STRETCH_A * e + h * STRETCH_B
            g -= STRETCH_A * e * dp / SIG
    if interval is not None and not interval[0] <= x <= interval[1]:
        g = 0.0
    return v, g


def stats(errs):
    a = np.abs(np.array(errs))
    return {"max": float(a.max()), "rms": float(np.sqrt((a ** 2).mean())), "n": int(a.size)}


def main():
    out = {}
    rng = np.random.default_rng(7)
    dx = (GMAX - GMIN) / NBIN
    for tag, iv in (("no_interval", None), ("interval_-0.6_0.5", (-0.6, 0.5))):
        m = MetaDMethod(cfg(iv), {})
        for k, x in enumerate(walk(300)):
            m.on_sample({"step": 50 * k, "sim_time_ps": 0.0, "cv": [x], "update": True, "initial": k == 0})
        vals = m.grid.table_values()
        m8 = 8 * math.ulp(max(abs(GMIN), abs(GMAX)))      # the runtime's clamp at a table end (PathBMetaD)
        lo, hi = (float(iv[0]), float(iv[1])) if iv else (GMIN + m8, GMAX - m8)
        ev = openmm_table(vals, lo, hi)
        xs = rng.uniform(GMIN, GMAX, 4000)
        edge = (xs - GMIN < 2 * dx) | (GMAX - xs < 2 * dx)
        res = {"V_omm": {"interior": [], "edge": []}, "V_plumed": {"interior": [], "edge": []},
               "dV_omm": {"interior": [], "edge": []}, "dV_plumed": {"interior": [], "edge": []}}
        near = {"V_omm_minus_plumed": [], "dV_omm_minus_plumed": []}
        for x, is_edge in zip(xs, edge):
            ve, ge = exact(m.hills, x, iv)
            vo, go = ev(x)
            vp, gp = m.grid.get_value_and_derivatives([x])
            key = "edge" if is_edge else "interior"
            res["V_omm"][key].append(vo - ve)
            res["V_plumed"][key].append(vp - ve)
            res["dV_omm"][key].append(go - ge)
            res["dV_plumed"][key].append(gp[0] - ge)
            if iv and ((iv[0] - dx < x < iv[0]) or (iv[1] < x < iv[1] + dx)):
                near["V_omm_minus_plumed"].append(vo - vp)
                near["dV_omm_minus_plumed"].append(go - gp[0])
        out[tag] = {k: {kk: stats(vv) for kk, vv in v.items() if vv} for k, v in res.items()}
        out[tag]["n_hills"] = len(m.hills)
        out[tag]["max_abs_V"] = float(np.abs(m.grid.value).max())
        out[tag]["max_abs_dV"] = float(np.abs(m.grid.der).max())
        if iv:
            out[tag]["cell_next_to_limit"] = {k: stats(v) for k, v in near.items()}
    text = json.dumps(out, indent=1)
    print(text)
    (OUT / "v4.log").write_text(text + "\n")


if __name__ == "__main__":
    sys.exit(main())
