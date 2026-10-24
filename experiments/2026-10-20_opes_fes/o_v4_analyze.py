"""O-V4 analysis (PLAN.md): OPES_METAD FES of each replica vs the exact F(x) of DoubleWell2D(barrier=20); same
bins, region, constant alignment, SE / z statistics and power check as V6 (experiments/2026-10-19_wtmetad_fes/
v6_analyze.py, imported).

The Sidecar state at any step is rebuilt by replaying samples.jsonl through OPESMethod (bitwise equal to the Sidecar,
O-V3). For colvar row t (step s_t) the bias acting at R_t contains the kernels deposited at steps b < s_t (D1).
E2  (main): w_t = exp(beta V_t(x_t)) with V_t the table the MD applied (natural cubic spline through V at the grid
     nodes, x clamped to the grid as PathBMetaD does); F2 = -kT ln(weighted histogram), samples after DISCARD_PS,
     compared with the bin-averaged exact F.
E2' : the same with V_t from the direct kernel sum (PLUMED's V). E2 - E2' = the effect of the table on the FES.
E1  : F1 = -V / (1 - 1/gamma) from the direct sum at 2, 4, 8 ns, vs the exact F at bin centres. V >= -BARRIER, so F1
     saturates near F ~ BARRIER gamma/(gamma-1) and is biased where epsilon matters; reported only.
No pass / fail line (global rule §8).
Run: PYTHONPATH=src python experiments/2026-10-20_opes_fes/o_v4_analyze.py [runs dir] -> analysis.json in that dir's parent
Self-check: the replayed final state must equal the Sidecar state in state.json bit for bit (else ValueError).
"""
import json
import os
import sys

import numpy as np
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "2026-10-19_wtmetad_fes"))
sys.path.insert(0, HERE)
import v6_analyze as V6  # noqa: E402
from o_v4_run import PACE, config  # noqa: E402
from om_sampling.models import DoubleWell2D  # noqa: E402
from om_sampling.sidecar.methods.opes import OPESMethod  # noqa: E402

KT, BETA = V6.KT, V6.BETA
DISCARD_PS = float(os.environ.get("OV4_DISCARD_PS", 1000.0))  # override only to try the script on short runs
E1_TIMES_PS = (2000.0, 4000.0, 8000.0)


def replica(d):
    cfg = config()
    m = OPESMethod(cfg, {})
    rows = np.loadtxt(os.path.join(d, "colvar.dat"), comments="#", ndmin=2)
    samples = [json.loads(l) for l in open(os.path.join(d, "sidecar", "samples.jsonl"))]
    samples = [s for s in samples if not s.get("missing")]
    if [s["step"] for s in samples] != [int(r) for r in rows[:, 0]]:
        raise ValueError(f"{d}: samples.jsonl and colvar.dat steps differ")
    nodes = m.grid.axes[0]
    lo, hi = float(m.grid.min[0]), float(m.grid.max_domain[0])
    spl = CubicSpline(nodes, m.grid_values(), bc_type="natural")
    t_ps, x = rows[:, 1], rows[:, -1]
    v_tab, v_dir = np.empty(len(x)), np.empty(len(x))
    e1 = {}
    for i, s in enumerate(samples):
        v_tab[i] = float(spl(min(max(x[i], lo), hi)))
        v_dir[i] = m.bias_and_derivatives([m.grid.bring_back(0, float(x[i]))])[0]
        for tt in E1_TIMES_PS:
            if tt not in e1 and t_ps[i] >= tt:
                e1[tt] = np.array([-m.bias_and_derivatives([float(c)])[0] / m.prefactor for c in V6.CENTERS])
        if s["step"] % PACE == 0:
            m.on_sample(dict(s, update=True, initial=s["step"] == 0))
            if s["step"] != 0:
                spl = CubicSpline(nodes, m.grid_values(), bc_type="natural")
    st = json.load(open(os.path.join(d, "state.json")))
    if st["step"] == int(rows[-1, 0]):  # self-check: the replay must reproduce the Sidecar's checkpointed state
        ref = st["sidecar"]["state"]["lanes"]["method"]["method"]
        if ref["kernels"] != m.kernels or ref["zed"] != m.zed or ref["counter"] != m.counter:
            raise ValueError(f"{d}: replayed OPES state differs from the Sidecar's state.json")
    keep = t_ps >= DISCARD_PS
    out = {"e1": e1, "t_end_ps": float(t_ps[-1]), "n_kernels": len(m.kernels), "deposited": m.counter - 1,
           "max_abs_vtab_minus_vdir": float(np.abs(v_tab - v_dir).max())}
    for key, v in (("e2", v_tab), ("e2p", v_dir)):
        b = BETA * v[keep]
        w = np.exp(b - b.max())
        hist, _ = np.histogram(x[keep], bins=V6.BINS, weights=w)
        with np.errstate(divide="ignore"):
            out[key] = -KT * np.log(hist)
    return out


def main():
    runs = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs")
    dirs = sorted((os.path.join(runs, d) for d in os.listdir(runs)
                   if d.startswith("r") and os.path.isdir(os.path.join(runs, d))), key=lambda p: int(p.split("r")[-1]))
    reps = [replica(d) for d in dirs]
    model = DoubleWell2D(barrier=V6.BARRIER)
    exact = model.exact_fes_x(V6.CENTERS)
    region = exact <= V6.UMAX
    fine = np.linspace(0, 1, 201)
    exact_bin = np.array([-KT * np.log(np.mean(np.exp(-BETA * model.exact_fes_x(a + fine * (b - a)))))
                          for a, b in zip(V6.BINS[:-1], V6.BINS[1:])])
    out = {"replicas": len(reps), "t_end_ps": [r["t_end_ps"] for r in reps],
           "kernels_after_compression": [r["n_kernels"] for r in reps], "deposited": [r["deposited"] for r in reps],
           "max_abs_vtab_minus_vdir_at_samples_kJmol": max(r["max_abs_vtab_minus_vdir"] for r in reps),
           "region": [float(V6.CENTERS[region].min()), float(V6.CENTERS[region].max())], "UMAX_kJmol": V6.UMAX}
    if len(reps) > 1:
        e2, e2p = np.array([r["e2"] for r in reps]), np.array([r["e2p"] for r in reps])
        out["E2_table_reweight"] = V6.compare(e2, exact_bin, region)
        out["E2p_direct_reweight"] = V6.compare(e2p, exact_bin, region)
        d = (e2 - e2p)[:, region]
        d = d - d.mean(axis=1, keepdims=True)
        ok = np.all(np.isfinite(d), axis=0)
        out["E2_minus_E2p_mean_max_abs_kJmol"] = float(np.abs(d[:, ok].mean(axis=0)).max())
        out["E2_minus_E2p_se_median_kJmol"] = float(np.median(d[:, ok].std(axis=0, ddof=1) / np.sqrt(len(d))))
        for tt in E1_TIMES_PS:
            if all(tt in r["e1"] for r in reps):
                out[f"E1_bias_{int(tt)}ps"] = V6.compare(np.array([r["e1"][tt] for r in reps]), exact, region)
        wrong = DoubleWell2D(barrier=V6.BARRIER - 1.0).exact_fes_x(V6.CENTERS)
        dd = (wrong - exact)[region]
        out["power_barrier_19_vs_20_max_abs_kJmol"] = float(np.max(np.abs(dd - dd.mean())))
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(runs)), "analysis.json"), "w"), indent=1)
    for k, v in out.items():
        if isinstance(v, dict):
            print(f"{k}: points {v['points']}, RMSE {v['rmse_kJmol']:.3f}, max |dev| {v['max_abs_dev_kJmol']:.3f} kJ/mol, "
                  f"median SE {v['median_se_kJmol']:.3f}, max |z| {v['max_abs_z']:.2f} (x {v['x_of_max_abs_z']:+.2f}), "
                  f"rms z {v['rms_z']:.2f}; max |dev| at x {v['x_of_max_abs_dev']:+.2f}")
        elif isinstance(v, list) and len(v) > 4:
            print(f"{k}: {min(v)}..{max(v)}")
        else:
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
