"""Two-state ΔG of OPES runs by final-bias reweighting (docs/design_ptp1b_base.md §4, TODOLIST 1120-05).

    PYTHONPATH=src:/path/to/molink python -m om_sampling.analysis.opes_dg RUN_DIR [RUN_DIR ...] \
        --state "closed:wpd=0.6,0.9" --state "open:wpd=1.1,1.6" [--discard 0.2] [--blocks 4] \
        [--ns-per-day X] [--points 10] [--out dg.json]

Per run directory (the output directory of one api.Job / SidecarRunner walker):
  * config.resolved.yaml  -> the bias (kind opes_metad or opes_explore) and its CVs; with Sidecar method composite
                             (docs/design_multibias.md §2) every component, all of them OPES (V = sum of the
                             components' final V_k on their own CVs; MetaD components are refused: final-bias
                             reweighting of MetaD needs c(t), not done);
  * state.json            -> the Sidecar's method state at the last checkpoint (sidecar.state.lanes.method.method):
                             the final kernels, counters and Zed;
  * colvar.dat            -> the CV values at segment boundaries (FIELDS header; truncated on resume, so steps rise).
lowrank_opes (2026-12-22): V from the final density model, "kernels" = its components. Discard at least up to freeze_after: before it the
frames of the model, not only its weights, were still changing.
The final bias V(s) is the method's own definition (OPESMethod.bias_and_derivatives: kT * prefactor *
log(P(s)/Zed + epsilon), P the kernel sum / KDEnorm), evaluated here vectorised over all frames; weight
w_t = exp((V(s_t) + U(s_t))/kT) (the usual OPES final-bias reweighting, applied after discarding the transient), U = the
energy of the run's static biases (harmonic / upper_wall / lower_wall, e.g. walls next to the OPES bias; contract §2,
same formula as om_sampling.bias.reference.energy) on the colvar columns; a static bias with an update_schedule is
refused (time-dependent).

States: `--state NAME:cv=lo,hi[&cv2=lo,hi ...]`, a box in any colvar columns (closed intervals, intersection over the
listed CVs); exactly two states, ΔG = G_second - G_first = -kT ln(sum_{t in second} w_t / sum_{t in first} w_t)
(TODOLIST 1120-05 convention: pass the closed state first and the open state second for ΔG = G_open - G_closed).

Per run: ΔG on frames after the discarded fraction, block standard error (contiguous blocks, ΔG per block,
std(ddof=1)/sqrt(n_blocks over blocks where both states are visited)), n_eff = (sum w)^2 / sum w^2 (all kept frames
and per state), visits per state. Several runs (independent starts / seeds) are analysed separately and then averaged
(mean, std over runs, standard error); their frames are never pooled.

ΔG vs cost: for prefixes of each run (fractions 1/points ... 1 of its frames, the same discard fraction inside each
prefix, the same final bias), the mean ΔG over runs vs the summed simulated time and GPU-hours. GPU-hours come from
--ns-per-day, else from the run itself when it is one uninterrupted session (run.json has exactly one "start" record
and no "resume": wall time = state.json "written" - that start time, so it includes start-up); otherwise null.
The prefix curve reweights with the FINAL bias, so it shows how the sampling converges under that bias, not what an
estimate made at that time would have given (that needs the bias at each time; not done, design B4).

Output: JSON (stdout, or --out). No conclusions are written; ΔG and errors are in kJ/mol, kT from the bias temperature.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

SUPPORTED = ("opes", "opes_explore", "composite", "opes_kernels", "lowrank_opes")
CHUNK = 1 << 22            # frames x kernels per numpy block (~100 MB of float64 temporaries)


# --------------------------------------------------------------------------------------------- reading a run

def read_colvar(path: str):
    """(names, data[n_frames, n_fields]) of a colvar.dat (#! FIELDS header)."""
    names = None
    with open(path) as fh:
        for line in fh:
            if line.startswith("#! FIELDS"):
                names = line.split()[2:]
                break
    if names is None:
        raise ValueError(f"{path}: no '#! FIELDS' header")
    data = np.loadtxt(path, comments="#", ndmin=2)
    if data.shape[0] and data.shape[1] != len(names):
        raise ValueError(f"{path}: {data.shape[1]} columns, header names {len(names)}")
    return names, data.reshape(-1, len(names))


def load_method(run_dir: str):
    """(list of OPES method objects loaded with the final state - one, or the components of a composite run -, the
    config, state.json dict)."""
    from ..sidecar.methods import make_method
    from ..spec.config import load_config
    cfg = load_config(os.path.join(run_dir, "config.resolved.yaml"))
    # 2026-11-27 (C2 / C3): the tables and kernel arrays of a newer state.json live in tables_<step>.npz; molink's reader
    # puts them back (an older state.json is returned as is)
    from molink.runtime.sidecar_runner import read_checkpoint_state
    st = read_checkpoint_state(os.path.join(run_dir, "state.json"))
    if "sidecar" not in st:
        raise ValueError(f"{run_dir}/state.json: no Sidecar block (not a Sidecar run)")
    sc = st["sidecar"]["state"]
    name = sc["method_name"]
    if name not in SUPPORTED:
        raise ValueError(f"{run_dir}: method {name!r}; opes_dg reweights {SUPPORTED} only")
    m = make_method(name, cfg, {})
    m.load(sc["lanes"]["method"]["method"])
    if name != "composite":
        return [m], cfg, st
    from ..sidecar.methods.opes import OPESMethod
    comps = [m.comps[n] for n in m.names]
    bad = [n for n, c in zip(m.names, comps) if not isinstance(c, OPESMethod)]
    if bad:
        raise ValueError(f"{run_dir}: composite components {bad} are not OPES; opes_dg reweights OPES components only "
                         "(MetaD final-bias reweighting needs c(t), not done)")
    return comps, cfg, st


def final_bias(m, x: np.ndarray) -> np.ndarray:
    """V(x) of an OPESMethod / OPESExploreMethod for frames x[n, d] (its bias CVs, in m.bias.cvs order): the same
    kernel sum and cutoff as OPESMethod._kernel / prob_and_derivatives (PLUMED's periodic difference), vectorised."""
    if hasattr(m, "bias_values"):                      # opes_kernels (x = its bias CVs, before the projection), lowrank_opes
        return m.bias_values(np.asarray(x, dtype=np.float64).reshape(-1, len(m.bias.cvs)))
    x = np.asarray(x, dtype=np.float64).reshape(-1, m.d)
    n = len(x)
    p = np.zeros(n)
    if m.kernels:
        H = np.array([k[0] for k in m.kernels])
        C = np.array([k[1] for k in m.kernels])
        S = np.array([k[2] for k in m.kernels])
        step = max(1, CHUNK // max(1, len(H)))
        for a in range(0, n, step):
            xa = x[a:a + step]
            norm2 = np.zeros((len(xa), len(H)))
            for i in range(m.d):
                di = m.grid.difference(i, C[None, :, i], xa[:, i, None]) / S[None, :, i]
                norm2 += di * di
            val = np.where(norm2 < m.cutoff2, H[None, :] * (np.exp(-0.5 * norm2) - m.val_at_cutoff), 0.0)
            p[a:a + step] = val.sum(axis=1)
    return m.kbt * m.prefactor * np.log(p / m.kdenorm / m.zed + m.epsilon)


def static_energy(cfg, names, data: np.ndarray):
    """(U[n], names of the static biases): the static biases' energy per frame from the colvar columns (contract §2;
    om_sampling.bias.reference.energy vectorised). Refuses a static bias with an update_schedule."""
    from ..cv.reference import periodic_diff
    from ..spec.bias import STATIC_KINDS
    period = {c.name: c.period for c in cfg.cvs}
    u = np.zeros(len(data))
    used = []
    for b in cfg.biases:
        if b.kind == "kernel_table":                   # a fixed kernel table (bias/kernel_table.py)
            from ..bias.kernel_table import KernelTable
            if any(cv not in names for cv in b.cvs):
                raise ValueError(f"static bias {b.name}: CVs {list(b.cvs)} not all in colvar columns {names}")
            t = KernelTable.load(b.parameters["file"])
            t.check_bias(b, cfg.cvs)
            u += t.energy(data[:, [names.index(cv) for cv in b.cvs]])[0]
            used.append(b.name)
            continue
        if b.kind not in STATIC_KINDS:
            continue
        if b.update_schedule or b.kind == "abmd":
            raise ValueError(f"static bias {b.name} is time-dependent (update_schedule / abmd); opes_dg reweights "
                             "time-independent ones only")
        p = b.parameters
        if b.kind == "external":                       # spec/bias.py external: kappa * V(s), per frame
            from ..bias.reference import external_grid, external_value
            if any(cv not in names for cv in b.cvs):
                raise ValueError(f"static bias {b.name}: CVs {list(b.cvs)} not all in colvar columns {names}")
            g = external_grid(b, period)
            cols = [names.index(cv) for cv in b.cvs]
            u += p["kappa"] * np.array([external_value(g, row[cols]) for row in data])
            used.append(b.name)
            continue
        if b.kind == "funnel":                         # spec/bias.py funnel: cvs (z, r)
            if any(cv not in names for cv in b.cvs):
                raise ValueError(f"static bias {b.name}: CVs {list(b.cvs)} not all in colvar columns {names}")
            z, r = data[:, names.index(b.cvs[0])], data[:, names.index(b.cvs[1])]
            R = p["r_cyl"] + np.maximum(p["z_cc"] - z, 0.0) * math.tan(p["alpha"])
            u += np.where(r > R, 0.5 * p["kappa"] * (r - R) ** 2, 0.0)
            used.append(b.name)
            continue
        for i, cv in enumerate(b.cvs):
            if cv not in names:
                raise ValueError(f"static bias {b.name}: CV {cv!r} not in colvar columns {names}")
            d = periodic_diff(data[:, names.index(cv)], p["at"][i], period[cv])
            if b.kind == "harmonic":
                u += 0.5 * p["kappa"][i] * d * d
            elif b.kind == "linear":
                u += p["kappa"][i] * d
            elif b.kind == "flat_bottom":
                ex = np.maximum(np.abs(d) - p["width"][i], 0.0)
                u += 0.5 * p["kappa"][i] * ex * ex
            elif b.kind == "upper_wall":
                x = (d + p["offset"][i]) / p["eps"][i]
                u += np.where(x > 0, p["kappa"][i] * np.abs(x) ** p["exp"][i], 0.0)
            else:
                x = (d - p["offset"][i]) / p["eps"][i]
                u += np.where(x < 0, p["kappa"][i] * np.abs(x) ** p["exp"][i], 0.0)
        used.append(b.name)
    return u, used


def wall_rate(run_dir: str, st: dict):
    """Simulated steps per wall second of one uninterrupted session, or None (with the reason)."""
    p = os.path.join(run_dir, "run.json")
    if not os.path.exists(p):
        return None, "no run.json"
    recs = json.load(open(p)).get("records", [])
    if [r.get("event") for r in recs] != ["start"]:
        return None, f"run.json events {[r.get('event') for r in recs]} (not one uninterrupted session)"
    fmt = "%Y-%m-%d %H:%M:%S"
    wall = time.mktime(time.strptime(st["written"], fmt)) - time.mktime(time.strptime(recs[0]["time"], fmt))
    if wall <= 0:
        return None, f"wall time {wall} s"
    return (int(st["step"]) - int(st.get("start_step", 0))) / wall, None


# --------------------------------------------------------------------------------------------- estimators
def parse_state(text: str):
    """'NAME:cv=lo,hi&cv2=lo,hi' -> (NAME, [(cv, lo, hi), ...])."""
    if ":" not in text:
        raise ValueError(f"--state {text!r}: expected NAME:cv=lo,hi[&cv=lo,hi]")
    name, body = text.split(":", 1)
    box = []
    for part in body.split("&"):
        cv, rng = part.split("=")
        lo, hi = (float(v) for v in rng.split(","))
        if not lo < hi:
            raise ValueError(f"--state {text!r}: {cv} needs lo < hi")
        box.append((cv.strip(), lo, hi))
    return name.strip(), box


def in_state(names, data, box) -> np.ndarray:
    mask = np.ones(len(data), dtype=bool)
    for cv, lo, hi in box:
        if cv not in names:
            raise ValueError(f"state CV {cv!r} not in colvar columns {names}")
        c = data[:, names.index(cv)]
        mask &= (c >= lo) & (c <= hi)
    return mask


def _lse(v: np.ndarray) -> float:
    if len(v) == 0:
        return -math.inf
    mx = float(v.max())
    return mx + math.log(float(np.exp(v - mx).sum()))


def delta_g(logw: np.ndarray, a: np.ndarray, b: np.ndarray, kbt: float):
    """-kT ln(sum_B w / sum_A w), None when a state has no frame."""
    la, lb = _lse(logw[a]), _lse(logw[b])
    if not (math.isfinite(la) and math.isfinite(lb)):
        return None
    return -kbt * (lb - la)


def n_eff(logw: np.ndarray) -> float:
    if len(logw) == 0:
        return 0.0
    w = np.exp(logw - logw.max())
    return float(w.sum() ** 2 / (w * w).sum())


def analyse(logw, a, b, kbt, discard: float, blocks: int) -> dict:
    """One run's (or one prefix's) estimate on frames [floor(discard * n), n)."""
    n = len(logw)
    k0 = int(math.floor(discard * n))
    lw, aa, bb = logw[k0:], a[k0:], b[k0:]
    out = {"frames": n, "kept": len(lw), "dG": delta_g(lw, aa, bb, kbt), "visits": [int(aa.sum()), int(bb.sum())],
           "n_eff": n_eff(lw), "n_eff_states": [n_eff(lw[aa]), n_eff(lw[bb])]}
    if blocks > 1:
        edges = np.linspace(0, len(lw), blocks + 1).astype(int)
        per = [delta_g(lw[s:e], aa[s:e], bb[s:e], kbt) for s, e in zip(edges[:-1], edges[1:])]
        ok = [g for g in per if g is not None]
        out["blocks"] = per
        out["block_se"] = float(np.std(ok, ddof=1) / math.sqrt(len(ok))) if len(ok) > 1 else None
    return out


def _mean_spread(vals):
    ok = [v for v in vals if v is not None]
    if not ok:
        return None, None, None, len(ok)
    m = float(np.mean(ok))
    if len(ok) < 2:
        return m, None, None, 1
    s = float(np.std(ok, ddof=1))
    return m, s, s / math.sqrt(len(ok)), len(ok)


# --------------------------------------------------------------------------------------------- driver
def run(run_dirs, states, discard=0.2, blocks=4, ns_per_day=None, points=10, fes=None, fes2=None) -> dict:
    """fes (2026-12-15, TODOLIST 1215): None, or (cv, bins, (lo, hi) | None) -> per run F along cv on the kept frames
    (same weights as ΔG, umbrella.fes_1d: min 0, null where empty) and the mean over runs per bin (runs where the bin
    is finite); common bin edges over all runs."""
    if len(states) != 2:
        raise ValueError(f"exactly two --state, got {len(states)}")
    (na, box_a), (nb, box_b) = states
    runs, kbts = [], set()
    for d in run_dirs:
        comps, cfg, st = load_method(d)
        names, data = read_colvar(os.path.join(d, "colvar.dat"))
        v = np.zeros(len(data))
        for m in comps:   # composite: V = sum_k V_k(s_k) (docs/design_multibias.md §2)
            missing = [cv for cv in m.bias.cvs if cv not in names]
            if missing:
                raise ValueError(f"{d}: bias CVs {missing} not in colvar columns {names}")
            v += final_bias(m, data[:, [names.index(cv) for cv in m.bias.cvs]])
        if len({c.kbt for c in comps}) != 1:
            raise ValueError(f"{d}: components at different temperatures {[c.kbt for c in comps]}")
        m = comps[0]
        u, static = static_energy(cfg, names, data)
        logw = (v + u) / m.kbt
        a, b = in_state(names, data, box_a), in_state(names, data, box_b)
        if (a & b).any():
            raise ValueError(f"{d}: states {na} and {nb} overlap on {int((a & b).sum())} frames")
        kbts.add(m.kbt)
        t_ps = data[:, names.index("time_ps")]
        rate, why = wall_rate(d, st)
        res = {"run_dir": os.path.abspath(d), "method": st["sidecar"]["state"]["method_name"],
               "bias": "+".join(c.bias.name for c in comps),
               "bias_cvs": list(m.bias.cvs) if len(comps) == 1 else {c.bias.name: list(c.bias.cvs) for c in comps},
               "static_biases": static, "state_step": int(st["step"]),
               "sidecar_ckpt_step": int(st["sidecar"].get("ckpt_step", st["step"])),
               "kernels": (len(m.kernels) if hasattr(m, "kernels") else m.R) if len(comps) == 1 else {c.bias.name: len(c.kernels) for c in comps},
               "colvar_last_step": int(data[-1, names.index("step")]) if len(data) else None,
               "sim_ns": float(t_ps[-1] - t_ps[0]) / 1000.0 if len(t_ps) else 0.0,
               "steps_per_wall_s": rate, "wall_rate_note": why,
               **analyse(logw, a, b, m.kbt, discard, blocks)}
        if fes is not None and fes[0] not in names:
            raise ValueError(f"{d}: --fes CV {fes[0]!r} not in colvar columns {names}")
        if fes2 is not None and any(c not in names for c in fes2[0]):
            raise ValueError(f"{d}: --fes2 CVs {fes2[0]} not all in colvar columns {names}")
        runs.append((res, logw, a, b, t_ps, data[:, names.index("step")],
                     None if fes is None else data[:, names.index(fes[0])],
                     None if fes2 is None else data[:, [names.index(c) for c in fes2[0]]]))
    if len(kbts) != 1:
        raise ValueError(f"runs at different temperatures (kT {sorted(kbts)})")
    kbt = kbts.pop()
    m_, s_, se_, n_ = _mean_spread([r[0]["dG"] for r in runs])
    # prefix curve
    curve = []
    for j in range(1, points + 1):
        f = j / points
        dgs, ns, hours, hours_ok = [], 0.0, 0.0, True
        for res, logw, a, b, t_ps, steps, _, _ in runs:
            n = max(1, int(round(f * len(logw))))
            dgs.append(analyse(logw[:n], a[:n], b[:n], kbt, discard, 1)["dG"])
            pns = float(t_ps[n - 1] - t_ps[0]) / 1000.0
            ns += pns
            if ns_per_day:
                hours += pns / ns_per_day * 24.0
            elif res["steps_per_wall_s"]:
                hours += float(steps[n - 1] - steps[0]) / res["steps_per_wall_s"] / 3600.0
            else:
                hours_ok = False
        cm, cs, cse, cn = _mean_spread(dgs)
        curve.append({"fraction": f, "sim_ns_total": ns, "gpu_hours_total": hours if hours_ok else None,
                      "dG_mean": cm, "dG_std": cs, "dG_se": cse, "runs_with_both_states": cn, "dG_runs": dgs})
    fes_out = None
    if fes is not None:
        from .umbrella import fes_1d
        cv, nb_, rng = fes
        kept = [(r[1][int(math.floor(discard * len(r[1]))):], r[6][int(math.floor(discard * len(r[1]))):]) for r in runs]
        lo, hi = rng if rng is not None else (min(float(x.min()) for _, x in kept), max(float(x.max()) for _, x in kept))
        edges = np.linspace(lo, hi, nb_ + 1)
        edges[-1] = np.nextafter(edges[-1], np.inf)
        Fs = np.array([fes_1d(x, lw - lw.max(), edges, kbt) for lw, x in kept])
        with np.errstate(all="ignore"):
            Fm = np.nanmean(Fs, axis=0) if len(Fs) else np.full(nb_, np.nan)
        nan = lambda v: [None if not np.isfinite(x) else float(x) for x in v]   # noqa: E731
        fes_out = {"cv": cv, "bins": [float(x) for x in 0.5 * (edges[1:] + edges[:-1])],
                   "F_runs": [nan(F) for F in Fs], "F_mean": nan(Fm - np.nanmin(Fm))}
    fes2_out = None
    if fes2 is not None:                          # 2-D F over all runs' kept frames pooled per run (H16, 2026-12-16)
        from .umbrella import fes_2d
        (c1, c2), nb2 = fes2
        per = []
        for r in runs:
            k0 = int(math.floor(discard * len(r[1])))
            per.append((r[7][k0:], r[1][k0:]))
        xy = np.vstack([p[0] for p in per])
        e1 = np.linspace(xy[:, 0].min(), np.nextafter(xy[:, 0].max(), np.inf), nb2 + 1)
        e2 = np.linspace(xy[:, 1].min(), np.nextafter(xy[:, 1].max(), np.inf), nb2 + 1)
        F2 = [fes_2d(p[0][:, 0], p[0][:, 1], p[1] - p[1].max(), e1, e2, kbt) for p in per]
        nan2 = lambda A: [[None if not np.isfinite(v) else float(v) for v in row] for row in A]   # noqa: E731
        fes2_out = {"cvs": [c1, c2], "bins1": [float(v) for v in 0.5 * (e1[1:] + e1[:-1])],
                    "bins2": [float(v) for v in 0.5 * (e2[1:] + e2[:-1])], "F_runs": [nan2(F) for F in F2]}
    return {"tool": "om_sampling.analysis.opes_dg", "written": time.strftime("%Y-%m-%d %H:%M:%S"), "fes": fes_out,
            "fes2": fes2_out,
            "convention": f"dG = G({nb}) - G({na}) = -kT ln(sum_{nb} w / sum_{na} w), w = exp((V_final + U_static)/kT) "
                          "(composite: V_final = sum of the components' final biases), kJ/mol",
            "kT": kbt, "states": {na: box_a, nb: box_b}, "discard": discard, "blocks": blocks,
            "ns_per_day": ns_per_day,
            "summary": {"dG_mean": m_, "dG_std_runs": s_, "dG_se_runs": se_, "runs_with_both_states": n_,
                        "runs": len(runs)},
            "runs": [r[0] for r in runs], "curve": curve}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m om_sampling.analysis.opes_dg", description=__doc__.split("\n")[0])
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--state", action="append", required=True, help="NAME:cv=lo,hi[&cv=lo,hi]; give two, A then B")
    ap.add_argument("--discard", type=float, default=0.2)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--ns-per-day", type=float, default=None)
    ap.add_argument("--points", type=int, default=10)
    ap.add_argument("--out", default=None)
    ap.add_argument("--fes", default=None, help="CV: also F along this colvar column (2026-12-15)")
    ap.add_argument("--fes-bins", type=int, default=50)
    ap.add_argument("--fes-range", default=None, help="lo,hi (use --fes-range=lo,hi for negative lo)")
    ap.add_argument("--fes2", default=None, help="cv1,cv2: also the 2-D F per run (2026-12-16)")
    ap.add_argument("--fes2-bins", type=int, default=40)
    a = ap.parse_args(argv)
    if not 0 <= a.discard < 1:
        ap.error("--discard must be in [0, 1)")
    fes = None if a.fes is None else (a.fes, a.fes_bins, None if a.fes_range is None else
                                      tuple(float(v) for v in a.fes_range.split(",")))
    fes2 = None if a.fes2 is None else (tuple(c.strip() for c in a.fes2.split(",")), a.fes2_bins)
    out = run(a.run_dirs, [parse_state(s) for s in a.state], a.discard, a.blocks, a.ns_per_day, a.points, fes, fes2)
    text = json.dumps(out, indent=1)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(text + "\n")
        s = out["summary"]
        print(f"dG = {s['dG_mean']} kJ/mol (runs {s['runs']}, std {s['dG_std_runs']}, se {s['dG_se_runs']}) -> {a.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
