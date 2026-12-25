"""Umbrella / REUS windows along a path of analysis.fes_path, and where windows are missing (2026-12-23, TODOLIST 19).

    PYTHONPATH=src python -m om_sampling.analysis.umbrella_windows plan PATH.json OUTDIR (--windows K | --spacing D) (--overlap O | --kappa k1[,k2])
        [--config BASE.yaml --exchange-every N] [--traj RUN_DIR=TRAJ ... --top PDB] [--max-dist 1.0] [--colvar RUN_DIR ...]
    PYTHONPATH=src python -m om_sampling.analysis.umbrella_windows check WIN_DIR [WIN_DIR ...] [--bias us] [--min-overlap 0.03]
        [--discard 0.1] [--temperature T]

plan: centres at equal distances along the path. Lengths are measured in bins of the free-energy grid (each CV divided by its bin width), periodic
CVs unwrapped along the path. --spacing D is in the same unit. Force constant: --kappa per CV (kJ/mol/unit^2), or from --overlap O, the wanted
overlap (common area) of the distributions of neighbouring windows if F were flat: two Gaussians of width s at distance d share
erfc(d / (2 sqrt(2) s)), so s = d / (2 sqrt(2) erfcinv(O)) and kappa_i = kT / (s w_i)^2, w_i = bin width. Curvature of F narrows or widens
the real distributions: run the windows briefly, then `check`.
Start of a window: the frame nearest to its centre in the runs given by --colvar (default: those behind the frames in PATH.json), if it is within
--max-dist window spacings; "start": null and a line on stderr otherwise: no structure there, the window has to be pulled from its neighbour.
OUTDIR/windows.json; with --traj also starts.npy (and starts.boxes.npy), frames of the windows that have one, in the order of
"with_start" (frame = position of the colvar step in a DCD of run.trajectory, else the row number); with --config also OUTDIR/reus.yaml: the
base config + a harmonic bias `us` on the path's CVs + the reus: block (runtime.reus), with `starts` if every window has one.

check: MBAR on the windows' colvar.dat gives the overlap matrix O_ij = sum_n N_j W_ni W_nj (Klimovich, Shirts and Mobley 2015), from at most
500 evenly spaced frames per window. Neighbours (order as given) with
O below --min-overlap (default 0.03, their recommendation) get a new window halfway: "insert" lists the centres (at) and kappas. Also mean and spread of
each window's CVs next to its centre: a window sitting far from its centre is held off by a steep F. No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


def _wrap(d, periods):
    p = np.asarray(periods, dtype=np.float64)
    q = np.where(p > 0, p, 1.0)
    return np.where(p > 0, np.remainder(d + q / 2, q) - q / 2, d)


def place(points, width, periods, windows=None, spacing=None):
    """(centres (K, d) in the CVs' own range, spacing in bins)"""
    x = np.asarray(points, dtype=np.float64)
    d = _wrap(np.diff(x, axis=0), periods)
    y = np.vstack([np.zeros(x.shape[1]), np.cumsum(d, axis=0)]) + x[0]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(d / width, axis=1))])
    if (windows is None) == (spacing is None):
        raise ValueError("give the number of windows or the spacing")
    if s[-1] <= 0:
        raise ValueError("the path has no length")
    K = int(windows) if windows is not None else int(np.ceil(s[-1] / float(spacing) - 1e-9)) + 1
    if K < 2:
        raise ValueError("at least two windows")
    t = np.linspace(0.0, s[-1], K)
    c = np.column_stack([np.interp(t, s, y[:, j]) for j in range(x.shape[1])])
    p = np.asarray(periods, dtype=np.float64)
    lo = np.where(p > 0, np.floor((c - x.min(0)) / np.where(p > 0, p, 1.0) + 1e-9), 0.0)     # back into the range of the grid
    return c - lo * p, float(t[1])


def kappa_for(overlap, spacing, width, kt):
    from scipy.special import erfcinv
    if not 0 < overlap < 1:
        raise ValueError("--overlap must lie between 0 and 1")
    s = spacing / (2.0 * np.sqrt(2.0) * float(erfcinv(overlap)))
    return kt / (s * np.asarray(width)) ** 2


def nearest(centres, names, width, periods, sources, max_dist):
    from .opes_dg import read_colvar
    best = [None] * len(centres)
    for src in sources:
        cols, data = read_colvar(src if os.path.isfile(src) else os.path.join(src, "colvar.dat"))
        X = data[:, [cols.index(n) for n in names]]
        for k, c in enumerate(centres):
            r = np.linalg.norm(_wrap(X - c, periods) / width, axis=1)
            i = int(np.argmin(r))
            if r[i] <= max_dist and (best[k] is None or r[i] < best[k]["distance"]):
                best[k] = {"source": str(src), "row": i, "step": int(data[i, cols.index("step")]) if "step" in cols else None,
                           "distance": float(r[i]), "cvs": [float(v) for v in X[i]]}
    return best


def plan(path_json, windows=None, spacing=None, overlap=None, kappa=None, max_dist=1.0, sources=None) -> dict:
    d = path_json if isinstance(path_json, dict) else json.load(open(path_json))
    p = d.get("path")
    if not p or not p.get("connected"):
        raise ValueError("the file has no connected path (analysis.fes_path --from / --to)")
    names, width, per = d["cvs"], np.array(d["bin_width"]), d["periods"]
    c, step = place(p["points"], width, per, windows, spacing)
    if (overlap is None) == (kappa is None):
        raise ValueError("give --overlap or --kappa")
    k = kappa_for(overlap, step, width, d["kT"]) if kappa is None else np.asarray(kappa, dtype=np.float64)
    if k.shape != (len(names),):
        raise ValueError(f"--kappa needs {len(names)} values ({names})")
    if sources is None:
        sources = sorted({f["source"] for f in (p.get("frames") or []) if f})
    st = nearest(c, names, width, per, sources, max_dist * step)
    return {"cvs": names, "periods": per, "kT": d["kT"], "bin_width": width.tolist(), "spacing_bins": step, "kappa": k.tolist(), "at": c.tolist(),
            "start": st, "with_start": [i for i, s in enumerate(st) if s], "without_start": [i for i, s in enumerate(st) if not s]}


def _dcd_frame(path, step, row):
    if step is None or not path.endswith(".dcd"):
        return row
    import struct
    with open(path, "rb") as fh:
        n, first, every, _ = struct.unpack("<4i", fh.read(24)[8:24])
    k, rest = divmod(step - first, every)
    return k if rest == 0 and 0 <= k < n else None


def write_starts(r, trajs, top, outdir):
    """starts.npy (len(with_start), n_atoms, 3) nm; trajs = {source: trajectory}"""
    import mdtraj as md

    from .opes_dg import read_colvar
    xyz, box = [], []
    for i in r["with_start"]:
        s = r["start"][i]
        if s["source"] not in trajs:
            raise ValueError(f"window {i}: its frame is in {s['source']}, which has no --traj")
        tr = trajs[s["source"]]
        if tr.endswith(".npy"):
            f = s["row"]
            xyz.append(np.load(tr, mmap_mode="r")[f])
            continue
        f = _dcd_frame(tr, s["step"], s["row"])
        if f is None:                                         # the nearest row has no saved frame: the nearest one that has
            src = s["source"]
            cols, data = read_colvar(src if os.path.isfile(src) else os.path.join(src, "colvar.dat"))
            fr = [_dcd_frame(tr, int(v), 0) for v in data[:, cols.index("step")]]
            rows = [k for k, v in enumerate(fr) if v is not None]
            if not rows:
                raise ValueError(f"{tr}: no frame at any step of {src}")
            X = data[rows][:, [cols.index(n) for n in r["cvs"]]]
            dist = np.linalg.norm(_wrap(X - np.array(r["at"][i]), r["periods"]) / np.array(r["bin_width"]), axis=1)
            k = int(np.argmin(dist))
            f = fr[rows[k]]
            s.update(row=rows[k], step=int(data[rows[k], cols.index("step")]), distance=float(dist[k]), cvs=[float(v) for v in X[k]])
        t = md.load_frame(tr, f, top=top)
        s["frame"] = int(f)
        xyz.append(t.xyz[0])
        if t.unitcell_vectors is not None:
            box.append(t.unitcell_vectors[0])
    np.save(os.path.join(outdir, "starts.npy"), np.asarray(xyz, dtype=np.float64))
    if box:
        np.save(os.path.join(outdir, "starts.boxes.npy"), np.asarray(box, dtype=np.float64))


def reus_config(base, r, exchange_every, starts=None):
    """the base config (Config) + the harmonic bias `us` + the reus block"""
    import dataclasses

    from ..spec.config import bias_from_dict
    have = {c.name for c in base.cvs}
    if set(r["cvs"]) - have:
        raise ValueError(f"CVs {sorted(set(r['cvs']) - have)} are not in the base config")
    if any(b.name == "us" for b in base.biases):
        raise ValueError("the base config already has a bias named us")
    b = bias_from_dict({"name": "us", "kind": "harmonic", "cvs": list(r["cvs"]), "kappa": list(r["kappa"]), "at": list(r["at"][0])})
    block = {"bias": "us", "at": [list(a) for a in r["at"]], "exchange_every": int(exchange_every)}
    if starts:
        block["starts"] = starts
    return dataclasses.replace(base, biases=list(base.biases) + [b], extra={**base.extra, "reus": block})


def free_energies(u_kn, n_k, tol=1e-8, max_iter=500):
    """MBAR's f_k (f_0 = 0) as the minimum of the convex sum_n ln sum_k N_k exp(f_k - u_kn) - sum_k N_k f_k, by damped Newton: the self-consistent
    iteration of umbrella.mbar needs thousands of steps where windows hardly overlap"""
    from .umbrella import _lse
    n = np.asarray(n_k, dtype=np.float64)
    ln, N = np.log(n)[:, None], n.sum()

    def value(f):
        a = ln + f[:, None] - u_kn
        d = _lse(a, axis=0)
        return float(d.sum() - n @ f), np.exp(a - d)
    f = np.zeros(len(n))
    v, p = value(f)
    for _ in range(max_iter):
        g = (p.sum(1) - n)[1:]
        if np.abs(g).max() <= tol * N:
            return f
        H = np.diag(p.sum(1)) - p @ p.T
        step = np.linalg.lstsq(H[1:, 1:], g, rcond=None)[0]
        h, slope = min(1.0, 5.0 / max(np.abs(step).max(), 1e-300)), float(g @ step)
        while True:
            q = np.r_[0.0, f[1:] - h * step]
            vq, pq = value(q)
            if vq <= v - 1e-4 * h * slope + 1e-12 * abs(v) or h < 1e-10:
                break
            h *= 0.5
        f, v, p = q, vq, pq
    raise RuntimeError(f"MBAR: no convergence in {max_iter} Newton steps")


def overlap_matrix(u_kn, n_k):
    from .umbrella import _lse
    f = free_energies(u_kn, n_k)
    ln = np.log(np.asarray(n_k, dtype=np.float64))
    den = _lse(ln[:, None] + f[:, None] - u_kn, axis=0)
    W = np.exp(f[:, None] - u_kn - den)                        # (K, N), sum_n W = 1
    return (W @ W.T) * np.asarray(n_k)[None, :]


def check(win_dirs, bias=None, min_overlap=0.03, discard=0.1, temperature=None, max_frames=500) -> dict:
    from .opes_dg import static_energy
    from .umbrella import KB, load_windows
    wins = load_windows(win_dirs, discard)
    names = wins[0][2]
    t = temperature if temperature is not None else (wins[0][1].extra.get("run") or {}).get("temperature_K")
    if t is None:
        raise ValueError("no temperature in the first window's config: pass --temperature")
    kt = KB * float(t)
    b = []
    for d, cfg, _, _ in wins:
        c = [x for x in cfg.biases if x.kind == "harmonic" and bias in (None, x.name)]
        if len(c) != 1:
            raise ValueError(f"{d}: {len(c)} harmonic biases match; name the umbrella with --bias")
        b.append(c[0])
    cvs = list(b[0].cvs)
    per = [next(c.period for c in wins[0][1].cvs if c.name == n) for n in cvs]
    at, kap = (np.array([np.atleast_1d(np.asarray(x.parameters[k], dtype=np.float64)) for x in b]) for k in ("at", "kappa"))
    thin = [w[3][np.unique(np.linspace(0, len(w[3]) - 1, min(len(w[3]), max_frames)).astype(int))] for w in wins]
    data = np.vstack(thin)
    O = overlap_matrix(np.array([static_energy(w[1], names, data)[0] for w in wins]) / kt, np.array([len(t) for t in thin]))
    pairs, insert = [], []
    for i in range(len(wins) - 1):
        o = float(min(O[i, i + 1], O[i + 1, i]))
        pairs.append({"windows": [i, i + 1], "overlap": o, "low": o < min_overlap})
        if o < min_overlap:
            insert.append({"between": [i, i + 1], "at": (at[i] + 0.5 * _wrap(at[i + 1] - at[i], per)).tolist(), "kappa": np.maximum(kap[i], kap[i + 1]).tolist()})
    st = []
    for w, a, k in zip(wins, at, kap):
        dx = _wrap(w[3][:, [names.index(c) for c in cvs]] - a, per)
        st.append({"dir": str(w[0]), "at": a.tolist(), "kappa": k.tolist(), "frames": len(dx), "mean_offset": dx.mean(0).tolist(), "sd": dx.std(0).tolist()})
    return {"cvs": cvs, "kT": kt, "min_overlap": min_overlap, "overlap": O.tolist(), "neighbours": pairs, "insert": insert, "windows": st}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("path")
    p.add_argument("outdir")
    p.add_argument("--windows", type=int, default=None)
    p.add_argument("--spacing", type=float, default=None)
    p.add_argument("--overlap", type=float, default=None)
    p.add_argument("--kappa", default=None)
    p.add_argument("--max-dist", type=float, default=1.0)
    p.add_argument("--colvar", nargs="*", default=None)
    p.add_argument("--traj", nargs="*", default=[], metavar="RUN_DIR=TRAJ")
    p.add_argument("--top", default=None)
    p.add_argument("--config", default=None)
    p.add_argument("--exchange-every", type=int, default=None)
    c = sub.add_parser("check")
    c.add_argument("win_dirs", nargs="+")
    c.add_argument("--bias", default=None)
    c.add_argument("--min-overlap", type=float, default=0.03)
    c.add_argument("--discard", type=float, default=0.1)
    c.add_argument("--temperature", type=float, default=None)
    c.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "check":
        txt = json.dumps(check(a.win_dirs, a.bias, a.min_overlap, a.discard, a.temperature), indent=1)
        if a.out:
            with open(a.out, "w") as fh:
                fh.write(txt + "\n")
        else:
            sys.stdout.write(txt + "\n")
        return 0
    r = plan(a.path, a.windows, a.spacing, a.overlap, None if a.kappa is None else [float(v) for v in a.kappa.split(",")], a.max_dist, a.colvar)
    os.makedirs(a.outdir, exist_ok=True)
    for i in r["without_start"]:
        print(f"window {i} at {r['at'][i]}: no frame near it, no starting structure", file=sys.stderr)
    starts = None
    if a.traj:
        write_starts(r, dict(t.split("=", 1) for t in a.traj), a.top, a.outdir)
        starts = None if r["without_start"] else os.path.abspath(os.path.join(a.outdir, "starts.npy"))
    if a.config:
        if not a.exchange_every:
            raise SystemExit("--config needs --exchange-every (steps, a multiple of run.segment_steps)")
        from ..spec.config import dump_config, load_config
        dump_config(reus_config(load_config(a.config), r, a.exchange_every, starts), os.path.join(a.outdir, "reus.yaml"))
    with open(os.path.join(a.outdir, "windows.json"), "w") as fh:
        json.dump(r, fh, indent=1)
    print(json.dumps({"windows": len(r["at"]), "kappa": r["kappa"], "without_start": r["without_start"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
