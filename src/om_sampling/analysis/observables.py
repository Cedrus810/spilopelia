"""NOE distances, FRET efficiencies and J couplings from a trajectory, compared with experiment (2026-12-23, TODOLIST 24). MDTraj.

    PYTHONPATH=src python -m om_sampling.analysis.observables OBS.yaml TRAJ [TRAJ ...] --top PDB [--weights w.npy | --logweights lw.npy]
        [--blocks 5] [--stride 1] [--matrix obs.npz] [--out obs.json]

OBS.yaml: `observables:` a list of
  {name, kind: noe, pairs: [[H, H], ...], exp: 3.2, sigma: 0.3, unit: A}      effective distance r = <sum_pairs r_ij^-6>^(-1/6)
                      (several pairs = equivalent or unresolved protons, summed; `average: true` divides by their number)
  {name, kind: fret, atoms: [i, j], r0: 5.4, unit: nm, exp: 0.6, sigma: 0.05}  E = <1 / (1 + (r / r0)^6)>, r0 in `unit`
  {name, kind: karplus, atoms: [a, b, c, d], A:, B:, C:, offset_deg: -60, exp:, sigma:}   J = <A cos^2 t + B cos t + C>, t = torsion + offset (Hz);
                      `set: HNHA` = the 3J(HN,HA) values of Vuister and Bax 1993 (6.51, -1.76, 1.60, phi - 60 deg)
Atom entries: cv.selection syntax ("12:HA"), a group = its geometric centre (e.g. a dye). unit: nm | A (required for noe and fret; also
the unit of the reported distance). exp and sigma may be left out: then only the calculated value is given.

FRET assumes that r is sampled on the time scale of the average (fast against the photon binning) and kappa^2 is in r0; NOE neglects spin diffusion and
internal motion of the correlation function (r^-6 average).

Every observable is an average of a per-frame number g (r^-6 in nm^-6, E, J); weights are normalised over all frames, frames of several
trajectories are joined in the order given. Error: the frames are cut into --blocks contiguous blocks, std(ddof 1) / sqrt(blocks) of the block
values in the reported unit. z = (calc - exp) / sigma; chi2 = mean z^2. --matrix writes g and the targets in units of g for
analysis.maxent (noe: exp^-6 with sigma 6 exp^-7 sigma). No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from ._traj import centre, frames, mic, select, topology

KARPLUS = {"HNHA": {"A": 6.51, "B": -1.76, "C": 1.60, "offset_deg": -60.0}}
UNIT = {"nm": 1.0, "A": 0.1}
KEYS = {"noe": {"pairs", "unit", "average"}, "fret": {"atoms", "unit", "r0"}, "karplus": {"atoms", "A", "B", "C", "offset_deg", "set"}}


def parse(items, omm_top=None) -> list:
    """checked copies of the YAML entries with resolved atom groups"""
    out, names = [], set()
    for o in items:
        o = dict(o)
        name, kind = str(o.get("name")), o.get("kind")
        if kind not in KEYS or name in names or "name" not in o:
            raise ValueError(f"observable {name}: needs a unique name and a kind of {sorted(KEYS)}")
        bad = set(o) - KEYS[kind] - {"name", "kind", "exp", "sigma"}
        if bad:
            raise ValueError(f"observable {name}: unknown keys {sorted(bad)}")
        names.add(name)
        if kind in ("noe", "fret") and o.get("unit") not in UNIT:
            raise ValueError(f"observable {name}: unit must be nm or A")
        if kind == "karplus":
            if "set" in o:
                if o["set"] not in KARPLUS:
                    raise ValueError(f"observable {name}: unknown Karplus set {o['set']!r}, known {sorted(KARPLUS)}")
                o = {**KARPLUS[o["set"]], **o}
            if any(k not in o for k in ("A", "B", "C", "offset_deg")):
                raise ValueError(f"observable {name}: karplus needs A, B, C and offset_deg, or set")
        if kind == "fret" and not float(o.get("r0", 0)) > 0:
            raise ValueError(f"observable {name}: fret needs r0 > 0")
        if ("exp" in o) != ("sigma" in o) or ("sigma" in o and not float(o["sigma"]) > 0):
            raise ValueError(f"observable {name}: exp needs sigma > 0 and the reverse")
        tuples = o["pairs"] if kind == "noe" else [o["atoms"]]
        n = 4 if kind == "karplus" else 2
        if not tuples or any(len(p) != n for p in tuples):
            raise ValueError(f"observable {name}: {kind} takes {n} atoms")
        o["groups"] = [[select(e, omm_top) for e in p] for p in tuples]
        out.append(o)
    return out


def per_frame(o, pts, box) -> float:
    """g of one frame; pts = [[point, ...] per tuple] in nm"""
    if o["kind"] == "karplus":
        a, b, c, d = pts[0]
        b0, b1, b2 = mic(b - a, box), mic(c - b, box), mic(d - c, box)
        n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
        t = np.arctan2(np.linalg.norm(b1) * (b0 @ n2), n1 @ n2) + np.radians(float(o["offset_deg"]))
        return float(o["A"]) * np.cos(t) ** 2 + float(o["B"]) * np.cos(t) + float(o["C"])
    r = np.array([np.linalg.norm(mic(b - a, box)) for a, b in pts])
    if o["kind"] == "noe":
        return float((r ** -6).mean() if o.get("average") else (r ** -6).sum())
    return float(1.0 / (1.0 + (r[0] / (float(o["r0"]) * UNIT[o["unit"]])) ** 6))


def report(o, mean):
    """average of g -> the measured quantity in its unit"""
    return mean ** (-1.0 / 6.0) / UNIT[o["unit"]] if o["kind"] == "noe" else mean


def target(o):
    """(exp, sigma) in units of g"""
    if "exp" not in o:
        return np.nan, np.nan
    e, s = float(o["exp"]), float(o["sigma"])
    if o["kind"] == "noe":
        e, s = e * UNIT[o["unit"]], s * UNIT[o["unit"]]
        return e ** -6, 6.0 * e ** -7 * s
    return e, s


def matrix(obs, it) -> np.ndarray:
    """(frames, observables) of g from an iterator of (k, xyz of all atoms, box)"""
    rows = []
    for _, x, box in it:
        rows.append([per_frame(o, [[centre(x[g], box) for g in p] for p in o["groups"]], box) for o in obs])
    return np.array(rows, dtype=np.float64).reshape(-1, len(obs))


def analyse(obs, G, w=None, blocks=5) -> dict:
    n = len(G)
    w = np.full(n, 1.0 / n) if w is None else np.asarray(w, dtype=np.float64)
    if w.shape != (n,) or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError(f"weights: need {n} finite values >= 0 with a positive sum, got shape {w.shape}")
    w = w / w.sum()
    parts = [p for p in np.array_split(np.arange(n), blocks) if len(p) and w[p].sum() > 0] if blocks > 1 else []
    out = []
    for j, o in enumerate(obs):
        v = float(report(o, w @ G[:, j]))
        b = [float(report(o, w[p] @ G[p, j] / w[p].sum())) for p in parts]
        r = {"name": o["name"], "kind": o["kind"], "unit": o.get("unit") if o["kind"] == "noe" else "Hz" if o["kind"] == "karplus" else "",
             "calc": v, "calc_se": float(np.std(b, ddof=1) / np.sqrt(len(b))) if len(b) > 1 else None}
        if "exp" in o:
            r.update(exp=float(o["exp"]), sigma=float(o["sigma"]), diff=v - float(o["exp"]), z=(v - float(o["exp"])) / float(o["sigma"]))
        out.append(r)
    z = np.array([r["z"] for r in out if "z" in r])
    return {"frames": n, "blocks": len(parts), "n_eff": float(1.0 / (w @ w)), "observables": out, "chi2": float((z * z).mean()) if len(z) else None,
            "rmsz": float(np.sqrt((z * z).mean())) if len(z) else None}


def save_matrix(path, obs, G, w=None):
    t = np.array([target(o) for o in obs], dtype=np.float64)
    np.savez(path, g=G, names=np.array([o["name"] for o in obs]), exp=t[:, 0], sigma=t[:, 1], weights=np.full(len(G), 1.0 / len(G)) if w is None else w,
             kinds=np.array([o["kind"] for o in obs]), units=np.array([str(o.get("unit", "")) for o in obs]))


def read_weights(path, log=False):
    w = np.load(path) if str(path).endswith(".npy") else np.loadtxt(path, comments="#", ndmin=1)
    w = np.asarray(w, dtype=np.float64)
    if w.ndim != 1:
        raise ValueError(f"{path}: one value per frame expected, got shape {w.shape}")
    return np.exp(w - w.max()) if log else w


def run(yaml_path, trajs, top, w=None, blocks=5, stride=1, matrix_out=None) -> dict:
    import itertools

    import yaml
    with open(yaml_path) as fh:
        items = yaml.safe_load(fh)["observables"]
    obs = parse(items, topology(top).to_openmm())
    atoms = np.unique(np.concatenate([g for o in obs for p in o["groups"] for g in p]))
    for o in obs:
        o["groups"] = [[np.searchsorted(atoms, g) for g in p] for p in o["groups"]]
    G = matrix(obs, itertools.chain.from_iterable(frames(t, top, atoms, stride) for t in trajs))
    r = analyse(obs, G, w, blocks)
    if matrix_out:
        save_matrix(matrix_out, obs, G, w)
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("obs")
    ap.add_argument("traj", nargs="+")
    ap.add_argument("--top", required=True)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--logweights", default=None)
    ap.add_argument("--blocks", type=int, default=5)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--matrix", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.weights and a.logweights:
        raise SystemExit("--weights or --logweights, not both")
    w = read_weights(a.weights) if a.weights else read_weights(a.logweights, True) if a.logweights else None
    txt = json.dumps(run(a.obs, a.traj, a.top, w, a.blocks, a.stride, a.matrix), indent=1)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
