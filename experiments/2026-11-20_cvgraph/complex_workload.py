"""Complex-CV workload on DHFR for timing (openmm-ES CVGraph 1120-06/07; also handed to the molink window for M-A / M-B,
user 2026-11-20: "对面的 有的是按照tiny东西写的 你这边的 cv 可能比他复杂"). One api.Job with, at the same time:

  hyd     hydration: every water O (7023) x 256 protein heavy atoms, r_on 0.325 / r_off 0.375 nm (contract §1.4)
  q6w     Steinhardt q6 over every water O (r0 0.30, nn 6, cutoff 0.35..0.42 nm; contract §1.5)
  ps, pz  PATHMSD s / z, 20 frames of the CA of residues 0..79 (frames: the start structure moved linearly to a rotated,
          shifted copy), lambda 50 /nm^2
  co0..co23  coordination between sliding 4-residue windows (60+k..63+k) and a fixed pocket (90..95), heavy atoms
  c1, c2, c3 nested combine: c1 = combine(ps, hyd); c2 = combine(c1, co0..co3); c3 = combine(c2, q6w)
Biases: a weak harmonic on every CV (kappa 0.01, at 0: a timing load, not physics) on path A, plus (unless --no-metad)
a strict-Sidecar WT-MetaD table on (ps, pz) on path B, so the MOLINK leg has two modules as in a real walls + MetaD run.

Only reads the openmm-ES tree; everything it writes goes under --outdir. One command (any CUDA node; the script sets
the MOLINK defaults itself: OM_ES_MOLINK_BUILD = molink's np- CUDA build, PYTHONPATH += openmm-ES src +
/home/ruigengji/molink (R5: the runtime is molink.runtime); OM_ES_MOLINK_MODULES is left as given (unset = build/molink,
0.8.10 since 2026-11-22, which has the nested combine; until 2026-11-22 05:00 the script defaulted it to build_v12 =
0.8.8, so earlier runs without the variable used 0.8.8); explicit environment variables win):
  python /home/ruigengji/openmm-ES/experiments/2026-11-20_cvgraph/complex_workload.py --outdir DIR --no-metad [--steps 20000]
    [--cvs hyd,q6w,path,coord,combine] [--n-coord 24] [--backend molink|torch] [--neighbor] [--checkpoint-every 20]
    [--plan-only]
--no-metad: only the path A force (one MOLINKForce with the harmonic load), no Sidecar / table: the CV cost alone.
--cvs: CV families to include (default all): hyd = hydration, q6w = q6 over water O, path = PATHMSD s + z, coord =
  co0..co{n-1}, combine = c1..c3 (needs hyd, q6w, path and >= 4 coord). The MetaD table (without --no-metad) needs path.
--neighbor turns on run.hydration_neighbor_list / steinhardt_neighbor_list (MOLINK only, needs the np- build).
--plan-only prints the CVGraph plan report (CPU, no Context) and exits. Output: <outdir>/job (the api.Job directory) and
<outdir>/workload.json (arguments, CV counts, wall time, per-block ms/step between the runner's progress lines = every
checkpoint_every segments of 500 steps, and their median after the first block). Rerunning the same command resumes
the job (api.Job semantics); a different --cvs / --n-coord in the same outdir is refused by the identity check.
History: 11-20 first version (default build_v11, all CVs always on); 11-20 evening: defaults set in-script, --cvs,
--n-coord, --checkpoint-every, per-block timing (molink window's request for the M-D nsys ranking).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MOLINK_ROOT = "/home/ruigengji/molink"
MOLINK_BUILD = os.path.join(MOLINK_ROOT, "projects/openmm-kokkos/build/np-20261110T155946/cuda")
MODULES = None   # 2026-11-22: build/molink = 0.8.10 has the nested combine; the default module dir is used (was build_v12 = 0.8.8)
FAMILIES = ("hyd", "q6w", "path", "coord", "combine")


def set_defaults():
    """MOLINK build / module / import-path defaults (explicit environment variables win). PYTHONPATH also goes to the
    environment: a Sidecar worker subprocess (R2: molink.runtime.worker + om_sampling methods) needs both trees."""
    os.environ.setdefault("OM_ES_MOLINK_BUILD", MOLINK_BUILD)
    os.environ.setdefault("OPENMM_KOKKOS_PLUGIN_DIR", os.path.join(os.environ["OM_ES_MOLINK_BUILD"], "plugins"))
    if MODULES:
        os.environ.setdefault("OM_ES_MOLINK_MODULES", MODULES)
    paths = [os.path.join(ROOT, "src"), MOLINK_ROOT]
    old = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    os.environ["PYTHONPATH"] = os.pathsep.join(paths + [p for p in old if p not in paths])
    for p in reversed(paths):
        if p not in sys.path:
            sys.path.insert(0, p)


def dhfr_paths():
    import openmmtools
    d = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
    return os.path.join(d, "JAC.prmtop"), os.path.join(d, "JAC.inpcrd")


def rot(axis, ang):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def build_config(args):
    import openmm.app as app
    import openmm.unit as u
    prmtop, crd = dhfr_paths()
    prm = app.AmberPrmtopFile(prmtop)
    pos = np.array(app.AmberInpcrdFile(crd).positions.value_in_unit(u.nanometer))
    atoms = list(prm.topology.atoms())
    water_o = [a.index for a in atoms if a.residue.name in ("WAT", "HOH") and a.element.symbol == "O"]
    heavy = lambda lo, hi: [a.index for a in atoms if lo <= a.residue.index < hi and a.element.symbol != "H"
                            and a.residue.name not in ("WAT", "HOH")]
    solute = heavy(20, 60)[:256]
    ca = [a.index for a in atoms if a.residue.index < 80 and a.name == "CA"]
    x0 = pos[ca]
    x1 = (x0 - x0.mean(0)) @ rot([1.0, 0.5, -0.3], 0.35).T + x0.mean(0) + 0.3
    frames = [((1 - t) * x0 + t * x1).tolist() for t in np.linspace(0.0, 1.0, 20)]
    sw = {"r0": 0.30, "nn": 6, "cutoff_start": 0.35, "cutoff": 0.42}
    pocket = heavy(90, 96)
    fam = set(args.cvs)
    cvs = []
    if "hyd" in fam:
        cvs.append({"name": "hyd", "kind": "hydration", "atoms": [water_o, solute], "r_on": 0.325, "r_off": 0.375})
    if "q6w" in fam:
        cvs.append(dict({"name": "q6w", "kind": "q6", "atoms": [water_o]}, **sw))
    if "path" in fam:
        cvs += [{"name": "ps", "kind": "pathmsd", "atoms": ca, "frames": frames, "lambda": 50.0, "component": "s"},
                {"name": "pz", "kind": "pathmsd", "atoms": ca, "frames": frames, "lambda": 50.0, "component": "z"}]
    if "coord" in fam:
        cvs += [{"name": f"co{k}", "kind": "coordination", "atoms": [heavy(60 + k, 64 + k), pocket], "r0": 0.45,
                 "nn": 6} for k in range(args.n_coord)]
    if "combine" in fam:
        cvs += [{"name": "c1", "kind": "combine", "args": ["ps", "hyd"], "coefficients": [1.0, 0.1]},
                {"name": "c2", "kind": "combine", "args": ["c1", "co0", "co1", "co2", "co3"],
                 "coefficients": [1.0, 0.2, 0.2, 0.2, 0.2]},
                {"name": "c3", "kind": "combine", "args": ["c2", "q6w"], "coefficients": [1.0, 5.0]}]
    names = [c["name"] for c in cvs]
    biases = [{"name": "h", "kind": "harmonic", "cvs": names, "kappa": [0.01] * len(names), "at": [0.0] * len(names)}]
    sidecar = {}
    if not args.no_metad:
        biases.append({"name": "m", "kind": "metad", "cvs": ["ps", "pz"], "sigma": [0.3, 0.05], "height": 1.0,
                       "pace": 500, "biasfactor": 8.0, "temperature": 300.0, "grid_min": [0.5, -1.0],
                       "grid_max": [20.5, 5.0], "grid_bin": [100, 120]})
        sidecar = {"method": "metad", "update_stride": 1}
    run = {"segment_steps": 500, "checkpoint_every": args.checkpoint_every, "platform": args.platform, "precision": args.precision,
           "temperature_K": 300.0, "friction_per_ps": 1.0, "timestep_ps": 0.002, "seed": 20261120,
           "force_backend": args.backend, "minimize": {"tolerance": 10.0, "max_steps": 200}}
    if args.neighbor:
        run["hydration_neighbor_list"] = True
        run["steinhardt_neighbor_list"] = True
    cfg = {"system": {"loader": "amber", "prmtop": prmtop, "crd": crd}, "cvs": cvs, "biases": biases, "run": run}
    if sidecar:
        cfg["sidecar"] = sidecar
    counts = {"water_o": len(water_o), "solute": len(solute), "ca": len(ca), "frames": len(frames),
              "pocket": len(pocket), "n_cv": len(cvs), "families": sorted(fam)}
    return cfg, prm, counts


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--backend", choices=("molink", "torch"), default="molink")
    ap.add_argument("--platform", default="CUDA")
    ap.add_argument("--precision", default="mixed")
    ap.add_argument("--neighbor", action="store_true")
    ap.add_argument("--no-metad", action="store_true")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--cvs", default=",".join(FAMILIES), help="comma list of " + ",".join(FAMILIES))
    ap.add_argument("--n-coord", type=int, default=24)
    ap.add_argument("--checkpoint-every", type=int, default=20, help="segments (of 500 steps) per checkpoint / "
                    "progress line")
    args = ap.parse_args(argv)
    args.cvs = [f for f in args.cvs.split(",") if f]
    bad = set(args.cvs) - set(FAMILIES)
    if bad or not args.cvs:
        ap.error(f"--cvs: unknown {sorted(bad)}; choose from {FAMILIES}")
    if "combine" in args.cvs and (not {"hyd", "q6w", "path", "coord"} <= set(args.cvs) or args.n_coord < 4):
        ap.error("--cvs combine needs hyd, q6w, path and coord with --n-coord >= 4 (c1..c3 combine them)")
    if not args.no_metad and "path" not in args.cvs:
        ap.error("the MetaD table is on (ps, pz): add path to --cvs or give --no-metad")
    if args.n_coord < 1 and "coord" in args.cvs:
        ap.error("--n-coord must be >= 1")
    return args


class Progress:
    """Log sink: prints like the default runner log and keeps (monotonic time, step) of every "step k/N" progress
    line (written at every checkpoint), from which per-block ms/step is computed."""

    def __init__(self):
        self.marks = []

    def __call__(self, msg):
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)
        if msg.startswith("step ") and "/" in msg.split()[1]:
            self.marks.append((time.monotonic(), int(msg.split()[1].split("/")[0])))


def main(argv=None):
    args = parse_args(argv)
    set_defaults()
    from om_sampling.cv.selection import resolve
    from om_sampling.cvgraph import plan, summary
    from om_sampling.spec import config_from_dict
    cfg, prm, counts = build_config(args)
    c = config_from_dict(json.loads(json.dumps(cfg)))
    p = plan(resolve(c.cvs, prm.topology, prm.topology.getNumAtoms()), c.biases, True)
    print(json.dumps(counts))
    print(summary(p), flush=True)
    if args.plan_only:
        return
    from om_sampling.runtime.api import Job
    os.makedirs(args.outdir, exist_ok=True)
    env = {k: os.environ.get(k) for k in ("OM_ES_MOLINK_BUILD", "OM_ES_MOLINK_MODULES", "PYTHONPATH")}
    print(json.dumps(env), flush=True)
    log = Progress()
    job = Job.from_config(c, outdir=os.path.join(args.outdir, "job"), log=log)
    state = os.path.join(args.outdir, "job", "state.json")
    step0 = json.load(open(state))["step"] if os.path.exists(state) else 0
    t0 = time.time()
    job.run(args.steps)
    wall = time.time() - t0
    # the first block includes Context creation, minimization (fresh run) and the first checkpoint: the median skips it
    marks = log.marks
    per = [{"to_step": s, "steps": s - sp, "ms_per_step": round(1e3 * (t - tp) / (s - sp), 4)}
           for (tp, sp), (t, s) in zip(marks, marks[1:]) if s > sp]
    steady = float(np.median([b["ms_per_step"] for b in per])) if per else None
    rec = {"args": vars(args), "counts": counts, "env": env, "start_step": step0, "wall_s": round(wall, 2),
           "blocks_after_first_progress_line": per, "median_ms_per_step": steady,
           "note": "blocks = between consecutive progress lines (each includes its boundary work and one checkpoint); "
                   "the stretch before the first line (Context, minimization, compile) is not a block",
           "plan_summary": summary(p)}
    with open(os.path.join(args.outdir, "workload.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({"steps": args.steps, "wall_s": round(wall, 2), "median_ms_per_step": steady}), flush=True)


if __name__ == "__main__":
    main()
