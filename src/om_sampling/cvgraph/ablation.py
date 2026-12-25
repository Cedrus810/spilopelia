"""What each CV costs per MD step: configs with one CV, all CVs and all but one, timed interleaved (2026-12-22, plan 12-16
ticket T135).

    PYTHONPATH=src:/path/to/molink python -m om_sampling.cvgraph.ablation CONFIG OUTDIR \
        [--time --backend torch|molink --steps 4000 --warmup 1000 --rounds 3]

CONFIG: an api config whose biases are static harmonic / upper_wall / lower_wall (what om_sampling.bench times). Targets =
the CVs those biases act on. Written to OUTDIR/configs: all.yaml, only_<cv>.yaml, without_<cv>.yaml; every config keeps
the dependency closure of its targets (a combine keeps its inputs) and the bias terms of the kept CVs, nothing else.
OUTDIR/plan.json, from the resolved CVs (no GPU): per config the CVs evaluated and cvgraph.plan's counts; "duplicates" =
CVs with the same kind, atoms and parameters; "shared_atoms" = per CV pair the number of common atoms; "neighbour_loops" =
the CVs that walk solvent x solute pairs or a pair list, with their sizes.
--time: every round runs plain OpenMM and all configs once, one process each (om_sampling.bench worker), in an order
rotated per round; finished runs are kept, so rerunning the command continues. OUTDIR/ablation.json: median us/step,
increment over plain OpenMM, and per CV two different numbers that must not be mixed up: `alone` (only_<cv> minus plain)
and `removal` (all minus without_<cv>, what dropping it saves). The increments do not add up when CVs share work or a
fixed cost per force; "sum_alone" next to "all" shows by how much.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

KINDS = ("harmonic", "upper_wall", "lower_wall")


def configs(raw: dict) -> dict:
    """{name: config dict}: all, only_<cv>, without_<cv> (module docstring)."""
    from ..cv.selection import combine_closure
    from ..spec import config_from_dict
    from ..spec.cv import DERIVED_KINDS
    cfg = config_from_dict(json.loads(json.dumps(raw)))
    bad = [b.name for b in cfg.biases if b.kind not in KINDS or b.update_schedule]
    if bad or not cfg.biases:
        raise ValueError(f"ablation: static {KINDS} biases only, got {bad or 'none'}")
    byname = {c.name: c for c in cfg.cvs}
    targets = [c.name for c in cfg.cvs if any(c.name in b.cvs for b in cfg.biases)]

    def deps(n):
        c = byname[n]
        args = combine_closure(n, byname) if c.kind in DERIVED_KINDS else list(c.parameters.get("args", ()))
        return {n}.union(*[deps(a) for a in args]) if args else {n}

    def make(keep):
        need = set().union(*[deps(n) for n in keep])
        biases = []
        for b in cfg.biases:
            idx = [i for i, cv in enumerate(b.cvs) if cv in keep]
            if idx:
                d = b.to_dict()
                biases.append({k: ([v[i] for i in idx] if k == "cvs" or (isinstance(v, list) and len(v) == len(b.cvs)) else v)
                               for k, v in d.items()})
        return dict(raw, cvs=[c for c in raw["cvs"] if c["name"] in need], biases=biases)
    out = {"all": make(targets)}
    if len(targets) > 1:
        out.update({f"only_{t}": make([t]) for t in targets})
        out.update({f"without_{t}": make([x for x in targets if x != t]) for t in targets})
    return out


def _atoms(x) -> set:
    if isinstance(x, (list, tuple)):
        return set().union(*[_atoms(v) for v in x]) if x else set()
    return {int(x)}


def report(cvs) -> dict:
    """duplicates, shared atoms and neighbour loops of resolved CVs."""
    from ..cv.pairs import pair_indices
    from .plan import plan
    geo = [c for c in cvs if getattr(c, "atoms", None)]
    seen, dup = [], []
    for c in geo:
        key = (c.kind, c.atoms, c.pbc, c.parameters)
        hit = [n for k, n in seen if k == key]
        dup += [[hit[0], c.name]] if hit else []
        seen.append((key, c.name))
    sets = {c.name: _atoms(c.atoms) for c in geo}
    names = list(sets)
    shared = [{"cvs": [a, b], "atoms": len(sets[a] & sets[b]), "of": [len(sets[a]), len(sets[b])]}
              for i, a in enumerate(names) for b in names[i + 1:] if sets[a] & sets[b]]
    loops = [{"cv": h["cv"], "solvent": h["solvent"], "solute": h["solute"], "pairs": h["pairs"]}
             for h in plan(cvs, [], True)["hydration"]]
    for c in geo:
        if c.kind in ("coordination", "contacts", "drmsd"):
            loops.append({"cv": c.name, "pairs": len(pair_indices(c))})
        elif c.kind == "hydration":
            loops.append({"cv": c.name, "solvent": len(c.atoms[0]), "solute": len(c.atoms[1]),
                          "pairs": len(c.atoms[0]) * len(c.atoms[1])})
    return {"duplicates": dup, "shared_atoms": shared, "neighbour_loops": loops}


def summarise(runs: dict) -> dict:
    """runs: {config name or "openmm": [ms/step per round]} -> the ablation table in us/step."""
    med = {k: 1e3 * float(np.median(v)) for k, v in runs.items() if v}
    spread = {k: 1e3 * float(np.max(v) - np.min(v)) for k, v in runs.items() if v}
    base = med["openmm"]
    out = {"openmm_us": base, "us_per_step": med, "range_over_rounds_us": spread, "all": med["all"] - base, "cvs": {}}
    cvs = [k[5:] for k in med if k.startswith("only_")]
    for c in cvs:
        out["cvs"][c] = {"alone": med[f"only_{c}"] - base,
                         "removal": med["all"] - med[f"without_{c}"] if f"without_{c}" in med else None}
    if cvs:
        out["sum_alone"] = sum(v["alone"] for v in out["cvs"].values())
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m om_sampling.cvgraph.ablation", description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--backend", choices=("torch", "molink"), default="torch")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args(argv)
    import yaml
    from ..cv.selection import resolve
    from ..runtime.api import _load_system
    from ..spec import config_from_dict
    from .plan import plan
    raw = yaml.safe_load(open(a.config))
    out = os.path.abspath(a.outdir)
    os.makedirs(os.path.join(out, "configs"), exist_ok=True)
    cfgs = configs(raw)
    b = _load_system(config_from_dict(json.loads(json.dumps(raw))), None)
    rows = {}
    for name, c in cfgs.items():
        with open(os.path.join(out, "configs", f"{name}.yaml"), "w") as fh:
            yaml.safe_dump(c, fh, sort_keys=False)
        cfg = config_from_dict(json.loads(json.dumps(c)))
        cvs = resolve(cfg.cvs, b.get("topology"), b["system"].getNumParticles())
        p = plan(cvs, cfg.biases, b["system"].usesPeriodicBoundaryConditions())
        rows[name] = {"cvs": [x.name for x in cvs], "unique": p["unique"], "requested": p["requested_in_one_module"]}
        if name == "all":
            rep = report(cvs)
    with open(os.path.join(out, "plan.json"), "w") as fh:
        json.dump({"config": os.path.abspath(a.config), "configs": rows, **rep}, fh, indent=1)
    print(f"{len(cfgs)} configs -> {out}/configs; duplicates {rep['duplicates']}, neighbour loops "
          f"{[x['cv'] for x in rep['neighbour_loops']]}")
    if not a.time:
        return 0
    from ..bench import _run_worker
    precision = (raw.get("run") or {}).get("precision", "mixed")
    legs = ["openmm"] + list(cfgs)
    runs: dict = {k: [] for k in legs}
    for r in range(a.rounds):
        for name in legs[r % len(legs):] + legs[:r % len(legs)]:
            legdir = os.path.join(out, "time", name)
            os.makedirs(legdir, exist_ok=True)
            res_p = os.path.join(legdir, f"result_time_{r}.json")
            spec = {"config": os.path.join(out, "configs", f"{'all' if name == 'openmm' else name}.yaml"), "mode": "time",
                    "leg": "openmm" if name == "openmm" else a.backend, "precision": precision, "legdir": legdir,
                    "steps": a.steps, "warmup": a.warmup, "chunk": None, "round": r}
            res = json.load(open(res_p)) if os.path.exists(res_p) else {}
            if (res.get("steps"), res.get("warmup"), res.get("leg")) != (a.steps, a.warmup, spec["leg"]):
                res = _run_worker(spec, {}, lambda m, n=name: print(f"round {r} {n}: {m}", flush=True))
            if "error" in res:
                raise SystemExit(f"{name} round {r}: {res['error']}")
            runs[name].append(res["ms_per_step"])
    s = dict(summarise(runs), backend=a.backend, steps=a.steps, rounds=a.rounds)
    with open(os.path.join(out, "ablation.json"), "w") as fh:
        json.dump(s, fh, indent=1)
    print(json.dumps({k: s[k] for k in ("openmm_us", "all", "sum_alone", "cvs") if k in s}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
