"""pilot2 inputs (PLAN.md §2 / §6). Two stages, CPU:

    PYTHONPATH=src:/home/ruigengji/molink python make_inputs.py sigma   # step 0 DCDs -> sigma.json
    PYTHONPATH=src:/home/ruigengji/molink python make_inputs.py yaml    # sigma.json -> opes/*.yaml, smoke/*.yaml

s_PDFG (group B): kind cvpath over the four torsions P180psi, D181psi, F182phi, G183psi (cvpath wraps periodic arguments,
contract §1.6; the same form as layer C4 of ../2026-11-22_ptp1b_cv, without dwpd), 10 frames linear from the closed to
the open equilibrated start (equil.pdb), each angle along the shorter arc, coefficients 1, lambda = 2.3 / mean
adjacent-frame D (design_ptp1b_cv P5). Only s is biased; z is read out.

sigma: per start, the standard deviation of each bias CV over the 2 ns unbiased run (frames every 10 ps, all kept);
sigma = the smaller of the two starts (PLAN v1 §4). Everything else is the first pilot's yaml
(../2026-11-22_ptp1b_pilot/opes/closed_s1.yaml) with the PLAN §2 changes: upper_wall on dwpd at 1.6 nm, kappa 5000,
exp 2; dwpd grid [0.4, 2.0]; barrier 50; grid spacing ~ sigma / 4."""
import copy, json, math, os, sys
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SYS = os.path.join(HERE, "..", "2026-11-22_ptp1b_system")
BASE = os.path.join(HERE, "..", "2026-11-22_ptp1b_pilot", "opes", "closed_s1.yaml")
ANG = ["p180psi", "d181psi", "f182phi", "g183psi"]
K = 10
SEEDS = {"closed": [20261131, 20261132, 20261133], "open": [20261141, 20261142, 20261143]}
WALL = {"name": "wall", "kind": "upper_wall", "cvs": ["dwpd"], "kappa": 5000.0, "at": 1.6, "exp": 2}


def base():
    return yaml.safe_load(open(BASE))


def _cfg_and_tools():
    import openmm as mm, openmm.app as app, openmm.unit as u
    from om_sampling.cv.reference import evaluate
    from om_sampling.cv.selection import resolve
    from om_sampling.spec import config_from_dict
    return mm, app, u, evaluate, resolve, config_from_dict


def start_angles():
    """{state: [4 angles]} of the equilibrated starts (full precision)."""
    mm, app, u, evaluate, resolve, config_from_dict = _cfg_and_tools()
    cvs = [c for c in base()["cvs"] if c["name"] in ANG]
    cfg = config_from_dict({"cvs": cvs})
    out = {}
    for s in ("closed", "open"):
        pdb = app.PDBFile(os.path.join(SYS, s, "equil.pdb"))
        x = np.asarray(pdb.positions.value_in_unit(u.nanometer))
        box = np.asarray(pdb.topology.getPeriodicBoxVectors().value_in_unit(u.nanometer))
        v = evaluate(resolve(cfg.cvs, pdb.topology, len(x)), x, box, np.ones(len(x)))
        out[s] = [float(v[n]) for n in ANG]
    return out


def path_cvs(ang):
    v0, v1 = np.array(ang["closed"]), np.array(ang["open"])
    dv = (v1 - v0 + math.pi) % (2 * math.pi) - math.pi                    # shorter arc
    frames = [(((v0 + dv * t) + math.pi) % (2 * math.pi) - math.pi).tolist() for t in np.linspace(0, 1, K)]
    step = dv / (K - 1)
    lam = 2.3 / float((step ** 2).sum())                                  # adjacent D equal along a straight line
    mk = lambda name, comp: {"name": name, "kind": "cvpath", "args": list(ANG), "frames": frames,
                             "coefficients": [1.0] * 4, "lambda": lam, "component": comp}
    return [mk("spdfg", "s"), mk("zpdfg", "z")], {"frames": frames, "lambda": lam, "arc": dv.tolist()}


def stage_sigma():
    import mdtraj as md
    mm, app, u, evaluate, resolve, config_from_dict = _cfg_and_tools()
    ang = start_angles()
    pcvs, pinfo = path_cvs(ang)
    cvs = [c for c in base()["cvs"] if c["name"] in ["dwpd", "rwpd"] + ANG] + pcvs
    cfg = config_from_dict({"cvs": cvs})
    res = {"path": pinfo, "starts": ang, "per_start": {}}
    for s in ("closed", "open"):
        pdb = app.PDBFile(os.path.join(SYS, s, "equil.pdb"))
        keep = [a.index for a in pdb.topology.atoms() if a.residue.name not in ("HOH", "NA", "CL", "Na+", "Cl-")]
        mod = app.Modeller(pdb.topology, pdb.positions)
        mod.delete([a for a in mod.topology.atoms() if a.index not in set(keep)])
        rc = resolve(cfg.cvs, mod.topology, len(keep))
        d = os.path.join(HERE, "unbiased", f"{s}_s1")
        dcds = sorted(f for f in os.listdir(d) if f.endswith(".dcd"))
        tr = md.join([md.load_dcd(os.path.join(d, f), top=md.Topology.from_openmm(mod.topology)) for f in dcds])
        vals = {n: [] for n in ("dwpd", "rwpd", "spdfg", "zpdfg")}
        for i in range(tr.n_frames):
            x = tr.xyz[i].astype(np.float64)
            box = tr.unitcell_vectors[i].astype(np.float64)
            v = evaluate(rc, x, box, np.ones(len(x)))
            for n in vals:
                vals[n].append(float(v[n]))
        res["per_start"][s] = {"frames": tr.n_frames, **{n: {"mean": float(np.mean(a)), "std": float(np.std(a, ddof=1)),
                                                             "min": float(np.min(a)), "max": float(np.max(a))}
                                                         for n, a in vals.items()}}
    res["sigma"] = {n: min(res["per_start"][s][n]["std"] for s in ("closed", "open")) for n in ("dwpd", "rwpd", "spdfg")}
    json.dump(res, open(os.path.join(HERE, "sigma.json"), "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("sigma", "per_start")}, indent=1))


def _bins(lo, hi, sigma):
    return int(math.ceil((hi - lo) / (sigma / 4.0)))


def make(group, state, seed, sig, pcvs):
    c = base()
    c["system"]["system"] = os.path.join(os.path.abspath(SYS), state, "system.xml")
    c["system"]["pdb"] = os.path.join(os.path.abspath(SYS), state, "equil.pdb")
    if group == "B":
        c["cvs"] = c["cvs"] + copy.deepcopy(pcvs)
        second, lo2, hi2 = "spdfg", 0.5, 10.5
    else:
        second, lo2, hi2 = "rwpd", 0.0, 0.3
    op = [b for b in c["biases"] if b["name"] == "op"][0]
    op.update(cvs=["dwpd", second], sigma=[sig["dwpd"], sig[second]], barrier=50.0,
              grid_min=[0.4, lo2], grid_max=[2.0, hi2],
              grid_bin=[_bins(0.4, 2.0, sig["dwpd"]), _bins(lo2, hi2, sig[second])])
    c["biases"] = [op, dict(WALL)]
    c["run"]["seed"] = seed
    return c


def stage_yaml():
    res = json.load(open(os.path.join(HERE, "sigma.json")))
    sig = res["sigma"]
    pcvs, _ = path_cvs(res["starts"])
    for sub in ("opes", "smoke"):
        os.makedirs(os.path.join(HERE, sub), exist_ok=True)
    for g in ("A", "B"):
        for s in ("closed", "open"):
            for i, seed in enumerate(SEEDS[s], 1):
                yaml.safe_dump(make(g, s, seed, sig, pcvs), open(os.path.join(HERE, "opes", f"{g}_{s}_s{i}.yaml"), "w"),
                               sort_keys=False)
        yaml.safe_dump(make(g, "closed", 1, sig, pcvs), open(os.path.join(HERE, "smoke", f"{g}.yaml"), "w"),
                       sort_keys=False)
    print("sigma", sig)
    print(sorted(os.listdir(os.path.join(HERE, "opes"))))


if __name__ == "__main__":
    {"sigma": stage_sigma, "yaml": stage_yaml}[sys.argv[1]]()
