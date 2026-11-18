"""SERT + amitriptyline (1 Na+) bound state, 2D OPES: the system and settings borrowed read-only from OuterUS round 1
(/home/ruigengji/OuterUS/experiments/2026-11-08_opes/ami_opes.py, 2026-11-08; user 2026-11-16: "你看看我
/home/ruigengji/OuterUS 里面的 大体系 借来一个 跑 opes", "你用传统的 plumed 一个 不传统的 一个").

System = OuterUS route-1 A': system_native.xml (111,510 atoms) + MonteCarloBarostat 1 bar / 25 + flat-bottom restraint
(ligand vs pocket CA centres, 0.6 nm, k 1000), no umbrella. Starts: H = rep7 frame 211, L = rep1 frame 139.
CVs: dleu = Leu434 d(N, CG) (atoms 6745, 6752); nw = hydration of the 21 ligand heavy atoms by all 33,781 water O
(contract §1.4, r_on 0.375 / r_off 0.425 nm). OPES_METAD: sigma [0.008, 1.0], barrier 20 kJ/mol, pace 500, 300 K;
our table grid dleu [0.22, 0.46] x 120, nw [-2, 30] x 160 (OuterUS round 1).
Both legs use the same build(), the same integrator settings (LangevinMiddle 300 K, 1/ps, 2 fs, CUDA mixed) and the
same OPES parameters; PLUMED sums kernels directly, ours is a grid table (known difference, contract §5.1).
"""
import json
from pathlib import Path

RUNS = Path("/home/ruigengji/SERT_ABFE/openmm_IBS/runs_noouter/Amitryptyline_1Na")
WIN1D = Path("/home/ruigengji/OuterUS/experiments/2026-11-01_ami_us/windows/H_c0.44.json")
STARTS = {"H": (7, 211), "L": (1, 139)}
LEU434 = [6745, 6752]
N_ATOMS = 111510   # System.getNumParticles() of rep7 system_native.xml (checked 2026-11-16)
SIGMA = [0.008, 1.0]
BARRIER = 20.0
PACE = 500
TEMP = 300.0
GRID_MIN, GRID_MAX, GRID_BIN = [0.22, -2.0], [0.46, 30.0], [120, 160]
R_ON, R_OFF = 0.375, 0.425


def seeds(start):
    """OuterUS round-1 seeds (barostat, integrator)."""
    return 20261108 + (start == "L"), 20261108 + 100 * (start == "L")


def build(rep: int, frame: int, baro_seed: int):
    """-> dict(system, topology, positions (nm, list), box (nm, 3x3 list)). Same as OuterUS ami_opes.make_system."""
    import mdtraj as md
    import openmm as mm
    import openmm.app as app
    import openmm.unit as unit
    d = RUNS / f"rep{rep}"
    w = json.loads(WIN1D.read_text())
    system = mm.XmlSerializer.deserialize((d / "system_native.xml").read_text())
    baro = mm.MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 25)
    baro.setRandomNumberSeed(int(baro_seed))
    system.addForce(baro)
    fb = w["flat_bottom"]
    r = mm.CustomCentroidBondForce(2, "0.5*kfb*step(d-rfb)*(d-rfb)^2; d=distance(g1,g2)")
    r.addGlobalParameter("kfb", float(fb["k_kj_mol_nm2"]))
    r.addGlobalParameter("rfb", float(fb["radius_nm"]))
    r.addGroup([int(i) for i in fb["group_a"]], [1.0] * len(fb["group_a"]))
    r.addGroup([int(i) for i in fb["group_b"]], [1.0] * len(fb["group_b"]))
    r.addBond([0, 1], [])
    r.setUsesPeriodicBoundaryConditions(True)
    r.setForceGroup(0)
    system.addForce(r)
    top = app.PDBxFile(str(d / "topology.cif")).topology
    fr = md.load_frame(str(d / "pre_equilibration.dcd"), int(frame), top=str(d / "topology.cif"))
    assert fr.n_atoms == system.getNumParticles() == N_ATOMS
    return {"system": system, "topology": top, "positions": fr.xyz[0].astype(float).tolist(),
            "box": fr.unitcell_vectors[0].astype(float).tolist()}


def make_system(config):
    """openmm-ES system_loader (config.extra["system_params"] = {rep, frame, seed})."""
    p = config.extra["system_params"]
    return build(int(p["rep"]), int(p["frame"]), int(p["seed"]))


def atoms(start: str):
    """-> (water O, ligand heavy, trajectory atoms), checked against the topology as in OuterUS."""
    import mdtraj as md
    rep, _ = STARTS[start]
    top = md.load_topology(str(RUNS / f"rep{rep}" / "topology.cif"))
    lig = [a.index for a in top.atoms if a.residue.name == "MOL" and a.element.symbol != "H"]
    wat = [a.index for a in top.atoms if a.residue.name == "HOH" and a.name == "O"]
    names = [(top.atom(i).residue.name, top.atom(i).residue.resSeq, top.atom(i).name) for i in LEU434]
    assert names == [("LEU", 434, "N"), ("LEU", 434, "CG")], names
    assert len(lig) == 21 and len(wat) == 33781, (len(lig), len(wat))
    w = json.loads(WIN1D.read_text())
    traj = sorted(set(w["traj_atoms"]) | {9911, 9912})   # ligand + pocket heavy atoms + structural Cl- / Na+
    return wat, lig, traj


def ours_config(start: str, backend: str, checkpoint_every: int = 20, traj_every: int = 5000,
                neighbor_list: bool = True):
    """api.Job config: OuterUS round 1 + run.force_backend (+ hydration neighbour list on the MOLINK leg)."""
    rep, frame = STARTS[start]
    baro_seed, seed = seeds(start)
    wat, lig, traj = atoms(start)
    run = {"platform": "CUDA", "precision": "mixed", "segment_steps": PACE, "checkpoint_every": checkpoint_every,
           "temperature_K": TEMP, "friction_per_ps": 1.0, "timestep_ps": 0.002, "seed": seed,
           "minimize": {"tolerance": 10.0, "max_steps": 200},
           "trajectory": {"every_steps": traj_every, "atoms": traj, "file": "traj.dcd"},
           "force_backend": backend}
    if backend == "molink" and neighbor_list:
        run["hydration_neighbor_list"] = True
    return {
        "system_loader": "sert_case:make_system",
        "system_params": {"rep": rep, "frame": frame, "seed": baro_seed},
        "cvs": [{"name": "dleu", "kind": "distance", "atoms": LEU434},
                {"name": "nw", "kind": "hydration", "atoms": [wat, lig], "r_on": R_ON, "r_off": R_OFF}],
        "biases": [{"name": "op", "kind": "opes_metad", "cvs": ["dleu", "nw"], "sigma": SIGMA, "barrier": BARRIER,
                    "pace": PACE, "temperature": TEMP, "grid_min": GRID_MIN, "grid_max": GRID_MAX,
                    "grid_bin": GRID_BIN}],
        "sidecar": {"method": "opes", "update_stride": 1},
        "run": run,
    }


def plumed_input(start: str, outdir: str, state_stride: int, restart: bool) -> str:
    """PLUMED 2.10 input for the same CVs + OPES_METAD (hydration from matrix actions, as
    experiments/2026-11-10_molink_hydration/hyd_plumed.py, checked there against numpy / TorchForce)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-11-10_molink_hydration"))
    from hyd_plumed import hydration_lines
    wat, lig, _ = atoms(start)
    o = Path(outdir)
    lines = ["RESTART" if restart else "",
             f"dleu: DISTANCE ATOMS={LEU434[0] + 1},{LEU434[1] + 1}"]
    lines += hydration_lines("nw", wat, lig, R_ON, R_OFF)
    st = f" STATE_RFILE={o / 'STATE'}" if restart else ""
    lines.append(f"op: OPES_METAD ARG=dleu,nw PACE={PACE} BARRIER={BARRIER!r} TEMP={TEMP!r} "
                 f"SIGMA={SIGMA[0]!r},{SIGMA[1]!r} FILE={o / 'KERNELS'} FMT=%.10g "
                 f"STATE_WFILE={o / 'STATE'} STATE_WSTRIDE={state_stride}" + st)
    lines.append(f"PRINT ARG=dleu,nw,op.bias STRIDE={PACE} FILE={o / 'COLVAR'} FMT=%.8g")
    return "\n".join(l for l in lines if l) + "\n"
