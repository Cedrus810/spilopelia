"""Phase 0 path A (OpenMM_ES_Plan_v0.3.md §10): TorchForce zero bias / harmonic distance / torsion restraint.

Bias terms (one TorchForce module, global parameters k1 r1 k2 r2 kt t0 in that order):
  d1 = min-image |CA(8) - water O(1408)|  (cross-molecule; needs MIC, see smoke 4)
  d2 = |ACE.CH3(1) - NME.C(18)|           (intramolecular)
  phi = torsion(4,6,8,14)
  U = 0.5*k1*(d1-r1)^2 + 0.5*k2*(d2-r2)^2 + 0.5*kt*wrap(phi-t0)^2
References: native CustomBondForce(PBC)/CustomTorsionForce with the same global parameters; `plumed driver`
(DISTANCE/TORSION + RESTRAINT, --dump-forces) on the same coordinates (the coordinates OpenMM gets are re-read from the
xyz text PLUMED reads, so both see identical inputs).
Checks:
  A  per-term and combined energy/forces: torch vs native (mixed, double), torch vs plumed (double)
  B  zero-bias TorchForce: DeterministicForces trajectory bitwise equal to no-TorchForce run (graphs on/off)
  C  setParameter under CUDA Graphs: after each switch, E/F vs native at the new parameters; step-level timeline
     X (graphs on) vs Y (graphs off) vs Ylag (graphs off, switched one step late), DeterministicForces
Tolerances: same rule as G0 (RESULTS.md there): tol = 10 x noise(native mixed vs native double); double floor 1e4*eps64*max|Q|.
"""
import json
import math
import os
import subprocess
import time

T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:7.1f}s] {msg}", flush=True)


log("START")
import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u
import torch
from openmmtorch import TorchForce

OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(OUT, "..", ".."))
DATA = "/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/openmmtools/data/alanine-dipeptide-explicit"
KJ = u.kilojoule_per_mole
KJNM = u.kilojoule_per_mole / u.nanometer
EPS64 = float(np.finfo(np.float64).eps)
KF = 10.0
PI = math.pi
TWO_PI = 2 * math.pi
CUDA = mm.Platform.getPlatformByName("CUDA")
prmtop = app.AmberPrmtopFile(os.path.join(DATA, "alanine-dipeptide.prmtop"))
inpcrd = app.AmberInpcrdFile(os.path.join(DATA, "alanine-dipeptide.crd"))
BOX = inpcrd.boxVectors
BOXNP = np.array([[v.x, v.y, v.z] for v in BOX.value_in_unit(u.nanometer)])
D1, D2, PHI = (8, 1408), (1, 18), [4, 6, 8, 14]
PNAMES = ["k1", "r1", "k2", "r2", "kt", "t0"]
PSETS = [dict(k1=500.0, r1=0.50, k2=300.0, r2=0.60, kt=200.0, t0=-1.2),
         dict(k1=800.0, r1=0.80, k2=100.0, r2=0.45, kt=350.0, t0=2.9),    # t0 near the branch cut
         dict(k1=200.0, r1=0.35, k2=600.0, r2=0.70, kt=50.0, t0=-3.0)]
atoms = list(prmtop.topology.atoms())
log("atoms: " + ", ".join(f"{i}:{atoms[i].residue.name}.{atoms[i].name}" for i in sorted(set(D1 + D2 + tuple(PHI)))))
RESULTS = {}


# ---------------------------------------------------------------- torch modules
@torch.jit.script
def dihedral(p: torch.Tensor) -> torch.Tensor:
    b0 = p[1] - p[0]
    b1 = p[2] - p[1]
    b2 = p[3] - p[2]
    c12 = torch.linalg.cross(b1, b2)
    return torch.atan2(torch.linalg.norm(b1) * torch.dot(b0, c12), torch.dot(torch.linalg.cross(b0, b1), c12))


@torch.jit.script
def mic(d: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
    d = d - box[2] * torch.floor(d[2] / box[2, 2] + 0.5)
    d = d - box[1] * torch.floor(d[1] / box[1, 1] + 0.5)
    return d - box[0] * torch.floor(d[0] / box[0, 0] + 0.5)


class Restraints(torch.nn.Module):
    """terms: bit 1 = d1, bit 2 = d2, bit 4 = phi (so one class serves per-term and combined tests)."""

    def __init__(self, terms: int):
        super().__init__()
        self.terms = terms
        self.register_buffer("tidx", torch.tensor(PHI, dtype=torch.long))

    def forward(self, positions: torch.Tensor, boxvectors: torch.Tensor, k1: torch.Tensor, r1: torch.Tensor,
                k2: torch.Tensor, r2: torch.Tensor, kt: torch.Tensor, t0: torch.Tensor) -> torch.Tensor:
        e = torch.zeros((), dtype=positions.dtype, device=positions.device)
        if self.terms & 1:
            d1 = torch.linalg.norm(mic(positions[1408] - positions[8], boxvectors))
            e = e + 0.5 * k1 * (d1 - r1) ** 2
        if self.terms & 2:
            d2 = torch.linalg.norm(positions[18] - positions[1])
            e = e + 0.5 * k2 * (d2 - r2) ** 2
        if self.terms & 4:
            dt = torch.remainder(dihedral(positions.index_select(0, self.tidx)) - t0 + math.pi, 2 * math.pi) - math.pi
            e = e + 0.5 * kt * dt ** 2
        return e


class Zero(torch.nn.Module):
    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return 0.0 * positions.sum()


def torch_force(terms, graphs, ps):
    f = TorchForce(torch.jit.script(Restraints(terms)))
    f.setUsesPeriodicBoundaryConditions(True)
    for n in PNAMES:
        f.addGlobalParameter(n, ps[n])
    if graphs:
        f.setProperty("useCUDAGraphs", "true")
    return f


def native_forces(terms, ps):
    out = []
    if terms & 1:
        f = mm.CustomBondForce("0.5*k1*(r-r1)^2"); f.addGlobalParameter("k1", ps["k1"]); f.addGlobalParameter("r1", ps["r1"])
        f.addBond(*D1, []); f.setUsesPeriodicBoundaryConditions(True); out.append(f)
    if terms & 2:
        f = mm.CustomBondForce("0.5*k2*(r-r2)^2"); f.addGlobalParameter("k2", ps["k2"]); f.addGlobalParameter("r2", ps["r2"])
        f.addBond(*D2, []); out.append(f)
    if terms & 4:
        f = mm.CustomTorsionForce(f"0.5*kt*dd^2; dd = dt - {TWO_PI}*floor((dt+{PI})/{TWO_PI}); dt = theta - t0")
        f.addGlobalParameter("kt", ps["kt"]); f.addGlobalParameter("t0", ps["t0"]); f.addTorsion(*PHI, []); out.append(f)
    return out


def context(forces, prec, det=False, group=1):
    s = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    for f in forces:
        f.setForceGroup(group); s.addForce(f)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(20261015)
    props = {"Precision": prec}
    if det:
        props["DeterministicForces"] = "true"
    ctx = mm.Context(s, integ, CUDA, props)
    ctx.setPeriodicBoxVectors(*BOX)
    return ctx, integ


def EF(ctx, pos, group=1):
    ctx.setPositions(pos * u.nanometer)
    st = ctx.getState(getEnergy=True, getForces=True, groups={group})
    return st.getPotentialEnergy().value_in_unit(KJ), np.array(st.getForces(asNumpy=True).value_in_unit(KJNM), dtype=np.float64)


# ---------------------------------------------------------------- frames: G0 frames, written to xyz and re-read
frames0 = np.load(os.path.join(ROOT, "experiments", "2026-10-15_G0", "frames.npy"))
pdir = os.path.join(OUT, "plumed"); os.makedirs(pdir, exist_ok=True)
with open(os.path.join(pdir, "frames.xyz"), "w") as fh:
    for f in frames0:
        fh.write(f"{len(f)}\n{BOXNP[0, 0]:.10f} {BOXNP[1, 1]:.10f} {BOXNP[2, 2]:.10f}\n")
        for x in f:
            fh.write(f"X {x[0]:.12f} {x[1]:.12f} {x[2]:.12f}\n")
frames = []
with open(os.path.join(pdir, "frames.xyz")) as fh:
    lines = fh.read().split("\n")
n = len(frames0[0]); k = 0
while k + 2 < len(lines) and lines[k].strip():
    frames.append(np.array([[float(v) for v in l.split()[1:4]] for l in lines[k + 2:k + 2 + n]])); k += n + 2
frames = np.array(frames)
NF = len(frames)
log(f"{NF} frames re-read from xyz (max rounding vs npy {np.abs(frames - frames0).max():.1e} nm)")

# ---------------------------------------------------------------- A: per-term and combined, torch vs native vs plumed
TERMS = {"d1(cross-mol, MIC)": 1, "d2(intra)": 2, "phi": 4, "combined": 7}


def run_plumed(ps):
    with open(os.path.join(pdir, "plumed.dat"), "w") as fh:
        fh.write(f"d1: DISTANCE ATOMS={D1[0] + 1},{D1[1] + 1}\n")
        fh.write(f"d2: DISTANCE ATOMS={D2[0] + 1},{D2[1] + 1}\n")
        fh.write(f"phi: TORSION ATOMS={','.join(str(i + 1) for i in PHI)}\n")
        fh.write(f"r1: RESTRAINT ARG=d1 AT={ps['r1']} KAPPA={ps['k1']}\n")
        fh.write(f"r2: RESTRAINT ARG=d2 AT={ps['r2']} KAPPA={ps['k2']}\n")
        fh.write(f"rt: RESTRAINT ARG=phi AT={ps['t0']} KAPPA={ps['kt']}\n")
        fh.write("PRINT ARG=d1,d2,phi,r1.bias,r2.bias,rt.bias FILE=COLVAR FMT=%.15e\n")
    for f in ("COLVAR", "forces.dat"):
        if os.path.exists(os.path.join(pdir, f)):
            os.remove(os.path.join(pdir, f))
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(ROOT, "plumed4dev", "lib"))
    r = subprocess.run([os.path.join(ROOT, "plumed4dev", "bin", "plumed"), "driver", "--ixyz", "frames.xyz", "--plumed", "plumed.dat",
                        "--dump-forces", "forces.dat", "--dump-forces-fmt", "%.15e"], cwd=pdir, env=env, capture_output=True, text=True)
    open(os.path.join(pdir, "driver.log"), "w").write(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"plumed driver rc={r.returncode}")
    cv = np.loadtxt(os.path.join(pdir, "COLVAR"), comments="#")
    fl = open(os.path.join(pdir, "forces.dat")).read().split("\n")
    F, k = [], 0
    while k < len(fl) and fl[k].strip():
        nat = int(fl[k]); F.append(np.array([[float(v) for v in l.split()[1:4]] for l in fl[k + 2:k + 2 + nat]])); k += nat + 2
    return cv, np.array(F)


ps = PSETS[0]
cvp, Fp = run_plumed(ps)
Ep = cvp[:, 4] + cvp[:, 5] + cvp[:, 6]
log(f"plumed: {len(cvp)} frames; d1 range [{cvp[:, 1].min():.3f}, {cvp[:, 1].max():.3f}] nm (min image), d2 [{cvp[:, 2].min():.3f}, {cvp[:, 2].max():.3f}]")
A = {}
for label, terms in TERMS.items():
    res = {}
    for prec in ("mixed", "double"):
        ct, _ = context([torch_force(terms, True, ps)], prec)
        cn, _ = context(native_forces(terms, ps), prec)
        res[prec] = {"T": [EF(ct, f) for f in frames], "N": [EF(cn, f) for f in frames]}
        del ct, cn
    g = lambda p, w, i: np.array([x[i] for x in res[p][w]])
    Emax = np.abs(g("double", "N", 0)).max(); Fmax = np.abs(g("double", "N", 1)).max()
    nE = np.abs(g("mixed", "N", 0) - g("double", "N", 0)).max(); nF = np.abs(g("mixed", "N", 1) - g("double", "N", 1)).max()
    tol = {"mixed": (KF * nE, KF * nF), "double": (1e4 * EPS64 * Emax, 1e4 * EPS64 * Fmax)}
    row = {"Emax": Emax, "Fmax": Fmax, "noise_mixed": (nE, nF)}
    ok = True
    for prec in ("mixed", "double"):
        dE = np.abs(g(prec, "T", 0) - g(prec, "N", 0)).max(); dF = np.abs(g(prec, "T", 1) - g(prec, "N", 1)).max()
        row[f"{prec} T-N"] = (dE, dF, tol[prec]); ok &= dE <= tol[prec][0] and dF <= tol[prec][1]
    msg = f"  A {label:20s} |E|max={Emax:9.3f} |F|max={Fmax:9.2f} noise(mixed) E {nE:.1e} F {nF:.1e} | " + " ".join(
        f"{p}: dE {row[f'{p} T-N'][0]:.1e}/{tol[p][0]:.1e} dF {row[f'{p} T-N'][1]:.1e}/{tol[p][1]:.1e}" for p in ("mixed", "double"))
    if terms == 7:  # plumed: total bias energy and per-atom forces, double
        dEp = np.abs(g("double", "T", 0) - Ep).max(); dFp = np.abs(g("double", "T", 1) - Fp).max()
        dEpn = np.abs(g("double", "N", 0) - Ep).max(); dFpn = np.abs(g("double", "N", 1) - Fp).max()
        row["double T-plumed"] = (dEp, dFp); row["double N-plumed"] = (dEpn, dFpn)
        ok &= dEp <= tol["double"][0] and dFp <= tol["double"][1]
        msg += f" | plumed: T dE {dEp:.1e} dF {dFp:.1e}; N dE {dEpn:.1e} dF {dFpn:.1e} (tol {tol['double'][0]:.1e}/{tol['double'][1]:.1e})"
    row["pass"] = bool(ok)
    log(msg + ("  OK" if ok else "  FAIL"))
    A[label] = row
RESULTS["A"] = A

# ---------------------------------------------------------------- B: zero bias does not perturb dynamics
B = {}
for graphs in (True, False):
    zf = TorchForce(torch.jit.script(Zero()))
    if graphs:
        zf.setProperty("useCUDAGraphs", "true")
    cz, iz = context([zf], "mixed", det=True)
    c0, i0 = context([], "mixed", det=True)
    ez, fz = EF(cz, frames[0]); EF(c0, frames[0])  # identical call sequence on both contexts: an extra setPositions
    for c in (cz, c0):                              # alone changes a DeterministicForces trajectory (diagB2.py)
        c.setPositions(frames[0] * u.nanometer); c.setVelocitiesToTemperature(300 * u.kelvin, 3)
    iz.step(500); i0.step(500)
    dp = np.abs(cz.getState(getPositions=True).getPositions(asNumpy=True)._value - c0.getState(getPositions=True).getPositions(asNumpy=True)._value).max()
    B[f"graphs={'on' if graphs else 'off'}"] = {"E_zero": ez, "maxF_zero": float(np.abs(fz).max()), "max_dpos_500_steps": float(dp)}
    log(f"  B zero bias graphs={graphs}: E={ez}, max|F|={np.abs(fz).max()}, after 500 steps max|pos - pos(no TorchForce)| = {dp:.1e} nm")
    del cz, c0
RESULTS["B"] = B

# ---------------------------------------------------------------- C: setParameter under graphs
C = {"single_point": [], "timeline": []}
ct, it = context([torch_force(7, True, PSETS[0])], "mixed")
cn, _ = context(native_forces(7, PSETS[0]), "mixed")
ct.setPositions(frames[0] * u.nanometer); ct.setVelocitiesToTemperature(300 * u.kelvin, 5)
tolE, tolF = A["combined"]["mixed T-N"][2]
for m, ps in enumerate(PSETS):
    if m:
        for c in (ct, cn):
            for n_ in PNAMES:
                c.setParameter(n_, ps[n_])
    it.step(200)
    pos = ct.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    et, ft = EF(ct, pos); en, fn = EF(cn, pos)
    ct.setPositions(pos * u.nanometer)
    C["single_point"].append({"set": m, "dE": abs(et - en), "dF": float(np.abs(ft - fn).max()), "E": et})
    log(f"  C set {m}: after setParameter + 200 steps (graphs on): E torch {et:.6f} native {en:.6f} dE {abs(et - en):.1e} (tol {tolE:.1e}), "
        f"dF {np.abs(ft - fn).max():.1e} (tol {tolF:.1e})")
del ct, cn


def mk(graphs):
    c, i = context([torch_force(7, graphs, PSETS[0])], "mixed", det=True)
    c.setPositions(frames[0] * u.nanometer); c.setVelocitiesToTemperature(300 * u.kelvin, 9)
    return c, i


(X, iX), (Y, iY), (YL, iYL) = mk(True), mk(False), mk(False)
P = lambda c: c.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
for m in range(6):
    ps = PSETS[m % 3]
    if m:
        for n_ in PNAMES:
            X.setParameter(n_, ps[n_]); Y.setParameter(n_, ps[n_])
        iYL.step(1)
        for n_ in PNAMES:
            YL.setParameter(n_, ps[n_])
    iX.step(50); iY.step(50); iYL.step(49 if m else 50)
    px, py, pyl = P(X), P(Y), P(YL)
    row = {"segment": m, "X-Y": float(np.abs(px - py).max()), "X-Ylag": float(np.abs(px - pyl).max())}
    C["timeline"].append(row)
    log(f"  C timeline seg {m} (set {m % 3}): max|X(graphs on)-Y(graphs off)| = {row['X-Y']:.1e}  max|X-Ylag| = {row['X-Ylag']:.1e}")
RESULTS["C"] = C


def conv(o):
    if isinstance(o, dict):
        return {k: conv(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [conv(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


json.dump(conv(RESULTS), open(os.path.join(OUT, "pathA_results.json"), "w"), indent=1)
log("END")
