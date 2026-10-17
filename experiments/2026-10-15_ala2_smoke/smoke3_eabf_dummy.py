"""Smoke 3 (v0.3.1 §7.3 ②-a prerequisites):
  Q1  CustomExternalForce (on a dummy particle) as a CV inside CustomCVForce, with TorchForce CV s(R)
  Q2  dummy particle vs HBond constraints / PME / MonteCarloBarostat / CMMotionRemover
Variants for lambda: "single" (lam = x of one dummy) and "pair" (lam = x1 - x0, two dummies bonded with k=0
so the barostat treats them as one molecule).
Smoke only: differences are reported, no pass/fail thresholds.
"""
import math
import os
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

DATA = "/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/openmmtools/data/alanine-dipeptide-explicit"
KJ = u.kilojoule_per_mole
KJNM = KJ / u.nanometer
prmtop = app.AmberPrmtopFile(os.path.join(DATA, "alanine-dipeptide.prmtop"))
inpcrd = app.AmberInpcrdFile(os.path.join(DATA, "alanine-dipeptide.crd"))
PHI = [4, 6, 8, 14]
TWO_PI = 2 * math.pi


@torch.jit.script
def dihedral(p: torch.Tensor) -> torch.Tensor:
    b0 = p[1] - p[0]
    b1 = p[2] - p[1]
    b2 = p[3] - p[2]
    c12 = torch.linalg.cross(b1, b2)
    return torch.atan2(torch.linalg.norm(b1) * torch.dot(b0, c12), torch.dot(torch.linalg.cross(b0, b1), c12))


class TorsionCV(torch.nn.Module):
    def __init__(self, idx):
        super().__init__()
        self.register_buffer("idx", torch.tensor(idx, dtype=torch.long))

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return dihedral(positions.index_select(0, self.idx))


def build(variant, kappa, lam_mass, barostat=False, graphs=True):
    s = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    n0 = s.getNumParticles()
    nb = [f for f in s.getForces() if isinstance(f, mm.NonbondedForce)][0]
    has_cmm = any(isinstance(f, mm.CMMotionRemover) for f in s.getForces())
    ndum = 1 if variant == "single" else 2
    dummies = []
    for _ in range(ndum):
        dummies.append(s.addParticle(lam_mass))
        nb.addParticle(0.0, 0.1, 0.0)  # no charge, no LJ
    # keep dummies' y/z bounded (weak, irrelevant to lam)
    yz = mm.CustomExternalForce("0.5*100*((y-1.5)^2+(z-1.5)^2)")
    for d in dummies:
        yz.addParticle(d, [])
    yz.setForceGroup(6)
    s.addForce(yz)
    if variant == "pair":
        bond = mm.HarmonicBondForce()
        bond.addBond(dummies[0], dummies[1], 0.0, 0.0)  # k=0: only makes them one "molecule"
        bond.setForceGroup(6)
        s.addForce(bond)
    # CVs
    sf = TorchForce(torch.jit.script(TorsionCV(PHI)))
    if graphs:
        sf.setProperty("useCUDAGraphs", "true")
    if variant == "single":
        lamf = mm.CustomExternalForce("x")
        lamf.addParticle(dummies[0], [])
    else:
        lamf = mm.CustomCompoundBondForce(2, "x2-x1")
        lamf.addBond(dummies, [])
    cvf = mm.CustomCVForce(f"0.5*kappa*d^2 + table(lam); d = ds - {TWO_PI}*floor((ds+{math.pi})/{TWO_PI}); ds = s - lam")
    cvf.addGlobalParameter("kappa", kappa)
    cvf.addCollectiveVariable("s", sf)
    cvf.addCollectiveVariable("lam", lamf)
    tab = mm.Continuous1DFunction([0.0] * 121, -math.pi, math.pi, True)
    cvf.addTabulatedFunction("table", tab)
    cvf.setForceGroup(3)
    s.addForce(cvf)
    if barostat:
        s.addForce(mm.MonteCarloBarostat(1 * u.bar, 300 * u.kelvin, 25))
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
    ctx = mm.Context(s, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    pos = list(inpcrd.positions.value_in_unit(u.nanometer))
    phi0 = -1.2
    if variant == "single":
        pos.append(mm.Vec3(phi0, 1.5, 1.5))
    else:
        pos.append(mm.Vec3(1.0, 1.5, 1.5))
        pos.append(mm.Vec3(1.0 + phi0, 1.5, 1.5))
    ctx.setPositions(pos * u.nanometer)
    ctx.setPeriodicBoxVectors(*inpcrd.boxVectors)
    return s, ctx, integ, cvf, tab, dummies, n0, has_cmm


def E(ctx, g):
    return ctx.getState(getEnergy=True, groups={g}).getPotentialEnergy().value_in_unit(KJ)


def wrap(d):
    return d - TWO_PI * math.floor((d + math.pi) / TWO_PI)


# ------------------------------------------------------------ Q1
for variant in ("single", "pair"):
    log(f"== Q1 [{variant}] CustomExternalForce/CompoundBond lam as CV next to TorchForce s; graphs on")
    try:
        KAPPA = 500.0
        s, ctx, integ, cvf, tab, dum, n0, has_cmm = build(variant, KAPPA, 50.0)
        log(f"  context OK; particles {s.getNumParticles()} (system {n0} + {len(dum)} dummies); CMMotionRemover present: {has_cmm}")
        integ.step(500)
        sv, lv = cvf.getCollectiveVariableValues(ctx)
        st = ctx.getState(getPositions=True)
        p = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        lam_np = p[dum[0], 0] if variant == "single" else p[dum[1], 0] - p[dum[0], 0]
        log(f"  CV s = {sv:.6f}  lam = {lv:.6f}  (lam from positions = {lam_np:.6f}, diff {abs(lv - lam_np):.2e})")
        e3, ea = E(ctx, 3), 0.5 * KAPPA * wrap(sv - lv) ** 2
        log(f"  E coupling = {e3:.8f}  analytic = {ea:.8f}  diff {abs(e3 - ea):.2e}")
        F = ctx.getState(getForces=True, groups={3}).getForces(asNumpy=True).value_in_unit(KJNM)
        dEdlam = -KAPPA * wrap(sv - lv)
        f_lam = F[dum[0], 0] if variant == "single" else F[dum[1], 0]
        log(f"  force on lam particle (x) = {f_lam:.6f}  analytic -dE/dlam = {-dEdlam:.6f}")
        nz = np.flatnonzero(np.abs(F).sum(1) > 0).tolist()
        log(f"  particles with nonzero coupling force: {nz}")
        # FD on all particles that carry force, x/y/z
        h = 1e-4
        base = p.copy(); errs = []
        for a in nz:
            for c in range(3):
                pp = base.copy(); pp[a, c] += h; ctx.setPositions(pp * u.nanometer); ep = E(ctx, 3)
                pm = base.copy(); pm[a, c] -= h; ctx.setPositions(pm * u.nanometer); em = E(ctx, 3)
                errs.append(abs(-(ep - em) / (2 * h) - F[a, c]))
        ctx.setPositions(base * u.nanometer)
        log(f"  FD (h={h}): max|F_fd - F| = {max(errs):.3e}  (max|F| = {np.abs(F).max():.3e})")
        # table(lam) on: commit a nonzero grid, energy should include it
        xs = np.linspace(-math.pi, math.pi, 121); g = 5.0 * (1 - np.cos(xs)); g[-1] = g[0]
        tab.setFunctionParameters(g.tolist(), -math.pi, math.pi); cvf.updateParametersInContext(ctx)
        e3b = E(ctx, 3)
        log(f"  after table commit: E = {e3b:.6f}  expected ≈ {ea + 5.0 * (1 - math.cos(lv)):.6f}")
        integ.step(5000)
        sv, lv = cvf.getCollectiveVariableValues(ctx)
        log(f"  +5000 steps NVT OK: s = {sv:.4f} lam = {lv:.4f} wrap(s-lam) = {wrap(sv - lv):.4f}")
        del ctx
    except Exception as e:
        log(f"  FAILED: {type(e).__name__}: {e}")

# ------------------------------------------------------------ Q2a: dummy changes nothing for the real system
log("== Q2a dummy vs PME/constraints: real-system energy with and without dummies (same positions)")
s_ref = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
ctx_ref = mm.Context(s_ref, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
ctx_ref.setPositions(inpcrd.positions); ctx_ref.setPeriodicBoxVectors(*inpcrd.boxVectors)
e_ref = E(ctx_ref, 0)
F_ref = ctx_ref.getState(getForces=True, groups={0}).getForces(asNumpy=True).value_in_unit(KJNM)
for variant in ("single", "pair"):
    s, ctx, integ, cvf, tab, dum, n0, _ = build(variant, 0.0, 50.0)
    e0 = E(ctx, 0)
    F0 = ctx.getState(getForces=True, groups={0}).getForces(asNumpy=True).value_in_unit(KJNM)
    log(f"  [{variant}] group-0 E with dummies = {e0:.6f}  without = {e_ref:.6f}  diff {abs(e0 - e_ref):.3e};"
        f" max|dF| real atoms {np.abs(F0[:n0] - F_ref).max():.3e}; |F| on dummies {np.abs(F0[n0:]).max():.3e}")
    log(f"  [{variant}] constraints in system: {s.getNumConstraints()} (dummies constrained? "
        f"{any(set(s.getConstraintParameters(i)[:2]) & set(dum) for i in range(s.getNumConstraints()))})")
    del ctx
del ctx_ref

# ------------------------------------------------------------ Q2b: barostat scaling of lam
log("== Q2b MonteCarloBarostat (freq 25): does a box change move lam? kappa=0, lam mass 1e7 amu (frozen-ish)")
for variant in ("single", "pair"):
    try:
        s, ctx, integ, cvf, tab, dum, n0, _ = build(variant, 0.0, 1e7, barostat=True)
        integ.step(200)
        prev_box = ctx.getState().getPeriodicBoxVectors()[0][0].value_in_unit(u.nanometer)
        prev_lam = cvf.getCollectiveVariableValues(ctx)[1]
        n_change, jumps_lam, jumps_box, quiet = 0, [], [], []
        for _ in range(1000):
            integ.step(1)
            box = ctx.getState().getPeriodicBoxVectors()[0][0].value_in_unit(u.nanometer)
            lam = cvf.getCollectiveVariableValues(ctx)[1]
            if box != prev_box:
                n_change += 1
                jumps_lam.append(lam / prev_lam - 1); jumps_box.append(box / prev_box - 1)
            else:
                quiet.append(abs(lam - prev_lam))
            prev_box, prev_lam = box, lam
        jl, jb = np.array(jumps_lam), np.array(jumps_box)
        log(f"  [{variant}] box changes: {n_change}/1000 steps")
        if n_change:
            log(f"  [{variant}] at box changes: rel. lam change mean|.| = {np.abs(jl).mean():.3e}; rel. box change mean|.| = {np.abs(jb).mean():.3e};"
                f" corr = {np.corrcoef(jl, jb)[0, 1] if n_change > 2 else float('nan'):.3f}")
        log(f"  [{variant}] steps without box change: mean|dlam| = {np.mean(quiet):.3e}")
        del ctx
    except Exception as e:
        log(f"  [{variant}] FAILED: {type(e).__name__}: {e}")
log("END")
