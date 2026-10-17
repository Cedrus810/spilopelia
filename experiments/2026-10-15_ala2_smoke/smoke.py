"""Phase 0 smoke on ala2 (explicit, PME) — v0.3 §10 path A + G0 (path B) feasibility.

Not the full G0: only "does it run, are numbers sane". Tolerances are NOT decided here
(v0.3 §11); differences are just reported.
"""
import math
import os
import sys
import time

T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:7.1f}s] {msg}", flush=True)


log("START")
import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u

log("importing torch / openmmtorch ...")
import torch
from openmmtorch import TorchForce

log(f"torch {torch.__version__}  cuda={torch.cuda.is_available()}  openmm {mm.__version__}")

DATA = os.path.join(os.path.dirname(__import__("openmmtools").__file__), "data", "alanine-dipeptide-explicit")
OUT = os.path.dirname(os.path.abspath(__file__))
KJ = u.kilojoule_per_mole
KJNM = u.kilojoule_per_mole / u.nanometer

# ---------------------------------------------------------------- system
prmtop = app.AmberPrmtopFile(os.path.join(DATA, "alanine-dipeptide.prmtop"))
inpcrd = app.AmberInpcrdFile(os.path.join(DATA, "alanine-dipeptide.crd"))
atoms = list(prmtop.topology.atoms())
N = len(atoms)


def find(res_idx, name):
    for a in atoms:
        if a.residue.index == res_idx and a.name == name:
            return a.index
    raise KeyError((res_idx, name))


PHI = [find(0, "C"), find(1, "N"), find(1, "CA"), find(1, "C")]
PSI = [find(1, "N"), find(1, "CA"), find(1, "C"), find(2, "N")]
log(f"N atoms = {N}; phi atoms {PHI}; psi atoms {PSI}; box = {inpcrd.boxVectors}")


def base_system():
    s = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer,
                            constraints=app.HBonds)
    for f in s.getForces():
        f.setForceGroup(0)
    return s


# ---------------------------------------------------------------- torch modules
@torch.jit.script
def dihedral(p: torch.Tensor) -> torch.Tensor:
    # IUPAC convention: atan2(|b1| b0.(b1 x b2), (b0 x b1).(b1 x b2)), b0 = p1 - p0
    b0 = p[1] - p[0]
    b1 = p[2] - p[1]
    b2 = p[3] - p[2]
    c12 = torch.linalg.cross(b1, b2)
    y = torch.linalg.norm(b1) * torch.dot(b0, c12)
    x = torch.dot(torch.linalg.cross(b0, b1), c12)
    return torch.atan2(y, x)


class HarmonicTorsion(torch.nn.Module):  # path A: CV + bias in one module, k/s0 global params
    def __init__(self, idx):
        super().__init__()
        self.register_buffer("idx", torch.tensor(idx, dtype=torch.long))

    def forward(self, positions: torch.Tensor, k: torch.Tensor, s0: torch.Tensor) -> torch.Tensor:
        s = dihedral(positions.index_select(0, self.idx))
        d = torch.remainder(s - s0 + math.pi, 2 * math.pi) - math.pi
        return 0.5 * k * d * d


class TorsionCV(torch.nn.Module):  # path B: energy == CV value (rad)
    def __init__(self, idx):
        super().__init__()
        self.register_buffer("idx", torch.tensor(idx, dtype=torch.long))

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return dihedral(positions.index_select(0, self.idx))


class ProbeDtype(torch.nn.Module):
    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        code = 64.0 if positions.dtype == torch.float64 else (32.0 if positions.dtype == torch.float32 else -1.0)
        dev = 1000.0 if positions.is_cuda else 0.0
        return torch.tensor(code + dev, dtype=positions.dtype, device=positions.device) + 0.0 * positions.sum()


class ProbeN(torch.nn.Module):
    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return torch.tensor(float(positions.shape[0]), dtype=positions.dtype, device=positions.device) + 0.0 * positions.sum()


class ProbeParams(torch.nn.Module):
    def forward(self, positions: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a * 1000.0 + b + 0.0 * positions.sum()


class ProbeBox(torch.nn.Module):
    def forward(self, positions: torch.Tensor, boxvectors: torch.Tensor) -> torch.Tensor:
        # encode shape + diagonal: 100*rows + cols + 1e-3*sum(diag) is ambiguous; return trace only,
        # shape is checked separately via ProbeBoxShape
        return torch.trace(boxvectors) + 0.0 * positions.sum()


class ProbeBoxShape(torch.nn.Module):
    def forward(self, positions: torch.Tensor, boxvectors: torch.Tensor) -> torch.Tensor:
        return torch.tensor(float(boxvectors.shape[0] * 10 + boxvectors.shape[1]), dtype=positions.dtype,
                            device=positions.device) + 0.0 * positions.sum()


def tf(module, group, pbc=False, params=(), cuda_graphs=False):
    f = TorchForce(torch.jit.script(module))
    f.setForceGroup(group)
    f.setUsesPeriodicBoundaryConditions(pbc)
    for name, val in params:
        f.addGlobalParameter(name, val)
    if cuda_graphs:
        f.setProperty("useCUDAGraphs", "true")
    return f


def native_harmonic_torsion(group, k, s0):
    f = mm.CustomTorsionForce("0.5*k*dt^2; dt=min(d, 2*3.141592653589793-d); d=abs(theta-theta0)")
    f.addGlobalParameter("k", k)
    f.addGlobalParameter("theta0", s0)
    f.addTorsion(*PHI, [])
    f.setForceGroup(group)
    return f


def make_context(system, precision="mixed"):
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
    plat = mm.Platform.getPlatformByName("CUDA")
    ctx = mm.Context(system, integ, plat, {"Precision": precision})
    ctx.setPositions(inpcrd.positions)
    ctx.setPeriodicBoxVectors(*inpcrd.boxVectors)
    return ctx, integ


def E(ctx, g):
    return ctx.getState(getEnergy=True, groups={g}).getPotentialEnergy().value_in_unit(KJ)


def F(ctx, g):
    return ctx.getState(getForces=True, groups={g}).getForces(asNumpy=True).value_in_unit(KJNM)


def np_dihedral(pos, idx):
    p = pos[idx].astype(np.float64)
    b0, b1, b2 = p[1] - p[0], p[2] - p[1], p[3] - p[2]
    c12 = np.cross(b1, b2)
    return math.atan2(np.linalg.norm(b1) * np.dot(b0, c12), np.dot(np.cross(b0, b1), c12))


results = {}

# ---------------------------------------------------------------- 1. probes
log("== 1. probes: dtype/device, N, global-param order, box format")
for prec in ("mixed", "double"):
    s = base_system()
    s.addForce(tf(ProbeDtype(), 10))
    s.addForce(tf(ProbeN(), 11))
    s.addForce(tf(ProbeParams(), 12, params=[("a", 3.0), ("b", 7.0)]))
    s.addForce(tf(ProbeBox(), 13, pbc=True))
    s.addForce(tf(ProbeBoxShape(), 14, pbc=True))
    ctx, _ = make_context(s, prec)
    box = np.array([v.value_in_unit(u.nanometer) for v in inpcrd.boxVectors])
    log(f"  [{prec}] dtype/device code = {E(ctx, 10):.1f}  (64/32 = float64/float32, +1000 = CUDA)")
    log(f"  [{prec}] positions.shape[0] = {E(ctx, 11):.0f}  (system N = {N})")
    log(f"  [{prec}] a*1000+b = {E(ctx, 12):.3f}  (a=3, b=7 → 3007 means params passed in addGlobalParameter order)")
    ctx.setParameter("a", 5.0)
    log(f"  [{prec}] after setParameter(a=5): {E(ctx, 12):.3f}  (expect 5007)")
    log(f"  [{prec}] boxvectors shape code = {E(ctx, 14):.0f} (33 = 3x3); trace = {E(ctx, 13):.6f}  (box trace = {np.trace(box):.6f})")
    del ctx

# ---------------------------------------------------------------- 2. path A vs native
log("== 2. path A: TorchForce harmonic torsion vs native CustomTorsionForce (static, same positions)")
K, S0 = 200.0, -1.2
s = base_system()
s.addForce(tf(HarmonicTorsion(PHI), 1, params=[("k", K), ("s0", S0)]))
s.addForce(native_harmonic_torsion(2, K, S0))
ctx, integ = make_context(s, "mixed")
integ.step(500)  # move off the crystal structure
pos = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
phi = np_dihedral(pos, PHI)
dphi = (phi - S0 + math.pi) % (2 * math.pi) - math.pi
Et, En, Ea = E(ctx, 1), E(ctx, 2), 0.5 * K * dphi ** 2
Ft, Fn = F(ctx, 1), F(ctx, 2)
log(f"  phi(numpy f64) = {phi:.6f} rad")
log(f"  E torch = {Et:.8f}  E native = {En:.8f}  E analytic(f64) = {Ea:.8f} kJ/mol")
log(f"  |E torch - native| = {abs(Et - En):.3e};  |E torch - analytic| = {abs(Et - Ea):.3e}")
dF = np.abs(Ft - Fn)
log(f"  max|F torch - F native| = {dF.max():.3e} kJ/mol/nm  (max|F native| = {np.abs(Fn).max():.3e});"
    f" nonzero rows torch: {np.flatnonzero(np.abs(Ft).sum(1) > 0).tolist()}")
ctx.setParameter("s0", 0.5)
ctx.setParameter("theta0", 0.5)
log(f"  after setParameter(s0=theta0=0.5): E torch = {E(ctx, 1):.8f}  E native = {E(ctx, 2):.8f}")
del ctx

# ---------------------------------------------------------------- 3. CUDA graphs + setParameter
log("== 3. path A with useCUDAGraphs=true: does setParameter still take effect?")
s = base_system()
s.addForce(tf(HarmonicTorsion(PHI), 1, params=[("k", K), ("s0", S0)], cuda_graphs=True))
s.addForce(native_harmonic_torsion(2, K, S0))
ctx, integ = make_context(s, "mixed")
integ.step(200)
log(f"  E torch = {E(ctx, 1):.8f}  E native = {E(ctx, 2):.8f}")
for new in (0.5, 2.0):
    ctx.setParameter("s0", new)
    ctx.setParameter("theta0", new)
    integ.step(50)
    log(f"  s0=theta0={new}: after 50 steps E torch = {E(ctx, 1):.8f}  E native = {E(ctx, 2):.8f}")
del ctx

# ---------------------------------------------------------------- 4. path B (G0 feasibility)
log("== 4. path B: TorchForce(CV) -> CustomCVForce -> Continuous1DFunction table")
A, NGRID = 10.0, 361
grid_x = np.linspace(-math.pi, math.pi, NGRID)


def grid_for(s0):
    v = A * (1 - np.cos(grid_x - s0))
    v[-1] = v[0]
    return v


s = base_system()
cvf = mm.CustomCVForce("table(phi)")
cvf.addCollectiveVariable("phi", tf(TorsionCV(PHI), 0))
table = mm.Continuous1DFunction(grid_for(S0).tolist(), -math.pi, math.pi, True)
cvf.addTabulatedFunction("table", table)
cvf.setForceGroup(3)
s.addForce(cvf)
nat = mm.CustomTorsionForce("A*(1-cos(theta-theta0))")
nat.addGlobalParameter("A", A)
nat.addGlobalParameter("theta0", S0)
nat.addTorsion(*PHI, [])
nat.setForceGroup(4)
s.addForce(nat)
try:
    ctx, integ = make_context(s, "mixed")
    integ.step(500)
    log("  context created and 500 steps integrated: OK")
    pos = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    phi = np_dihedral(pos, PHI)
    cv = cvf.getCollectiveVariableValues(ctx)[0]
    log(f"  CV via getCollectiveVariableValues = {cv:.8f}; numpy f64 = {phi:.8f}; diff = {abs(cv - phi):.3e}")
    Eb, En = E(ctx, 3), E(ctx, 4)
    log(f"  E table = {Eb:.8f}  E native A(1-cos) = {En:.8f}  analytic = {A * (1 - math.cos(phi - S0)):.8f};"
        f" |table-native| = {abs(Eb - En):.3e}")
    Fb, Fn = F(ctx, 3), F(ctx, 4)
    log(f"  max|F table - F native| = {np.abs(Fb - Fn).max():.3e}  (max|F native| = {np.abs(Fn).max():.3e})")
    # central finite difference of group-3 energy along each Cartesian component of phi atoms
    h = 1e-4
    fd_err = []
    base_pos = pos.copy()
    for a in PHI:
        for c in range(3):
            pp = base_pos.copy(); pp[a, c] += h
            ctx.setPositions(pp * u.nanometer); ep = E(ctx, 3)
            pm = base_pos.copy(); pm[a, c] -= h
            ctx.setPositions(pm * u.nanometer); em = E(ctx, 3)
            fd_err.append(abs(-(ep - em) / (2 * h) - Fb[a, c]))
    ctx.setPositions(base_pos * u.nanometer)
    log(f"  finite difference (h={h} nm, mixed precision): max|F_fd - F_table| = {max(fd_err):.3e}")
    # commit a new grid at a step boundary
    t = time.time()
    table.setFunctionParameters(grid_for(0.5).tolist(), -math.pi, math.pi)
    cvf.updateParametersInContext(ctx)
    t_upd = time.time() - t
    ctx.setParameter("theta0", 0.5)
    Eb2, En2 = E(ctx, 3), E(ctx, 4)
    log(f"  after commit s0=0.5 (updateParametersInContext {1e3 * t_upd:.2f} ms): E table = {Eb2:.8f}"
        f"  E native = {En2:.8f}  |diff| = {abs(Eb2 - En2):.3e}")
    integ.step(100)
    log(f"  100 steps after commit: E table = {E(ctx, 3):.8f}  E native = {E(ctx, 4):.8f}")
    del ctx
except Exception as e:  # report, don't hide
    log(f"  PATH B FAILED: {type(e).__name__}: {e}")

# ---------------------------------------------------------------- 5. rough timing (2080 Ti, informational)
log("== 5. rough ms/step on this GPU (2080 Ti; informational only, not a perf conclusion)")


def timed(label, extra):
    s = base_system()
    for f in extra():
        s.addForce(f)
    ctx, integ = make_context(s, "mixed")
    integ.step(300)
    ctx.getState(getEnergy=True)
    n = 3000
    t = time.time()
    integ.step(n)
    ctx.getState(getEnergy=True)
    dt = time.time() - t
    log(f"  {label:<38s} {1e3 * dt / n:7.4f} ms/step  ({n * 0.002 / dt * 86400 / 1000:7.1f} ns/day)")
    del ctx


def pathB():
    c = mm.CustomCVForce("table(phi)")
    c.addCollectiveVariable("phi", tf(TorsionCV(PHI), 0))
    c.addTabulatedFunction("table", mm.Continuous1DFunction(grid_for(S0).tolist(), -math.pi, math.pi, True))
    c.setForceGroup(3)
    return [c]


timed("OpenMM only", lambda: [])
timed("+ native CustomTorsionForce", lambda: [native_harmonic_torsion(2, K, S0)])
timed("+ path A TorchForce", lambda: [tf(HarmonicTorsion(PHI), 1, params=[("k", K), ("s0", S0)])])
timed("+ path A TorchForce + CUDA graphs", lambda: [tf(HarmonicTorsion(PHI), 1, params=[("k", K), ("s0", S0)], cuda_graphs=True)])
timed("+ path B CustomCVForce(TorchForce)", pathB)

log("END")
