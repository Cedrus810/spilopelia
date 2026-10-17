"""G0 (OpenMM_ES_Plan_v0.3.md §10): path B = TorchForce CV(s) -> CustomCVForce -> Continuous{1,2,3}DFunction table.

Items (all on CUDA, openmm_dev):
  1  Context builds and integrates (1D/2D/3D; mixed/double; CUDA Graphs on/off).
  2  getCollectiveVariableValues == standalone TorchForce energy == numpy float64 (and == native CustomTorsionForce CV).
  3  bias force == -(dV/ds) ds/dR: vs native path B (CustomTorsionForce CVs, same table), vs numpy+scipy periodic spline (1D),
     vs central finite differences of the path-B energy (double precision, Richardson-type error estimate).
  4  a) right after setFunctionParameters + updateParametersInContext (no step), energy/forces use the new grid
        (items 2/3 re-checked on version 1, and the change is shown to be >> tolerance);
     b) step-level timeline: DeterministicForces; X = commit via table update at segment boundaries, Y = same bias
        sequence via setParameter weights (w_k * t_k), Ylag = Y switched one step late (negative control),
        X2 = X repeated (determinism control). Expect X == Y (to the X/X2 level) and X != Ylag.

Tolerance rule (§11; global rule §8): tol = KF x measured noise of the reference implementation at that precision.
  mixed : noise = max |Q_native(mixed) - Q_native(double)|           (float32 rounding of this quantity, this system)
  double: noise = max |Q_native(double) - Q_numpy|  (1D, CV values), floor 1e4*eps64*max|Q| when no independent ref
  KF = 10: two float32 implementations differ by up to ~2x the single-implementation noise, and the max over a finite
  frame sample underestimates the tail; real defects (sign, index, chain rule, stale table) are O(|Q|), reported as
  relative values so the margin is visible.
FD: |F - FD(h/2)| <= KF*|FD(h)-FD(h/2)| + 1e3*eps64*max(|E|,1)/(h/2)   (Richardson truncation estimate + rounding).

Also recorded (not gating): commit time vs grid size; ms/step for base / native A / torch A / native B / torch B (1-3 CVs).
2080 Ti numbers are dev reference only (§12).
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
from scipy.interpolate import CubicSpline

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
CVATOMS = {"phi": [4, 6, 8, 14], "psi": [6, 8, 14, 16], "omg": [8, 14, 16, 18]}
NAMES = ["phi", "psi", "omg"]
NGRID = {1: 121, 2: 121, 3: 41}
RESULTS = {}

atoms = list(prmtop.topology.atoms())
log("CV atoms: " + "; ".join(f"{n}={[f'{i}:{atoms[i].residue.name}.{atoms[i].name}' for i in CVATOMS[n]]}" for n in NAMES))
log(f"versions: openmm {mm.__version__}, torch {torch.__version__}, GPU {torch.cuda.get_device_name(0)}")


# ---------------------------------------------------------------- CV definitions
@torch.jit.script
def dihedral(p: torch.Tensor) -> torch.Tensor:
    b0 = p[1] - p[0]
    b1 = p[2] - p[1]
    b2 = p[3] - p[2]
    c12 = torch.linalg.cross(b1, b2)
    return torch.atan2(torch.linalg.norm(b1) * torch.dot(b0, c12), torch.dot(torch.linalg.cross(b0, b1), c12))


class Torsion(torch.nn.Module):
    def __init__(self, idx):
        super().__init__()
        self.register_buffer("idx", torch.tensor(idx, dtype=torch.long))

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return dihedral(positions.index_select(0, self.idx))


def tors_np(p):
    b0, b1, b2 = p[1] - p[0], p[2] - p[1], p[3] - p[2]
    c12 = np.cross(b1, b2)
    return math.atan2(np.linalg.norm(b1) * np.dot(b0, c12), np.dot(np.cross(b0, b1), c12))


def tors_grad_np(p):
    """Analytic d(phi)/d(r_i..r_l), Blondel-Karplus / GROMACS form, IUPAC sign. Checked against FD below."""
    rij, rkj, rkl = p[0] - p[1], p[2] - p[1], p[2] - p[3]
    m, n = np.cross(rij, rkj), np.cross(rkj, rkl)
    nkj2 = np.dot(rkj, rkj); nkj = math.sqrt(nkj2)
    gi = nkj / np.dot(m, m) * m
    gl = -nkj / np.dot(n, n) * n
    a, b = np.dot(rij, rkj) / nkj2, np.dot(rkl, rkj) / nkj2
    gj = (a - 1) * gi - b * gl
    gk = (b - 1) * gl - a * gi
    return np.array([gi, gj, gk, gl])


def wrapd(d):
    return (np.asarray(d) + PI) % TWO_PI - PI


# ---------------------------------------------------------------- bias versions
def V(v, dim, *s):
    a, b, c = 10.0 * (1 + 0.3 * v), 0.7 * v - 0.4, 1.1 * v + 0.2
    out = a * np.cos(s[0] - b) + 0.5 * a * np.cos(2 * s[0] - c) + 3.0 * np.sin(3 * s[0])
    if dim >= 2:
        out = out + 8.0 * np.cos(s[1] + b) + 4.0 * np.cos(s[0] + s[1] - c)
    if dim >= 3:
        out = out + 6.0 * np.cos(s[2] - 0.3 * v) + 2.0 * np.sin(s[1] - s[2] + b)
    return out


def grid(v, dim, n=None):
    n = n or NGRID[dim]
    x = np.linspace(-PI, PI, n)
    if dim == 1:
        g = V(v, 1, x); g[-1] = g[0]
        return g
    m = np.meshgrid(*([x] * dim), indexing="ij")
    g = V(v, dim, *m)
    for ax in range(dim):  # exact periodic faces
        sl_last = [slice(None)] * dim; sl_last[ax] = -1
        sl_first = [slice(None)] * dim; sl_first[ax] = 0
        g[tuple(sl_last)] = g[tuple(sl_first)]
    return g.flatten(order="F")  # index i + nx*j (+ nx*ny*k)


def make_table(dim, vals, n=None):
    n = n or NGRID[dim]
    vals = list(map(float, vals))
    if dim == 1:
        return mm.Continuous1DFunction(vals, -PI, PI, True)
    if dim == 2:
        return mm.Continuous2DFunction(n, n, vals, -PI, PI, -PI, PI, True)
    return mm.Continuous3DFunction(n, n, n, vals, -PI, PI, -PI, PI, -PI, PI, True)


def set_table(tab, dim, vals, n=None):
    n = n or NGRID[dim]
    vals = list(map(float, vals))
    if dim == 1:
        tab.setFunctionParameters(vals, -PI, PI)
    elif dim == 2:
        tab.setFunctionParameters(n, n, vals, -PI, PI, -PI, PI)
    else:
        tab.setFunctionParameters(n, n, n, vals, -PI, PI, -PI, PI, -PI, PI)


# ---------------------------------------------------------------- builders
def cv_force(name, impl, graphs):
    if impl == "torch":
        f = TorchForce(torch.jit.script(Torsion(CVATOMS[name])))
        if graphs:
            f.setProperty("useCUDAGraphs", "true")
    else:
        f = mm.CustomTorsionForce("theta"); f.addTorsion(*CVATOMS[name], [])
    return f


def build(dim, impl, prec, graphs=True, version=0, standalone=False, det=False, weights=False, n=None, bias=True):
    s = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    names = NAMES[:dim]
    cvf, tabs = None, []
    if bias:
        args = ",".join(names)
        if weights:
            cvf = mm.CustomCVForce("+".join(f"w{k}*t{k}({args})" for k in range(3)))
            for k in range(3):
                cvf.addGlobalParameter(f"w{k}", 1.0 if k == version else 0.0)
                tabs.append(make_table(dim, grid(k, dim, n), n)); cvf.addTabulatedFunction(f"t{k}", tabs[-1])
        else:
            cvf = mm.CustomCVForce(f"t({args})")
            tabs.append(make_table(dim, grid(version, dim, n), n)); cvf.addTabulatedFunction("t", tabs[-1])
        for nm in names:
            cvf.addCollectiveVariable(nm, cv_force(nm, impl, graphs))
        cvf.setForceGroup(1); s.addForce(cvf)
    if standalone:
        for k, nm in enumerate(names):
            f = cv_force(nm, "torch", graphs); f.setForceGroup(10 + k); s.addForce(f)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(20261015)
    props = {"Precision": prec}
    if det:
        props["DeterministicForces"] = "true"
    ctx = mm.Context(s, integ, CUDA, props)
    ctx.setPeriodicBoxVectors(*BOX)
    return {"ctx": ctx, "integ": integ, "cvf": cvf, "tabs": tabs, "dim": dim, "names": names, "system": s}


def evaluate(B, pos):
    ctx = B["ctx"]
    ctx.setPositions(pos * u.nanometer)
    s = np.array(B["cvf"].getCollectiveVariableValues(ctx))
    st = ctx.getState(getEnergy=True, getForces=True, groups={1})
    E = st.getPotentialEnergy().value_in_unit(KJ)
    F = np.array(st.getForces(asNumpy=True).value_in_unit(KJNM), dtype=np.float64)
    stf = None
    if B["system"].getNumForces() > 0 and any(B["system"].getForce(i).getForceGroup() >= 10 for i in range(B["system"].getNumForces())):
        stf = np.array([ctx.getState(getEnergy=True, groups={10 + k}).getPotentialEnergy().value_in_unit(KJ) for k in range(B["dim"])])
    return s, stf, E, F


# ---------------------------------------------------------------- frames
def make_frames():
    path = os.path.join(OUT, "frames.npy")
    if os.path.exists(path):
        log(f"frames: reuse {path}")
        return np.load(path)
    frames = []
    for phi0 in (None, 1.0, PI):
        s = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
        if phi0 is not None:
            r = mm.CustomTorsionForce(f"0.5*500*d^2; d = dt - {TWO_PI}*floor((dt+{PI})/{TWO_PI}); dt = theta - {phi0}")
            r.addTorsion(*CVATOMS["phi"], []); s.addForce(r)
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(7)
        ctx = mm.Context(s, integ, CUDA, {"Precision": "mixed"})
        ctx.setPositions(inpcrd.positions); ctx.setPeriodicBoxVectors(*BOX)
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 7)
        integ.step(2000)
        for _ in range(7):
            integ.step(500)
            frames.append(ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer))
        del ctx
    frames = np.array(frames, dtype=np.float64)
    np.save(path, frames)
    return frames


frames = make_frames()
NF = len(frames)
s_np = np.array([[tors_np(f[CVATOMS[n]]) for n in NAMES] for f in frames])
g_np = np.array([[tors_grad_np(f[CVATOMS[n]]) for n in NAMES] for f in frames])  # NF x 3 x 4 x 3
log(f"frames: {NF}; phi range [{s_np[:, 0].min():.3f}, {s_np[:, 0].max():.3f}], psi [{s_np[:, 1].min():.3f}, {s_np[:, 1].max():.3f}], "
    f"omg [{s_np[:, 2].min():.3f}, {s_np[:, 2].max():.3f}]")

# self-check of the numpy gradient vs numpy FD (float64, h=1e-6 nm)
fd_err = 0.0
for f in frames[:3]:
    for n in NAMES:
        p = f[CVATOMS[n]].copy(); ga = tors_grad_np(p)
        for a in range(4):
            for c in range(3):
                pp, pm = p.copy(), p.copy(); pp[a, c] += 1e-6; pm[a, c] -= 1e-6
                fd_err = max(fd_err, abs(wrapd(tors_np(pp) - tors_np(pm)) / 2e-6 - ga[a, c]))
log(f"numpy torsion gradient vs numpy FD: max abs err {fd_err:.2e} rad/nm (|grad| ~ {np.abs(g_np).max():.1f})")
RESULTS["numpy_grad_selfcheck"] = fd_err


def numpy_bias_1d(v):
    x = np.linspace(-PI, PI, NGRID[1])
    cs = CubicSpline(x, grid(v, 1), bc_type="periodic")
    E = cs(s_np[:, 0]); dV = cs(s_np[:, 0], 1)
    F = np.zeros_like(frames)
    for i in range(NF):
        F[i, CVATOMS["phi"]] = -dV[i] * g_np[i, 0]
    return E, F


# ---------------------------------------------------------------- items 2, 3, 4a
TCFG = [("mixed", True), ("mixed", False), ("double", True), ("double", False)]


def fd_check(B, dim):
    """Central FD of the group-1 energy wrt CV-atom coordinates, h and h/2, double precision context."""
    h = 1e-4
    union = sorted(set(sum((CVATOMS[n] for n in NAMES[:dim]), [])))
    worst_ratio, worst_rel = 0.0, 0.0
    ctx = B["ctx"]

    def E_at(pos):
        ctx.setPositions(pos * u.nanometer)
        return ctx.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(KJ)

    for fi in range(NF):
        pos = frames[fi].copy()
        _, _, E0, F = evaluate(B, pos)
        fmax = np.abs(F).max()
        for a in union:
            for c in range(3):
                vals = {}
                for hh in (h, h / 2):
                    pp, pm = pos.copy(), pos.copy(); pp[a, c] += hh; pm[a, c] -= hh
                    vals[hh] = -(E_at(pp) - E_at(pm)) / (2 * hh)
                est = abs(vals[h] - vals[h / 2])
                floor = 1e3 * EPS64 * max(abs(E0), 1.0) / (h / 2)
                err = abs(F[a, c] - vals[h / 2])
                worst_ratio = max(worst_ratio, err / (KF * est + floor))
                worst_rel = max(worst_rel, err / fmax)
    return worst_ratio, worst_rel


def run_eval(dim):
    log(f"==== dim {dim}: building contexts")
    T = {cfg: build(dim, "torch", cfg[0], cfg[1], standalone=True) for cfg in TCFG}
    N = {p: build(dim, "native", p, False) for p in ("mixed", "double")}
    R = {}
    for v in (0, 1):
        if v == 1:  # item 4a: commit version 1 everywhere, then evaluate with no step in between
            tc = []
            for B in list(T.values()) + list(N.values()):
                set_table(B["tabs"][0], dim, grid(1, dim))
                t = time.perf_counter(); B["cvf"].updateParametersInContext(B["ctx"]); tc.append(1e3 * (time.perf_counter() - t))
            log(f"  committed version 1 to all contexts; updateParametersInContext ms: {np.round(tc, 3).tolist()}")
        ev = {}
        for key, B in [(("T",) + c, T[c]) for c in TCFG] + [(("N", p), N[p]) for p in N]:
            out = [evaluate(B, f) for f in frames]
            ev[key] = dict(s=np.array([o[0] for o in out]), stf=None if out[0][1] is None else np.array([o[1] for o in out]),
                           E=np.array([o[2] for o in out]), F=np.array([o[3] for o in out]))
        R[v] = ev
    sref = s_np[:, :dim]
    rep = {}
    for v in (0, 1):
        ev = R[v]
        Emax = np.abs(ev[("N", "double")]["E"]).max(); Fmax = np.abs(ev[("N", "double")]["F"]).max()
        noise = {
            "s": {"mixed": np.abs(wrapd(ev[("N", "mixed")]["s"] - sref)).max(), "double": np.abs(wrapd(ev[("N", "double")]["s"] - sref)).max()},
            "E": {"mixed": np.abs(ev[("N", "mixed")]["E"] - ev[("N", "double")]["E"]).max()},
            "F": {"mixed": np.abs(ev[("N", "mixed")]["F"] - ev[("N", "double")]["F"]).max()},
        }
        if dim == 1:
            Enp, Fnp = numpy_bias_1d(v)
            noise["E"]["double"] = np.abs(ev[("N", "double")]["E"] - Enp).max()
            noise["F"]["double"] = np.abs(ev[("N", "double")]["F"] - Fnp).max()
        else:
            noise["E"]["double"] = 0.0; noise["F"]["double"] = 0.0
        floors = {"s": 1e4 * EPS64 * PI, "E": 1e4 * EPS64 * Emax, "F": 1e4 * EPS64 * Fmax}
        tol = {q: {p: max(KF * noise[q][p], floors[q] if p == "double" else 0.0) for p in ("mixed", "double")} for q in noise}
        checks = {}
        for cfg in TCFG:
            p = cfg[0]; e = ev[("T",) + cfg]; key = f"{p}/graphs={'on' if cfg[1] else 'off'}"
            d = {
                "s_cv-numpy": np.abs(wrapd(e["s"] - sref)).max(),
                "s_standalone-numpy": np.abs(wrapd(e["stf"] - sref)).max(),
                "s_cv-native": np.abs(wrapd(e["s"] - ev[("N", p)]["s"])).max(),
                "E-native": np.abs(e["E"] - ev[("N", p)]["E"]).max(),
                "F-native": np.abs(e["F"] - ev[("N", p)]["F"]).max(),
            }
            lim = {"s_cv-numpy": tol["s"][p], "s_standalone-numpy": tol["s"][p], "s_cv-native": 2 * tol["s"][p],
                   "E-native": tol["E"][p], "F-native": tol["F"][p]}
            if dim == 1 and p == "double":
                d["E-numpy_spline"] = np.abs(e["E"] - Enp).max(); lim["E-numpy_spline"] = tol["E"][p]
                d["F-numpy_spline"] = np.abs(e["F"] - Fnp).max(); lim["F-numpy_spline"] = tol["F"][p]
            nonCV = np.ones(len(frames[0]), bool); nonCV[sorted(set(sum((CVATOMS[n] for n in NAMES[:dim]), [])))] = False
            d["F_nonCV_atoms_max"] = np.abs(e["F"][:, nonCV]).max(); lim["F_nonCV_atoms_max"] = 0.0
            checks[key] = {k: (float(d[k]), float(lim[k]), bool(d[k] <= lim[k])) for k in d}
        rep[f"v{v}"] = {"noise": {q: {p: float(x) for p, x in noise[q].items()} for q in noise},
                        "tol": {q: {p: float(x) for p, x in tol[q].items()} for q in tol},
                        "scale": {"Emax": float(Emax), "Fmax": float(Fmax)}, "checks": checks}
        log(f"  [v{v}] noise s={noise['s']}  E={noise['E']}  F={noise['F']}  |E|max={Emax:.3f} |F|max={Fmax:.3f}")
        for key, c in checks.items():
            bad = [k for k, x in c.items() if not x[2]]
            log(f"  [v{v}] {key:22s} " + "  ".join(f"{k}={x[0]:.2e}/{x[1]:.1e}" for k, x in c.items()) + ("  OK" if not bad else f"  FAIL {bad}"))
    # 4a discriminating: change between v0 and v1 vs tolerance
    chg = {}
    for cfg in TCFG:
        p = cfg[0]
        dE = np.abs(R[1][("T",) + cfg]["E"] - R[0][("T",) + cfg]["E"]).max()
        dF = np.abs(R[1][("T",) + cfg]["F"] - R[0][("T",) + cfg]["F"]).max()
        chg[f"{p}/graphs={'on' if cfg[1] else 'off'}"] = {"dE_v1_v0": float(dE), "tolE": rep["v1"]["tol"]["E"][p], "dF_v1_v0": float(dF), "tolF": rep["v1"]["tol"]["F"][p]}
    rep["commit_change"] = chg
    log(f"  4a change v0->v1 (should be >> tol): " + "; ".join(f"{k}: dE={x['dE_v1_v0']:.2f} (tol {x['tolE']:.1e}), dF={x['dF_v1_v0']:.2f} (tol {x['tolF']:.1e})" for k, x in chg.items()))
    # item 3 FD (double contexts; still on version 1)
    fd = {}
    for cfg in (("double", True), ("double", False)):
        ratio, rel = fd_check(T[cfg], dim)
        fd[f"double/graphs={'on' if cfg[1] else 'off'}"] = {"worst_err_over_limit": ratio, "worst_rel_err": rel, "pass": ratio <= 1.0}
        log(f"  FD double graphs={cfg[1]}: worst |F-FD|/limit = {ratio:.3f} (pass <= 1), worst |F-FD|/max|F| = {rel:.2e}")
    rep["fd"] = fd
    for B in list(T.values()) + list(N.values()):
        del B["ctx"]
    return rep


# ---------------------------------------------------------------- item 1
def run_integrate(dim):
    out = {}
    for prec, graphs in TCFG:
        B = build(dim, "torch", prec, graphs)
        ctx = B["ctx"]; ctx.setPositions(frames[0] * u.nanometer); ctx.setVelocitiesToTemperature(300 * u.kelvin, 3)
        ok, emin, emax = True, 1e30, -1e30
        for _ in range(10):
            B["integ"].step(200)
            e = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(KJ)
            ok &= bool(np.isfinite(e)); emin, emax = min(emin, e), max(emax, e)
        s = list(B["cvf"].getCollectiveVariableValues(ctx))
        key = f"{prec}/graphs={'on' if graphs else 'off'}"
        out[key] = {"finite_2000_steps": ok, "PE_range": [emin, emax], "cv_end": s}
        log(f"  item1 dim {dim} {key}: 2000 steps finite={ok}, PE [{emin:.1f}, {emax:.1f}], CV end {np.round(s, 3).tolist()}")
        del ctx
    return out


# ---------------------------------------------------------------- item 4b
def run_timeline(dim, graphs, nseg=6, n=50):
    def mk(weights):
        B = build(dim, "torch", "mixed", graphs, det=True, weights=weights)
        B["ctx"].setPositions(frames[0] * u.nanometer); B["ctx"].setVelocitiesToTemperature(300 * u.kelvin, 11)
        return B

    X, X2, Y, YL = mk(False), mk(False), mk(True), mk(True)

    def commit(B, ver):
        set_table(B["tabs"][0], dim, grid(ver, dim)); B["cvf"].updateParametersInContext(B["ctx"])

    def switch(B, ver):
        for k in range(3):
            B["ctx"].setParameter(f"w{k}", 1.0 if k == ver else 0.0)

    def P(B):
        return B["ctx"].getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)

    rows = []
    for m in range(nseg):
        ver = m % 3
        if m > 0:
            commit(X, ver); commit(X2, ver); switch(Y, ver)
            YL["integ"].step(1); switch(YL, ver)  # negative control: one step late
        X["integ"].step(n); X2["integ"].step(n); Y["integ"].step(n)
        YL["integ"].step(n - 1 if m > 0 else n)
        px, px2, py, pyl = P(X), P(X2), P(Y), P(YL)
        rows.append({"segment": m, "version": ver, "X-X2": float(np.abs(px - px2).max()), "X-Y": float(np.abs(px - py).max()),
                     "X-Ylag": float(np.abs(px - pyl).max())})
        log(f"  4b dim {dim} graphs={graphs} seg {m} (v{ver}, steps {(m + 1) * n}): max|X-X2|={rows[-1]['X-X2']:.2e}  "
            f"max|X-Y|={rows[-1]['X-Y']:.2e}  max|X-Ylag|={rows[-1]['X-Ylag']:.2e}")
    for B in (X, X2, Y, YL):
        del B["ctx"]
    return rows


# ---------------------------------------------------------------- PLUMED driver (CV values; Phase 0 item, not part of G0)
def run_plumed():
    d = os.path.join(OUT, "plumed")
    os.makedirs(d, exist_ok=True)
    box = np.array([[v.x, v.y, v.z] for v in BOX.value_in_unit(u.nanometer)])
    with open(os.path.join(d, "frames.xyz"), "w") as fh:
        for f in frames:
            fh.write(f"{len(f)}\n{box[0, 0]:.10f} {box[1, 1]:.10f} {box[2, 2]:.10f}\n")
            for x in f:
                fh.write(f"X {x[0]:.12f} {x[1]:.12f} {x[2]:.12f}\n")
    with open(os.path.join(d, "plumed.dat"), "w") as fh:
        for n in NAMES:
            fh.write(f"{n}: TORSION ATOMS={','.join(str(i + 1) for i in CVATOMS[n])}\n")
        fh.write("PRINT ARG=phi,psi,omg FILE=COLVAR FMT=%.15f\n")
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(ROOT, "plumed4dev", "lib"))
    r = subprocess.run([os.path.join(ROOT, "plumed4dev", "bin", "plumed"), "driver", "--ixyz", "frames.xyz", "--plumed", "plumed.dat"],
                       cwd=d, env=env, capture_output=True, text=True)
    with open(os.path.join(d, "driver.log"), "w") as fh:
        fh.write(r.stdout + r.stderr)
    if r.returncode != 0:
        log(f"  plumed driver FAILED rc={r.returncode}; see plumed/driver.log")
        return {"ok": False}
    cv = np.loadtxt(os.path.join(d, "COLVAR"), comments="#")[:, 1:4]
    diff = np.abs(wrapd(cv - s_np)).max()
    log(f"  plumed driver TORSION vs numpy (float64, {NF} frames x 3 CVs): max |diff| = {diff:.2e} rad")
    return {"ok": True, "max_abs_diff_rad": float(diff)}


# ---------------------------------------------------------------- recorded timings (not gating)
def run_timing():
    out = {"commit_ms": {}, "ms_per_step": {}}
    for dim, ns in ((1, (121, 361, 1441)), (2, (61, 121, 241)), (3, (21, 41, 61))):
        for n in ns:
            B = build(dim, "torch", "mixed", True, n=n)
            B["ctx"].setPositions(frames[0] * u.nanometer); B["integ"].step(10)
            ts = []
            for r in range(11):
                set_table(B["tabs"][0], dim, grid(r % 3, dim, n), n)
                t = time.perf_counter(); B["cvf"].updateParametersInContext(B["ctx"])
                B["ctx"].getState(getEnergy=True, groups={1}); ts.append(1e3 * (time.perf_counter() - t))
            out["commit_ms"][f"{dim}D n={n}"] = {"first": ts[0], "median_rest": float(np.median(ts[1:]))}
            log(f"  commit {dim}D n={n} ({n ** dim} pts): first {ts[0]:.2f} ms, median of next 10 {np.median(ts[1:]):.2f} ms (incl. one energy eval)")
            del B["ctx"]

    def timeit(label, B, nsteps=2000):
        ctx = B["ctx"]; ctx.setPositions(frames[0] * u.nanometer); ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
        B["integ"].step(300); ctx.getState(getEnergy=True)
        t = time.perf_counter(); B["integ"].step(nsteps); ctx.getState(getEnergy=True); dt = time.perf_counter() - t
        out["ms_per_step"][label] = 1e3 * dt / nsteps
        log(f"  {label:40s} {1e3 * dt / nsteps:7.4f} ms/step")
        del ctx

    timeit("base (no bias)", build(1, "torch", "mixed", bias=False))
    # path A, 1 CV: A(1-cos(phi-phi0)), native and torch
    s = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    f = mm.CustomTorsionForce("10*(1-cos(theta+1.2))"); f.addTorsion(*CVATOMS["phi"], []); s.addForce(f)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
    ctx = mm.Context(s, integ, CUDA, {"Precision": "mixed"}); ctx.setPeriodicBoxVectors(*BOX)
    timeit("native path A 1 CV", {"ctx": ctx, "integ": integ})

    class TorsA(torch.nn.Module):
        def __init__(self, idx):
            super().__init__()
            self.register_buffer("idx", torch.tensor(idx, dtype=torch.long))

        def forward(self, positions: torch.Tensor) -> torch.Tensor:
            return 10.0 * (1.0 - torch.cos(dihedral(positions.index_select(0, self.idx)) + 1.2))

    s = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    f = TorchForce(torch.jit.script(TorsA(CVATOMS["phi"]))); f.setProperty("useCUDAGraphs", "true"); s.addForce(f)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
    ctx = mm.Context(s, integ, CUDA, {"Precision": "mixed"}); ctx.setPeriodicBoxVectors(*BOX)
    timeit("torch path A 1 CV, graphs on", {"ctx": ctx, "integ": integ})
    for dim in (1, 2, 3):
        timeit(f"native path B {dim} CV", build(dim, "native", "mixed", False))
        timeit(f"torch path B {dim} CV, graphs on", build(dim, "torch", "mixed", True))
        timeit(f"torch path B {dim} CV, graphs off", build(dim, "torch", "mixed", False), nsteps=500)
    return out


# ---------------------------------------------------------------- main
try:
    r = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used", "--format=csv,noheader"], capture_output=True, text=True)
    log(f"GPU load at start: {r.stdout.strip()}")
    RESULTS["gpu_load_start"] = r.stdout.strip()
except Exception:
    pass

RESULTS["item1"] = {}
RESULTS["item234a"] = {}
for dim in (1, 2, 3):
    log(f"==== item 1, dim {dim}")
    RESULTS["item1"][f"{dim}D"] = run_integrate(dim)
    RESULTS["item234a"][f"{dim}D"] = run_eval(dim)
RESULTS["item4b"] = {}
for dim in (1, 2):
    for graphs in (True, False):
        log(f"==== item 4b timeline, dim {dim}, graphs={graphs}")
        RESULTS["item4b"][f"{dim}D/graphs={'on' if graphs else 'off'}"] = run_timeline(dim, graphs)
log("==== PLUMED driver")
RESULTS["plumed"] = run_plumed()
log("==== recorded timings (2080 Ti, dev reference only)")
RESULTS["timing"] = run_timing()
try:
    r = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used", "--format=csv,noheader"], capture_output=True, text=True)
    RESULTS["gpu_load_end"] = r.stdout.strip(); log(f"GPU load at end: {r.stdout.strip()}")
except Exception:
    pass


def conv(o):
    if isinstance(o, dict):
        return {k: conv(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [conv(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


with open(os.path.join(OUT, "g0_results.json"), "w") as fh:
    json.dump(conv(RESULTS), fh, indent=1)
log("END")
