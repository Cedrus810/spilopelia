"""MOLINK Steinhardt q4 / q6 / local_q6 vs `plumed driver` directly (same two-phase method as parity2.py; PLUMED inputs as
tests/plumed_driver/test_steinhardt_plumed.py / test_local_q_plumed.py: SWITCH={CUSTOM <the §1.1 switch>}, our CV built
from PLUMED's own vectors / matrices, a RESTRAINT on it). Frames: 40 random points in an orthorhombic periodic box
(4 frames, as those tests), rounded to float32. Cases: q4a (q4, one group), q6ab (q6, two disjoint groups), lq6 (local_q6).
  python parity_st.py plumed   (181, CPU) -> ref_st.npz ;   python parity_st.py molink   (fulda) -> parity_st.log"""
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "tests"), os.path.join(ROOT, "tests", "plumed_driver")]
from test_steinhardt_plumed import BOX, PLUMED_ROOT, SW, _frames, _switch_expr   # noqa: E402
from test_local_q_plumed import LSW                                               # noqa: E402

EPS64, EPS32 = float(np.finfo(np.float64).eps), float(np.finfo(np.float32).eps)
N, AT, KAPPA = 40, 0.2, 500.0
CASES = {"q4a": (4, False, False), "q6ab": (6, True, False), "lq6": (6, False, True)}


def plumed_text(l, two, loc):
    A, B = (list(range(20)), list(range(20, 40))) if two else (list(range(N)), list(range(N)))
    sp = f"SPECIESA={A[0] + 1}-{A[-1] + 1} SPECIESB={B[0] + 1}-{B[-1] + 1}" if two else f"SPECIES=1-{N}"
    lines = [f"q: Q{l} {sp} SWITCH={{CUSTOM FUNC={_switch_expr(SW)} R_0=1 D_MAX={SW['cutoff']!r} NOSTRETCH}}"]
    if loc:
        lines += [f"lq: LOCAL_Q{l} SPECIES=q SWITCH={{CUSTOM FUNC={_switch_expr(LSW)} R_0=1 D_MAX={LSW['cutoff']!r} NOSTRETCH}}",
                  "nn: OUTER_PRODUCT ARG=q_norm,q_norm", "wn: CUSTOM ARG=lq_cmap,lq_dpmat,nn FUNC=x*y*z PERIODIC=NO",
                  "wd: CUSTOM ARG=lq_cmap,nn FUNC=x*y PERIODIC=NO", "sn: SUM ARG=wn PERIODIC=NO", "sd: SUM ARG=wd PERIODIC=NO"]
    else:
        lines += ["sn: SUM ARG=q_norm PERIODIC=NO", "sd: SUM ARG=q_denom PERIODIC=NO"]
    lines += ["qv: CUSTOM ARG=sn,sd FUNC=x/y PERIODIC=NO", f"b: RESTRAINT ARG=qv AT={AT!r} KAPPA={KAPPA!r}",
              "PRINT ARG=qv,b.bias FILE=COLVAR FMT=%.15e"]
    return "\n".join(lines) + "\n"


def spec(name):
    from om_sampling.cv import resolve
    from om_sampling.spec import BiasSpec, CVSpec
    l, two, loc = CASES[name]
    atoms = (tuple(range(20)), tuple(range(20, 40))) if two else (tuple(range(N)),)
    p = dict(SW, **({"local_" + k: v for k, v in LSW.items()} if loc else {}))
    cvs = resolve([CVSpec("q", ("local_q" if loc else "q") + str(l), atoms, True, p)], n_atoms=N)
    return cvs, [BiasSpec("b", "harmonic", ("q",), {"kappa": [KAPPA], "at": [AT]})]


def plumed():
    from om_sampling.diagnostics.plumed_driver import read_xyz, write_xyz
    out = {}
    for name, (l, two, loc) in CASES.items():
        wd = os.path.join(HERE, f"plumed_st_{name}")
        os.makedirs(wd, exist_ok=True)
        f32 = np.asarray(_frames(N, 200 + l + 10 * two + 20 * loc), dtype=np.float32).astype(np.float64)
        frames = write_xyz(os.path.join(wd, "frames.xyz"), f32, BOX)
        assert np.array_equal(np.asarray(frames, dtype=np.float32).astype(np.float64), f32)
        open(os.path.join(wd, "plumed.dat"), "w").write(plumed_text(l, two, loc))
        for f in ("COLVAR", "forces.dat"):
            if os.path.exists(os.path.join(wd, f)):
                os.remove(os.path.join(wd, f))
        r = subprocess.run([os.path.join(PLUMED_ROOT, "bin", "plumed"), "driver", "--ixyz", "frames.xyz", "--plumed", "plumed.dat",
                            "--dump-forces", "forces.dat", "--dump-forces-fmt", "%.15e"], cwd=wd,
                           env=dict(os.environ, LD_LIBRARY_PATH=os.path.join(PLUMED_ROOT, "lib")), capture_output=True, text=True)
        open(os.path.join(wd, "driver.log"), "w").write(r.stdout + r.stderr)
        assert r.returncode == 0, name
        col = np.atleast_2d(np.loadtxt(os.path.join(wd, "COLVAR"), comments="#"))
        out[f"{name}_frames"], out[f"{name}_cv"], out[f"{name}_bias"] = frames, col[:, 1], col[:, 2]
        out[f"{name}_forces"] = read_xyz(os.path.join(wd, "forces.dat"))
        print(f"plumed {name}: Q {col[:, 1].min():.4f}..{col[:, 1].max():.4f}")
    np.savez(os.path.join(HERE, "ref_st.npz"), **out)


def molink():
    import openmm as mm, openmm.unit as u
    from om_sampling.runtime.molink_force import PathAMolink
    ref = np.load(os.path.join(HERE, "ref_st.npz"))
    lines, ok = [f"MOLINK modules {os.environ.get('OM_ES_MOLINK_MODULES', 'build/molink (default)')}"], True
    for name in CASES:
        cvs, biases = spec(name)
        s = mm.System()
        for _ in range(N):
            s.addParticle(1.0)
        s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
        z = mm.CustomNonbondedForce("0.0")
        z.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
        z.setCutoffDistance(1.0 * u.nanometer)
        for _ in range(N):
            z.addParticle([])
        s.addForce(z)
        bias = PathAMolink(cvs, biases, s, None, force_group=1, readout_device="cpu")
        ctx = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "double"})
        S, E, F = [], [], []
        for f in ref[f"{name}_frames"]:
            ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
            ctx.setPositions(f * u.nanometer)
            st = ctx.getState(getEnergy=True, getForces=True, groups={1})
            E.append(st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
            F.append(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
            S.append(bias.cv_values(ctx)[0])
        S, E, F = map(np.array, (S, E, F))
        pc, pb, pf = ref[f"{name}_cv"], ref[f"{name}_bias"], ref[f"{name}_forces"]
        dS, dE = np.abs(S - pc).max(), np.abs(E - pb).max()
        fmax = np.abs(pf).max(axis=(1, 2))
        tolF = 1e4 * EPS64 * max(1.0, np.abs(pf).max()) + 2.0 ** -31 + 2 * EPS32 * fmax
        dFk = np.abs(F - pf).max(axis=(1, 2))
        good = dS <= 1e4 * EPS64 and dE <= 1e4 * EPS64 * max(1.0, np.abs(pb).max()) and bool(np.all(dFk <= tolF))
        ok &= good
        lines.append(f"  {name:5s} Q {pc.min():.4f}..{pc.max():.4f}: readout-plumed {dS:.1e}; E (|E| <= {np.abs(pb).max():.2f}) {dE:.1e}; "
                     f"F (|F| <= {np.abs(pf).max():.1f}) {dFk.max():.1e} (bound {tolF.max():.1e}); {'ok' if good else 'FAIL'}")
        del ctx
    lines.append(f"RESULT {'PASS' if ok else 'FAIL'}")
    text = "\n".join(lines)
    print(text)
    open(os.path.join(HERE, "parity_st.log"), "w").write(text + "\n")


if __name__ == "__main__":
    {"plumed": plumed, "molink": molink}[sys.argv[1]]()
