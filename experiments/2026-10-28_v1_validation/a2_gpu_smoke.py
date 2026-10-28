"""A2 (docs/design_v1_tool.md §5): GPU smoke for the gyrate / position / secondary-structure CV batch.

Compared quantities: bias energy and bias forces (force group 1, kJ/mol, kJ/mol/nm) and the CV readout.
References: forces = -autograd of the *unfrozen* scripted module (CPU, float64) — so the frozen TorchForce inside
OpenMM (openmm-torch freezes the module; the 2026-10-25 zero-box NaN class lived there) is checked against the
module before freezing; CV values = numpy `evaluate` (float64). Variants: Reference/double, CUDA double and mixed,
CUDA Graphs on and off. Systems: synthetic two-chain protein periodic (chains bonded, and without bonds) and
non-periodic (tests/protein_case.py), ala2
(PME, gyrate + position). Expected scale (not a gate): double ~1e2 * eps64 relative, mixed ~1e2 * eps32 relative
(float32 positions). The only hard failure is a non-finite energy / force / readout. Plus 200 dynamics steps on CUDA
mixed with graphs.

    PYTHONPATH=src:tests python experiments/2026-10-28_v1_validation/a2_gpu_smoke.py
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "tests")]
LOG = open(os.path.join(HERE, "a2_gpu_smoke.log"), "w")
BAD = []


def say(*a):
    print(*a, flush=True)
    print(*a, file=LOG, flush=True)


def eager_reference(bias, frames, box):
    import torch
    params = [torch.tensor(bias.initial_parameters[g], dtype=torch.float64) for g in bias.param_names]
    E, F = [], []
    for f in frames:
        x = torch.tensor(f, dtype=torch.float64, requires_grad=True)
        args = [x] + ([torch.tensor(box, dtype=torch.float64)] if bias.use_pbc else []) + params
        e = bias.module(*args)
        (g,) = torch.autograd.grad(e, x)
        E.append(float(e))
        F.append(-g.numpy())
    return np.array(E), np.array(F)


def run_case(tag, make_system, topology, cvs, biases, frames, box, masses, dyn_dt_ps):
    import openmm as mm
    import openmm.unit as u

    from om_sampling.cv.reference import evaluate
    from om_sampling.runtime.openmm_torchforce import PathABias

    probe = PathABias(cvs, biases, make_system(), topology, readout_device="cpu", add_to_system=False)
    say(f"\n=== {tag}: {len(frames)} frames, CVs {probe.cv_names}")
    pbc = probe.use_pbc
    E0, F0 = eager_reference(probe, frames, box)
    cv0 = np.array([list(evaluate(probe.cvs, f, box if pbc else None, masses, use_pbc=pbc).values()) for f in frames])
    fs = np.abs(F0).max()
    say(f"  pbc={pbc}; eager float64 reference: |E| <= {np.abs(E0).max():.4g} kJ/mol, max|F| {fs:.4g} kJ/mol/nm, "
        f"finite {bool(np.isfinite(E0).all() and np.isfinite(F0).all())}")
    variants = [("Reference", "double", False), ("CUDA", "double", False), ("CUDA", "double", True),
                ("CUDA", "mixed", False), ("CUDA", "mixed", True)]
    for plat, prec, graphs in variants:
        name = f"{plat}/{prec}/graphs={'on' if graphs else 'off'}"
        try:
            system = make_system()
            bias = PathABias(cvs, biases, system, topology, cuda_graphs=graphs, force_group=1,
                             readout_device="cpu")
            props = {} if plat == "Reference" else {"Precision": prec}
            ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(plat), props)
            E, F, CV = [], [], []
            for f in frames:
                if pbc:
                    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
                ctx.setPositions(u.Quantity(f, u.nanometer))
                st = ctx.getState(getEnergy=True, getForces=True, getPositions=True, groups={1})
                E.append(st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
                F.append(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
                CV.append(bias.cv_values_from_state(st))
            E, F, CV = np.array(E), np.array(F, dtype=np.float64), np.array(CV)
            finite = bool(np.isfinite(E).all() and np.isfinite(F).all() and np.isfinite(CV).all())
            dE = np.abs(E - E0).max() / max(1.0, np.abs(E0).max())
            dF = np.abs(F - F0).max() / max(1.0, fs)
            dCV = np.abs(CV - cv0).max()
            say(f"  {name:28s} rel dE {dE:.1e}  rel dF {dF:.1e}  max|dCV| {dCV:.1e}  finite {finite}")
            if not finite:
                BAD.append(f"{tag} {name}: non-finite")
            del ctx
        except Exception as ex:  # report and continue: this is a smoke over many variants
            say(f"  {name:28s} ERROR {type(ex).__name__}: {str(ex).splitlines()[0][:300]}")
            BAD.append(f"{tag} {name}: {type(ex).__name__}")
    # dynamics: CUDA mixed, graphs on
    try:
        system = make_system()
        bias = PathABias(cvs, biases, system, topology, cuda_graphs=True, force_group=1, readout_device="cpu")
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, dyn_dt_ps * u.picoseconds)
        integ.setRandomNumberSeed(20261028)
        ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
        if pbc:
            ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        ctx.setPositions(u.Quantity(frames[0], u.nanometer))
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 20261028)
        t = time.time()
        integ.step(200)
        st = ctx.getState(getEnergy=True, getForces=True, getPositions=True, groups={1})
        e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        fmax = np.abs(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)).max()
        cv = bias.cv_values_from_state(st)
        finite = bool(np.isfinite(e) and np.isfinite(fmax) and np.isfinite(cv).all())
        say(f"  dynamics CUDA/mixed/graphs=on 200 x {dyn_dt_ps} ps ({time.time() - t:.1f} s): bias E {e:.4f}, "
            f"max|F| {fmax:.3f}, readout {np.round(cv, 4)}, finite {finite}")
        if not finite:
            BAD.append(f"{tag} dynamics: non-finite")
    except Exception as ex:
        say(f"  dynamics ERROR {type(ex).__name__}: {str(ex).splitlines()[0][:300]}")
        BAD.append(f"{tag} dynamics: {type(ex).__name__}")


def main():
    import openmm as mm
    import openmm.unit as u
    import torch

    import ala2_case
    import protein_case
    from om_sampling.cv import position_cv
    from om_sampling.spec import BiasSpec, CVSpec

    say(f"A2 GPU smoke {time.strftime('%Y-%m-%d %H:%M:%S')}; host {os.uname().nodename}; "
        f"GPU {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}; "
        f"openmm {mm.__version__}, torch {torch.__version__}; eps64 {np.finfo(np.float64).eps:.1e}, "
        f"eps32 {np.finfo(np.float32).eps:.1e}")

    # synthetic protein: the 2026-10-25 battery subset used in run_local.py (both rows of VALIDATION.md)
    pc = protein_case.load(n_frames=6)
    specs = {c.name: c for c in protein_case.cvs()}
    sel = ["rg", "rgm", "px", "pg", "a", "ao", "ab", "abo"]
    biases = [BiasSpec("b", "harmonic", sel, {"kappa": [200.0, 200.0, 50.0, 50.0, 30.0, 30.0, 10.0, 10.0],
                                              "at": [0.6, 0.6, 0.0, 0.0, 0.05, 0.05, 0.5, 0.5]})]

    def protein_system(periodic, bonded=False):
        def make():
            s = mm.System()
            for m in pc.masses:
                s.addParticle(m)
            s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in pc.box])
            if bonded:  # zero-energy bonds along each chain: OpenMM then treats one chain as one molecule
                hb = mm.HarmonicBondForce()
                for chain in pc.topology.chains():
                    ids = [a.index for a in chain.atoms()]
                    for i, j in zip(ids[:-1], ids[1:]):
                        hb.addBond(i, j, 0.1, 0.0)
                s.addForce(hb)
            if periodic:
                z = mm.CustomNonbondedForce("0.0")  # periodicity switch, zero energy (as run_local.py)
                z.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
                z.setCutoffDistance(2.9 * u.nanometer)
                for _ in pc.masses:
                    z.addParticle([])
                s.addForce(z)
            return s
        return make

    run_case("protein periodic, chains bonded (one molecule per chain)", protein_system(True, bonded=True),
             pc.topology, [specs[n] for n in sel], biases, pc.frames, pc.box, pc.masses, 0.001)
    run_case("protein periodic, no bonds (every atom its own molecule)", protein_system(True), pc.topology, [specs[n] for n in sel], biases,
             pc.frames, pc.box, pc.masses, 0.001)
    np_specs = [CVSpec(c.name, c.kind, c.atoms, False, c.parameters) for c in (specs[n] for n in sel)]
    run_case("protein non-periodic (zero box)", protein_system(False), pc.topology, np_specs, biases,
             pc.frames, pc.box, pc.masses, 0.001)

    # ala2 (PME): gyrate over the solute, position of CA (atom 8) and of the backbone N/CA/C group
    a2 = ala2_case.load()
    acvs = [CVSpec("rg", "gyrate", tuple(range(22)), True, {}),
            CVSpec("rgm", "gyrate", tuple(range(22)), True, {"center": "mass"}),
            *position_cv("p", 8),
            *position_cv("g", ["1:N", "1:CA", "1:C"], components=("z",))]
    from om_sampling.cv.reference import evaluate
    from om_sampling.cv import resolve
    v0 = evaluate(resolve(acvs, a2.topology, len(a2.masses)), a2.frames[0], a2.box, a2.masses)
    names = [c.name for c in acvs]
    abias = [BiasSpec("b", "harmonic", names, {"kappa": [500.0, 500.0, 50.0, 50.0, 50.0, 50.0],
                                               "at": [round(v0[n], 3) for n in names]})]
    run_case("ala2 PME", a2.make_system, a2.topology, acvs, abias, a2.frames[:6], a2.box, a2.masses, 0.002)

    say("\nRESULT: " + ("OK (all finite, no errors)" if not BAD else "PROBLEMS: " + "; ".join(BAD)))
    LOG.close()
    sys.exit(1 if BAD else 0)


if __name__ == "__main__":
    main()
