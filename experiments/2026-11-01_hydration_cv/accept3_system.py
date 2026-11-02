"""Acceptance 2 (in the real System) and 3 of the hydration CV: HSP90 ligand-25 window-3 fixed-lambda state from the
requester's loader (w3_system:make_system, read only; rep / state from W3_REP / W3_STATE), 53,150 atoms,
16,549 water O x 25 ligand heavy atoms. Smoke-scale, one GPU, mixed precision unless stated.

1. Correctness in the production System: path A TorchForce (harmonic on N, force group 2) built as CUDA mixed graphs on /
   graphs off / double; group-2 energy and forces compared at the start frame P0 and at P1 = 200 MD steps later
   (P1 set into all three, so a graph replaying captured inputs shows up); readout N (float64 CUDA) vs the numpy
   reference and the hard count at P0 and P1; path B table CV value (getCollectiveVariableValues) vs readout.
2. Coexistence: the System's own forces (incl. its CustomCVForce in group 1) stay; total energy finite; 200 steps run.
3. Cost: base / path A (graphs on) / path B OPES table (graphs on), 5 shuffled rounds x 1000 steps, paired overhead
   vs base (bootstrap 95 % over rounds); the boundary readout (getState + float64 CV) timed 10 times.

    W3_REP=rep3 W3_STATE=5 PYTHONPATH=src:<requester dir> python experiments/2026-11-01_hydration_cv/accept3_system.py
"""
import json
import os
import random
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    import openmm as mm
    import openmm.unit as u
    import torch

    from om_sampling.cv.reference import evaluate
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD
    from om_sampling.spec import config_from_dict
    from w3_system import make_system

    rep, state = os.environ["W3_REP"], os.environ["W3_STATE"]
    logf = open(os.path.join(HERE, f"accept3_{rep}_s{state}.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        print(line, file=logf, flush=True)

    t0 = time.time()
    b = make_system({})
    base_xml = mm.XmlSerializer.serialize(b["system"])
    top, pos, box = b["topology"], np.asarray(b["positions"]), np.asarray(b["box"])
    atoms = list(top.atoms())
    lig = [a.index for a in atoms if a.residue.name == "LIG" and a.element is not None and a.element.symbol != "H"]
    wat = [a.index for a in atoms if a.residue.name in ("HOH", "WAT") and a.element is not None and a.element.symbol == "O"]
    log(f"START {rep} state {state}: {len(atoms)} atoms, {len(lig)} ligand heavy [{min(lig)}..{max(lig)}], {len(wat)} "
        f"water O; box diag {np.diag(box).round(4).tolist()}; loader {time.time() - t0:.0f} s; host "
        f"{os.uname().nodename}; GPU {torch.cuda.get_device_name(0)}; openmm {mm.__version__}; torch {torch.__version__}")
    cfg = config_from_dict({
        "cvs": [{"name": "nw", "kind": "hydration", "atoms": [wat, lig], "r_on": 0.325, "r_off": 0.375}],
        "biases": [{"name": "op", "kind": "opes_metad", "cvs": ["nw"], "sigma": [1.0], "barrier": 20.0, "pace": 500,
                    "temperature": 300.0, "grid_min": [-2.0], "grid_max": [40.0], "grid_bin": [420]}],
        "sidecar": {"method": "opes", "update_stride": 1}})
    harm = config_from_dict({"cvs": [{"name": "nw", "kind": "hydration", "atoms": [wat, lig],
                                      "r_on": 0.325, "r_off": 0.375}],
                             "biases": [{"name": "us", "kind": "harmonic", "cvs": ["nw"], "kappa": 1.0, "at": 12.0}]})
    plat = mm.Platform.getPlatformByName("CUDA")

    def build(kind, graphs=True, precision="mixed"):
        system = mm.XmlSerializer.deserialize(base_xml)
        extra = {}
        if kind == "A":
            extra["pa"] = PathABias(harm.cvs, harm.biases, system, top, cuda_graphs=graphs, force_group=2)
        elif kind == "B":
            pa = PathABias(cfg.cvs, [], system, top)
            mt = PathBMetaD(pa, cfg.biases[0], system, cuda_graphs=graphs, force_group=2)
            extra.update(pa=pa, mt=mt)
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 2 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261101)
        ctx = mm.Context(system, integ, plat, {"Precision": precision})
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        ctx.setPositions(pos * u.nanometer)
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 20261101)
        if kind == "B":
            n = len(extra["mt"].values)
            x = np.linspace(-2.0, 40.0, n)
            extra["mt"].set_values(ctx, (-5.0 * np.exp(-0.5 * ((x - 12.0) / 4.0) ** 2)).tolist())
        return ctx, extra

    def group2(ctx, x):
        ctx.setPositions(x * u.nanometer)
        st = ctx.getState(getEnergy=True, getForces=True, groups={2})
        return (st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
                st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))

    def diff(a, ref):
        fmax = max(np.abs(ref[1]).max(), 1e-30)
        return {"dE": float(abs(a[0] - ref[0])), "E": float(ref[0]), "rel_dF": float(np.abs(a[1] - ref[1]).max() / fmax),
                "Fmax": float(fmax)}

    # ---- 1. correctness in the production System
    g1, ea = build("A", True)
    g0, _ = build("A", False)
    dbl, _ = build("A", False, "double")
    p0 = [group2(c, pos) for c in (g1, g0, dbl)]
    g1.setPositions(pos * u.nanometer)
    tot = g1.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    g1.getIntegrator().step(200)
    x1 = g1.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    tot1 = g1.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    p1 = [group2(c, x1) for c in (g1, g0, dbl)]
    res = {"P0_graph_vs_nograph": diff(p0[0], p0[1]), "P0_mixed_vs_double": diff(p0[1], p0[2]),
           "P1_graph_vs_nograph": diff(p1[0], p1[1]), "P1_mixed_vs_double": diff(p1[1], p1[2]),
           "total_energy_P0_P1": [tot, tot1], "finite": bool(np.isfinite([tot, tot1]).all()
                                                          and all(np.isfinite(r[1]).all() for r in p0 + p1))}
    pa = ea["pa"]
    for label, x in (("P0", pos), ("P1", x1)):
        n_read = float(pa.evaluate_cvs(x, box)[0])
        n_ref = evaluate(pa.cvs, x, box, np.ones(len(atoms)))["nw"]
        d = x[wat][:, None, :] - x[lig][None, :, :]
        for k in (2, 1, 0):
            d = d - np.floor(d[..., k:k + 1] / box[k, k] + 0.5) * box[k]
        n_hard = int((np.sqrt((d * d).sum(-1)).min(1) < 0.35).sum())
        res[f"{label}_N"] = {"readout_f64_cuda": n_read, "numpy_reference": n_ref, "hard": n_hard,
                             "harmonic_E_expected": 0.5 * (n_ref - 12.0) ** 2}
    log(f"correctness: {json.dumps(res)}")
    del g0, dbl

    # ---- 3. cost
    ctxs = {"base": build("base")[0], "A_hydration": g1}
    cb, eb = build("B")
    ctxs["B_opes_table"] = cb
    s_tab = float(eb["mt"].cvforce.getCollectiveVariableValues(cb)[0])
    s_read = float(eb["pa"].cv_values(cb)[0])
    log(f"path B: CustomCVForce CV value (mixed) {s_tab:.6f} vs float64 readout {s_read:.6f}")
    for c in ctxs.values():
        c.getIntegrator().step(200)
        c.getState(getVelocities=True)
    rng = random.Random(20261101)
    ms = {k: [] for k in ctxs}
    for r in range(5):
        order = list(ctxs)
        rng.shuffle(order)
        for k in order:
            c = ctxs[k]
            c.getState(getVelocities=True)
            t = time.perf_counter()
            c.getIntegrator().step(1000)
            c.getState(getVelocities=True)
            ms[k].append((time.perf_counter() - t))
        log(f"round {r + 1}: " + ", ".join(f"{k} {ms[k][-1]:.4f} ms/step" for k in ctxs))
    boot = np.random.default_rng(20261101)
    summary = {}
    for k in ctxs:
        x = np.array(ms[k])
        d = x - np.array(ms["base"])
        bs = [d[boot.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        summary[k] = {"median_ms_per_step": float(np.median(x)), "overhead_ms": float(d.mean()),
                      "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                      "ns_per_day": float(0.002 * 86400 / np.median(x))}
        log(f"{k:14s} {json.dumps(summary[k])}")
    rt = []
    for _ in range(10):
        t = time.perf_counter()
        eb["pa"].cv_values(cb)
        rt.append(1e3 * (time.perf_counter() - t))
    log(f"boundary readout (getState positions + float64 CUDA CV): median {np.median(rt):.2f} ms, all {np.round(rt, 2).tolist()}")
    json.dump({"correctness": res, "timing": summary, "readout_ms": rt, "path_B_cv": [s_tab, s_read]},
              open(os.path.join(HERE, f"accept3_{rep}_s{state}.json"), "w"), indent=1)
    log("END")


if __name__ == "__main__":
    main()
