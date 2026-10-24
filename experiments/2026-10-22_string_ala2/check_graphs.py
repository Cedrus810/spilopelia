"""S-V5 check 1 (docs/STATUS.md T3): the path A string restraint's forces and energy with CUDA Graphs on vs off.
Three CUDA contexts of the same ala2 system + PathABias (phi, psi, harmonic, force group 1): mixed + graphs on, mixed +
graphs off, double + graphs off. 12 frames from a short MD (positions copied into all three); on every frame the
centres change (set_parameters), some across the +-pi branch cut, so a stale parameter under graph replay or a missing
wrap would show. Each context evaluates the bias forces 3 times per frame (the graph is captured after its warm-up and
replayed); the last evaluation is compared. Independent reference: F = -sum_a kappa_a wrap(theta_a - z_a) grad theta_a
in float64 from the readout graph (outside TorchForce). The mixed-precision noise scale is |mixed off - double|.
Run: PYTHONPATH=src python experiments/2026-10-22_string_ala2/check_graphs.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sv5_case as C  # noqa: E402


def main():
    import openmm as mm
    import openmm.unit as u
    import torch
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec import config_from_dict
    cfg = config_from_dict(C.config_dict(4, 200.0, 1.0, 500, 80))
    kappa = np.array(cfg.biases[0].parameters["kappa"], dtype=np.float64)
    ctxs, pas = {}, {}
    for tag, prec, graphs in (("mixed_on", "mixed", True), ("mixed_off", "mixed", False), ("double_off", "double", False)):
        prmtop, crd, system = C.topology_and_system()
        pas[tag] = PathABias.from_config(cfg, system, prmtop.topology, cuda_graphs=graphs, force_group=1)
        ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": prec})
        ctx.setPeriodicBoxVectors(*crd.boxVectors)
        ctxs[tag] = ctx
    prmtop, crd, system = C.topology_and_system()
    md = mm.Context(system, mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds),
                    mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    md.setPeriodicBoxVectors(*crd.boxVectors)
    md.setPositions(crd.positions)
    mm.LocalEnergyMinimizer.minimize(md, 10.0, 200)
    md.setVelocitiesToTemperature(300 * u.kelvin, 1)
    rng = np.random.default_rng(3)
    pa = pas["double_off"]
    print(f"{'frame':>5} {'phi':>7} {'psi':>7} {'z_phi':>7} {'z_psi':>7} {'|F|max':>8} {'on-off':>9} {'off-dbl':>9} "
          f"{'dbl-ref':>9} {'E on-off':>9} {'E dbl-ref':>9}")
    worst = {"on_off": 0.0, "off_dbl": 0.0, "dbl_ref": 0.0}
    for f in range(12):
        md.getIntegrator().step(250)
        st = md.getState(getPositions=True)
        x = st.getPositions(asNumpy=True)
        theta = pa.cv_values_from_state(st)
        if f % 3 == 2:      # centre across the branch cut from theta: z = theta +- (pi - small) wraps
            z = np.array([theta[0] + np.pi - 0.3, theta[1] - np.pi + 0.2])
            z = (z + np.pi) % (2 * np.pi) - np.pi
        else:
            z = theta + rng.normal(0, 0.3, 2)
        vals = {"st_at_phi": z[0], "st_at_psi": z[1]}
        out = {}
        for tag, ctx in ctxs.items():
            ctx.setPositions(x)
            pas[tag].set_parameters(ctx, vals)
            for _ in range(3):
                s = ctx.getState(getForces=True, getEnergy=True, groups={1})
            out[tag] = (s.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer),
                        s.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
        # independent reference in float64
        box = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
        xt = torch.as_tensor(np.asarray(x.value_in_unit(u.nanometer), dtype=np.float64),
                             device=pa.readout_device).clone().requires_grad_(True)
        bt = torch.as_tensor(np.asarray(box, dtype=np.float64), device=pa.readout_device)
        th = pa.readout(xt, bt)
        d = (th.detach().cpu().numpy() - z + np.pi) % (2 * np.pi) - np.pi
        e_ref = float(0.5 * (kappa * d * d).sum())
        g = torch.autograd.grad((torch.as_tensor(kappa * d, device=pa.readout_device) * th).sum(), xt)[0]
        f_ref = -g.cpu().numpy()
        fmax = np.abs(f_ref).max()
        r = {"on_off": np.abs(out["mixed_on"][0] - out["mixed_off"][0]).max(),
             "off_dbl": np.abs(out["mixed_off"][0] - out["double_off"][0]).max(),
             "dbl_ref": np.abs(out["double_off"][0] - f_ref).max()}
        for k in worst:
            worst[k] = max(worst[k], r[k] / fmax)
        print(f"{f:5d} {theta[0]:7.3f} {theta[1]:7.3f} {z[0]:7.3f} {z[1]:7.3f} {fmax:8.2f} {r['on_off']:9.2e} "
              f"{r['off_dbl']:9.2e} {r['dbl_ref']:9.2e} {abs(out['mixed_on'][1] - out['mixed_off'][1]):9.2e} "
              f"{abs(out['double_off'][1] - e_ref):9.2e}")
    print(f"max over frames, relative to max|F|: graphs on vs off {worst['on_off']:.2e}; mixed vs double (noise scale) "
          f"{worst['off_dbl']:.2e}; double vs float64 reference {worst['dbl_ref']:.2e}")


if __name__ == "__main__":
    main()
