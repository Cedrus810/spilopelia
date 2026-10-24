# Subsampled eABF + CZAR on path B (2026-10-20, 181, openmm_dev)

Design: `docs/design_abf.md` (user decisions A1–A6, 2026-10-20). Plan step: design §7.3 ②-a. Correctness only.
A-V4 (FES on the analytic double well) is a long job: not run, plan first.

## What was built

- `sidecar/methods/eabf.py` (method `eabf`): port of PLUMED 2.10 DRR's ABF grid (over λ, FULLSAMPLES ramp) and CZAR
  estimator (over ξ), one CV (A3); the bias table over λ = exact integral of PLUMED's piecewise-constant bias force at
  the bin edges (periodic: mean slope removed so the table closes).
- `spec/bias.py` kind `eabf` (grid, temperature, pace; optional kappa, tau, fullsamples, maxfactor, λ walls).
- `runtime/openmm_torchforce.py` `PathBEABF`: dummy pair (mass 2m each, m = κτ²/4π²), k = 0 bond, λ = x₂ − x₁,
  CustomCVForce `½κ(ξ−λ)² + table(λ')` (+ walls), tether of the pair's centre / y, z without PBC; the runner reads λ at
  every boundary (`aux` in the CV sample, extra colvar column). CV TorchForce construction factored out of
  `PathBMetaD` (`_cv_torchforce`).

## Summary

| Check | Result | Evidence |
|---|---|---|
| A-V1 estimators vs independent numpy (periodic with λ drifting over several periods; non-periodic with samples outside, on edges and on max) | counts identical; sums ≤ 2.2e-11 (bound 9.8e-9), per-sample bias force ≤ 9.8e-13, CZAR gradient ≤ 1.9e-13, table ≤ 7.9e-14; non-periodic bit-identical | `a_v1.log`, `tests/eabf/test_eabf_estimators.py` |
| A-V1 negative controls | spring sign 52, ABF binned by ξ 6.2 (table), no FULLSAMPLES ramp 944 (bias force), CZAR without −kT d ln ρ 6.6: all ≫ the bound | same |
| A-V2 forces (Reference) | E ≤ 2.3e-13 (bound 1.6e-10), F on the particle and both dummies ≤ 2.8e-13 (bound 1.9e-10), with and without λ walls; λ readout exact | `a_v2_v3.log`, `tests/eabf/test_eabf_runner.py` |
| A-V3 runner (Reference, analytic double well) | strict Sidecar == local lag-1 reference bitwise (positions incl. dummies, colvar, Sidecar state); lag-0 control diverges at 125 (first table produced at 100); MD crash with pending commit + resume bitwise; λ / ξ outside the grid: run completes, only inside samples counted (A5) | same |
| regression | `tests/spec`, `tests/protocol`, `tests/sidecar`, `tests/metad` nonperiodic + runner, `tests/opes`, `tests/eabf`: 91 passed (11 min 21 s) | `regress.log` |
| A-V5 GPU smoke (ala2 φ, periodic, PME, CUDA mixed, graphs, 2080 Ti) | strict 10000 steps (20 s incl. start-up): λ follows φ (mean gap 0.14 rad), 142 table commits, 401/401 samples counted; async 4000 steps runs | `gpu_smoke.log`, `gpu_smoke_eabf.py` |

Commands (project root, openmm_dev): `PYTHONPATH=src python -m pytest tests/eabf -s -p no:cacheprovider` (~30 s);
`PYTHONPATH=src:tests python experiments/2026-10-20_eabf/gpu_smoke_eabf.py` (~1 min).

## Not done

- A-V4 FES check: run separately, `../2026-10-20_eabf_fes/RESULTS.md`; 2D/3D (A3: Poisson integration, next step); UI estimator, multiple walkers.
- CMMotionRemover and λ: argued (it subtracts the same velocity from every particle, so x₂ − x₁ is unchanged), not
  measured.
- No PLUMED oracle (the local build has no DRR action, decision A6).
