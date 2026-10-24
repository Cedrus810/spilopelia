# Initial Phase 4 code and CPU correctness (2026-10-18)

Implemented a bounded first batch from the missing design items: coordination/contacts/contact-map components,
a PLUMED input subset, reusable analytic potentials, and harmonic-distance / Sidecar-restart examples.
Phase 4 is started, not accepted as complete. Interface details: `docs/phase4_initial.md`.

## Scope and design

Before implementation, §10 of `OpenMM_ES_Plan_v0.3.md` was extended with a complete fixed-pair design. Every pair
in the declared selection is evaluated each step, including ones initially outside the cutoff. This retains fixed
shapes, shares distances across pair CVs and avoids neighbour-list misses, at O(P) cost. No sparse scaling or GPU
capture claim is made. A future neighbour list must specify skin, displacement/box invalidation and overflow checks.

The switch is `1/(1+(r/r0)^nn)` with optional quintic taper in squared distance. Coincident atoms have finite
gradients; cutoff-exterior value/gradient are zero. The taper is deliberately specified as a different CV from
PLUMED RATIONAL D_MAX stretch. The native mirror supports the new pair kinds; PLUMED diagnostics refuse them.
Coordination groups enumerate atoms, not COMs. Contact maps are individual scalar slots through the existing ABI.

The parser translates single-line DISTANCE, ANGLE, TORSION, COMBINE PERIODIC=NO, RESTRAINT, UPPER_WALLS and
LOWER_WALLS to existing specs, with 1-based → 0-based atoms and fixed nm/kJ/mol/ps units. Unknown actions, keywords,
duplicates, malformed fields and unsupported semantics are rejected with line numbers. It does not execute PRINT,
include files, macros, virtual atoms, METAD or PLUMED's step scheduler.

## Verification

Environment: existing `openmm_dev`, Python 3.12.13, Torch 2.12.0, OpenMM 8.5.2. No packages installed or changed.
All new checks used CPU float64 / OpenMM Reference; no GPU jobs launched.

Command from the repository root:

```bash
PYTHONPATH=src /home/ruigengji/miniforge3/envs/openmm_dev/bin/python -m pytest \
  tests/spec/test_plumed_parser.py tests/torch_backend/test_pairs.py \
  tests/torch_backend/test_cvset.py tests/models/test_analytic.py -v -p no:cacheprovider
```

**49 passed in 5.82 s**, including 46 new checks and three existing CV regressions. Log: `test_final.log`.
Warnings are TorchScript deprecation notices; TorchScript remains required by the current TorchForce interface.

Evidence exercised:

- TorchScript values against independent NumPy evaluation, random configurations and reduced triclinic PBC.
- Autograd against central finite differences at two step sizes, using the existing Richardson + rounding bound.
- Arbitrary atom lattice shifts for periodic contacts, with an explicit non-periodic contact that must change.
- A complete three-atom coordination set gives 3, not 6 or 9, and shares its three distances with map components.
- A pair evaluated outside cutoff then moved inside is retained and gives `s(r0)=1/2` and derivative `-nn/(4*r0)`.
- Exact zero value/gradient at and beyond cutoff; finite zero gradient at coincident atoms; validation of bad pairs,
  switch parameters and weights.
- Path A TorchForce energy/forces vs an independently expressed native CustomBondForce/CustomCVForce on Reference,
  including weighted contacts and the chain through COMBINE and harmonic biases.
- Parser output equals an explicit config, with unsupported/malformed cases required to fail.
- Analytic model energies/forces vs native CustomExternalForce; x-marginal differences by y quadrature;
  double-well minima, barrier and stationary points.
- Existing geometric/group/combine values, energies and PBC invariance still pass.

Initial test log `test_new.log` has one failure from a fixture pair placed exactly on a minimum-image branch surface
(x separation half the box). A central derivative is not defined there. The fixture was moved off that surface;
no bound was relaxed. Random differentiable configurations and explicit endpoint/overlap tests remain included.

## Executable examples and clean restart

```bash
PYTHONPATH=src /home/ruigengji/miniforge3/envs/openmm_dev/bin/python \
  experiments/2026-10-18_phase4_initial/verify_examples.py
```

Successful outputs: `smoke_1/summary.json`, `smoke_1/commands.log`, `examples_final.log`.
Each verification invocation creates a fresh numbered output directory and preserves earlier evidence.

| Example | Check | Result |
|---|---|---|
| harmonic_distance | 0→80 vs 0→40, fresh process, resume→80 | colvar, bias version JSONL and checkpoint bytes identical |
| sidecar_restart | strict moving restraint, same split | colvar, bias version JSONL and checkpoint bytes identical |
| analytic_models harmonic | 100 Reference steps | samples and exact x FES exported |
| analytic_models doublewell | 100 Reference steps | samples and exact x FES exported |

`smoke_0` preserves the first attempt: local harmonic-distance restart passed, then Sidecar was blocked by the
execution sandbox at ZeroMQ abstract IPC bind (`Operation not permitted`). The same verification script was run
with approved local IPC execution access and passed in `smoke_1`. No communication implementation was changed to
work around the sandbox. Successful Sidecars exited with zero resyncs/relaunches. These are clean restart checks,
not fault injection or new evidence for crash recovery.

The analytic models are separable Cartesian potentials (with confined z), so F_x(x)=U_x(x)+C exactly. A radial
distance CV has a different Jacobian. The short trajectories do not establish an equilibrium FES, rates or paths.

## Remaining

- RMSD/path and imported ML-CVs (`mlcolvar_cv`) are still missing.
- OPES_METAD, subsampled eABF/CZAR, FUNN/CFF/spectral ABF, orchestrator/string/FFS and local fallback are unchanged.
- Non-periodic path B tables remain blocked by the existing validation gate, so the new pair CVs currently serve
  path A/static biases and readout, not MetaD.
- Full CV semantic identity on resume remains an existing runtime gap; use identical definitions for an extension.
- No new pair-CV GPU/CUDA Graph, NPT, large-system, sparse-neighbour or performance acceptance has been performed.
- The outstanding Phase 3 PLUMED replay reruns and performance ledger are not closed by this work.
