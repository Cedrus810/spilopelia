# Phase 4 initial interfaces (2026-10-18)

This batch adds pair CVs, a strict PLUMED input subset, separable analytic systems, and two small runtime examples.
Validation evidence is in `experiments/2026-10-18_phase4_initial/RESULTS.md`. Phase 4 remains open.

## Pair CVs

```yaml
cvs:
  - name: cn
    kind: coordination
    atoms: [[0, 1, 2], [3, 4, 5]]
    r0: 0.35
    nn: 6
    cutoff_start: 0.7
    cutoff: 0.9
  - name: q
    kind: contacts
    atoms: [[0, 3], [1, 4], [2, 5]]
    weights: [1, 0.5, 1]
    r0: 0.35
biases:
  - {name: us, kind: harmonic, cvs: [cn], kappa: 20, at: 2}
```

Atom indices are 0-based and selection strings use the existing resolver. Coordination groups are atom sets, not
centres of mass: the complete cross-product is expanded, self pairs are removed, and unordered duplicates counted
once (including overlapping groups). `contacts` preserves the explicit pair order for weights; reversed duplicates
and self pairs are errors. At least one pair must remain. `pbc` follows the existing System/CV rule.

Both produce a dimensionless scalar `sum(weights * switch(r))`, with unit weights for coordination. Without cutoff,
`switch(r)=1/(1+(r/r0)^nn)`, so `switch(r0)=1/2`. `nn` must be an even integer >=2; the squared-distance implementation
has finite gradients at coincident atoms. If cutoff is used, both distances must be provided, `0 <= start < end`:

```
t = clamp((r² - start²)/(end² - start²), 0, 1)
switch *= (1-t)³ (1+3t+6t²)
```

The taper is C2 at its endpoints, and gives exact zero value/gradient outside the cutoff. Minimum-image branch
surfaces retain the usual geometric nondifferentiability. This taper differs from PLUMED RATIONAL `D_MAX` stretch;
the PLUMED diagnostics explicitly refuse these CVs. The native OpenMM mirror supports them.

For a contact map, each pair is a scalar slot in the existing CV/bias ABI:

```python
from om_sampling.cv import contact_map
cvs = contact_map("c", [(0, 3), (1, 4)], r0=0.35, cutoff_start=0.7, cutoff=0.9)
# CV names: c0, c1. They can be read or biased separately, or fed to COMBINE.
```

The pair set is fixed and complete for the declared selections. Shared pairs reuse their distance across pair CVs,
including across contact-map components. This costs O(P) every step and does not provide sparse-neighbour scaling.
No pair is removed because of its initial distance. Box changes use the current box on every evaluation. Fixed
tensor shapes are tested through TorchScript; CUDA Graph capture and GPU throughput remain unmeasured for these CVs.

These non-periodic scalar CVs work with path A static biases and readout. Path B MetaD currently accepts periodic
CVs on [-pi,pi] only; this batch does not enable coordination/contact MetaD. Use an unchanged CV/bias definition
when resuming an output directory: this batch does not repair the runtime's existing full-CV-identity gap.

## PLUMED subset

```python
from om_sampling.spec import parse_plumed, load_plumed
cfg = parse_plumed("""
UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
d: DISTANCE ATOMS=1,4 NOPBC
b: RESTRAINT ARG=d AT=0.4 KAPPA=100
""")
# PathABias.from_config(cfg, system, topology), as for YAML.
```

Supported actions: DISTANCE, ANGLE, TORSION, COMBINE with PERIODIC=NO, RESTRAINT without SLOPE, UPPER_WALLS,
LOWER_WALLS. Numeric atom indices are 1-based; ascending ranges are accepted. Comments start with `#`. Each action
occupies one line and each CV/bias needs a unique label using the existing alphanumeric name grammar. ARG references
must already exist; nested COMBINE is refused. Units are fixed to nm/kJ/mol/ps; optional UNITS must precede CVs/biases.

Unsupported actions and keywords raise ValueError with the source line number. In particular, PRINT, COM/CENTER,
METAD, MOVINGRESTRAINT, model loading, includes, macros, multiline syntax and unit conversion are outside this
subset. It translates definitions, not PLUMED's per-step scheduler: the normal runtime segment timing applies.

## Analytic systems and examples

`om_sampling.models.Harmonic2D` and `DoubleWell2D` construct native one-particle CustomExternalForce systems.
Both have analytic `energy`, `forces`, `exact_fes_x` and `create_system` methods. They are 2D separable potentials
embedded in 3D with harmonic z confinement. The x marginal is exactly U_x(x)+C; this is a Cartesian marginal,
with no radial r² Jacobian. Rates and paths have not been certified.

From the project root in openmm_dev, with no package installation:

```bash
PYTHONPATH=src python examples/analytic_models/run.py --model doublewell --steps 100 --outdir experiments/my_doublewell
PYTHONPATH=src python examples/analytic_models/run.py --model harmonic --steps 100 --outdir experiments/my_harmonic
PYTHONPATH=src python examples/harmonic_distance/run.py --steps 40
PYTHONPATH=src python examples/harmonic_distance/run.py --steps 80
PYTHONPATH=src python examples/sidecar_restart/run.py --steps 40
PYTHONPATH=src python examples/sidecar_restart/run.py --steps 80
```

The analytic example creates a new directory, writes positions and exact F_x, and refuses to overwrite old output.
The distance examples use a fixed anchor, a confined moving particle and a harmonic distance bias, requiring no
external topology. `--steps` is the total, and repeating a command extends its checkpoint in a fresh process.
The Sidecar example uses strict mode with a moving restraint centre. Their default platform is Reference (CPU).
The smoke runs establish executable plumbing and clean restart consistency; they do not establish equilibrium,
transition rates, GPU performance or the existing fault-injection suite's crash-recovery claims.

## Remaining design items

RMSD/path CVs, imported ML-CVs and `mlcolvar_cv`, OPES_METAD, subsampled eABF/CZAR and its dependent methods,
orchestrator/string/FFS, and optional local fallback remain unimplemented. Sparse neighbour lists require a separate
skin/displacement/box-invalidation and overflow protocol before implementation. The Sidecar remains strict/async
according to its existing contract; no fallback was added.
