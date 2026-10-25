# GYRATE / POSITION / ALPHARMSD / ANTIBETARMSD — results (2026-10-25)

Requested as one batch (user 2026-10-25: "这个线都加进去"). Semantics and choices: `docs/cv_gyrate_position_secondary.md`
(G1–G6); conventions: contract §1.3. All local numbers are from `run_local.py` (this directory, `out/run_local.log`;
node **yayoi**, CPU / Reference platform, openmm_dev) and the test battery under `tests/`.

## Environment note (found during this batch)

This session's node is `yayoi` (192.168.1.100), not 181/kasuga01. `plumed4dev` cannot run here: its
`libplumedKernel.so` (built on 181, 2026-10-15) requires GLIBC 2.43/2.44 (`asinf`, `cosh`, … versioned symbols);
yayoi has glibc 2.39 and no newer `libm` anywhere, and `libmpi.so.40`/`libucc` are also missing from openmm_dev.
There is no passwordless route to 181 from here. **Everything `plumed driver`-based below is therefore prepared but
not run** — it must be run on 181 (commands at the end). `diagnostics/plumed_driver.py` now *prepends* the plumed lib
to the inherited `LD_LIBRARY_PATH` instead of replacing it, so a caller-provided MPI library path survives.

## Local evidence (run_local.py, tests)

Battery (`tests/protein_case.py`): 2 chains, 14 + 8 residues (N CA CB C O per residue, GLY with HA2 in the CB slot),
110 atoms, 6 nm cubic box, clustered random coils (every chain far inside half a box).

| Check | Result |
|---|---|
| segment construction vs PLUMED's rules | alpha: 14→9 + 8→3 windows = 12; explicit 10 residues → 5; antibeta intra 29 (28+1), inter 72 (12×6), all = 101; GLY window carries HA2; runs split on gaps; short runs / terminal groups / unknown residues / missing backbone atoms fail closed (`tests/spec/test_cv_gyrate_position_ss.py`) |
| CVSet vs independent numpy reference (float64, eager + scripted + **frozen**) | worst relative **1.1e-16** over 6 frames × 13 CVs |
| float32 input vs float64 reference | max abs diff **6.0e-08** |
| autograd vs central FD (h = 1e-6 nm, per CV) | worst relative **2.9e-07** (rg 2.2e-08, px/py/pz 0, pg 1.6e-11, alpha ≤ 2.9e-07, antibeta ≤ 2.9e-07) |
| POSITION pbc semantics | shifting an atom by a box vector leaves p.x unchanged (mic against origin); with `pbc: false` it moves by the box component |
| frozen TorchForce in OpenMM (Reference, periodic System) | CV readout = reference values; bias energy 7.036 kJ/mol; forces finite (max 22.1 kJ/mol/nm); 50 × 1 fs steps stay finite |
| non-periodic System (no box passed) | antibeta values finite and equal to the numpy reference (2.8e-17): the strand translation does not touch a zero box |
| PLUMED parser | GYRATION (TYPE=RADIUS, MASS/MASS_WEIGHTED/WEIGHTS=@Masses), POSITION (ATOM=, makes `<label>x/y/z`, `ARG=p.x` maps through), ALPHARMSD/ANTIBETARMSD (RESIDUES 1-based or all, TYPE, R_0/D_0/NN/MM, STRANDS_CUTOFF, STYLE), MOLINFO accepted and ignored; unsupported keywords (LESS_THAN, AVERAGE, SCALED_COMPONENTS, TYPE=TRACE, …) fail with the line number (`tests/spec/test_plumed_parser.py`) |

Tests on yayoi (openmm_dev): `tests/spec` 71 passed, `tests/torch_backend` 101 passed (`test_mixed` needs CUDA — no
GPU on this node, pre-existing), `tests/protocol` passed, `tests/ensemble` passed (2:37).
`tests/finite_difference`, `tests/plumed_driver`, `tests/metad`, `tests/opes`, `tests/sidecar`, `tests/eabf` need
plumed4dev and/or CUDA → 181.

## Findings

- **ANTIBETARMSD under NOPBC deviates from PLUMED by choice**: PLUMED's `performTask` minimum-images the strands'
  CA–CA vector with the box even when `NOPBC` is set (align_strands is unconditional for ANTIBETARMSD); we apply the
  image only with `pbc: true`, because a non-periodic System passes no box at all (the first version NaN'd on the
  wrapper's zero box — caught by the frozen-TorchForce check). Recorded in contract §1.3.
- PLUMED's SS gradients ignore the chain rule through the strand translation; through autograd we get exactly
  PLUMED's derivatives a.e. anyway (the translation is a piecewise-constant lattice shift, d shift/d x = 0 a.e.).
- PLUMED's ALPHARMSD/ANTIBETARMSD switch defaults are R_0=0.08, D_0=0.0, **NN=8, MM=12**: the shortcuts parse their
  compulsory keywords through `Action::parse` (`src/core/Action.h:403`), which applies the registered compulsory
  defaults (`SecondaryStructureRMSD::registerKeywords`) when the keyword is absent. Our spec defaults match; the
  driver comparison also emits them explicitly. The runtime confirmation (driver with all four omitted) is the
  `test_plumed_alpharmsd_default_switch` test, to be run on 181.
- The RATIONAL removable singularity at q = 1 is handled with PLUMED's own second-order series
  (`tools/SwitchingFunction.cpp doRational`), threshold |q−1| < 1e-6.
- `torch.jit.freeze` was applied to the whole battery (values unchanged); TorchScript needs literal indexing, so the
  secondary-structure blocks are emitted through a `torch.cat` + one `index_copy` (no Python-level variable ModuleList
  indexing).

## Open (needs 181)

```bash
# openmm_dev on 181, project root; then inspect tests/_out/plumed_gyrate_position_ss{,_defaults}/
PYTHONPATH=src python -m pytest tests/plumed_driver/test_gyrate_position_ss_plumed.py -s -p no:cacheprovider
```

Expected: CV values, restraint energy and per-atom forces vs `plumed driver` within the double floor
(1e4·eps64·max|Q|), and the default-switch run equal to our nn=8/mm=12/r0=0.08/d0=0 CV. After that: update this file
and the STATUS row, and the batch's PLUMED-parity claim is complete. Not covered anywhere yet: the new CVs on
CUDA / CUDA Graphs, real (non-synthetic) proteins, PARABETARMSD, POSITION `SCALED_COMPONENTS`, GYRATION TYPE
variants, native OpenMM mirror.
