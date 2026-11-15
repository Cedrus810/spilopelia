# GYRATE, POSITION and secondary-structure CVs (Phase 4; 2026-10-25)

Semantics = PLUMED 2.10 `GYRATION` / `GYRATION_FAST` (`src/colvar/Gyration.cpp`, `GyrationShortcut.cpp`), `POSITION`
(`src/colvar/Position.cpp`), `ALPHARMSD` / `ANTIBETARMSD` (`src/secondarystructure/AlphaRMSD.cpp`,
`AntibetaRMSD.cpp`, `SecondaryStructureRMSD.cpp`, `src/tools/MolDataClass.cpp`), read on 2026-10-25.
This batch was requested as a unit (user 2026-10-25: "这个线都加进去": GYRATE, POSITION, ALPHARMSD/BETARMSD).
Evidence: `experiments/2026-10-25_cv_gyrate_position_secondary/RESULTS.md`.

## What PLUMED computes

**GYRATION (TYPE=RADIUS, the default)** — routed to `GYRATION_FAST`:
Rg = sqrt(Σᵢ wᵢ |xᵢ − c|² / Σᵢ wᵢ) with **unit weights by default** (wᵢ = 1, c = geometric centre,
denominator N); the `MASS_WEIGHTED` flag (or `MASS` / `WEIGHTS=@Masses`) uses atomic masses both in the centre and
the sum. PBC: the atom list is made whole by chaining in the given order (local to the action), unless `NOPBC`.
**Ours since 2026-11-15 (user "A") is the same chaining** (contract §1); until then groups / gyrate were unwrapped relative to
the first atom, which differed from PLUMED for molecules spanning more than half a box.
Other TYPE values (TRACE, GTPC_*, ASPHERICITY, …) exist; we do not implement them.

**POSITION** — components x, y, z of one atom (`ATOM=`), each non-periodic. **By default the value is the
minimum-image vector from the origin** (`pbcDistance(0, x)`, i.e. `mic(x)`), which makes components jump when the
atom crosses a cell boundary; `NOPBC` returns the raw coordinate. PLUMED warns that components "will not have the
proper periodicity". `SCALED_COMPONENTS` (a, b, c in [-0.5, 0.5)) is a separate output we do not implement.

**ALPHARMSD / ANTIBETARMSD** (both are shortcuts over `SECONDARY_STRUCTURE_RMSD` + `LESS_THAN` + `SUM`):
- Backbone per residue (MOLINFO "protein", `MolDataClass::getBackboneForResidue`): **N, CA, CB, C, O** in this
  order; GLY uses **HA2** in the CB slot; ACE / NME / NH2 are terminal groups (1 atom) — `RESIDUES=all` trims them
  from the chain ends, listing them explicitly is an error.
- The residue list is split into contiguous runs (same chain, consecutive indices). ALPHARMSD needs ≥ 6 residues
  per run; every 6-residue window (30 atoms) is one segment. ANTIBETARMSD segments are two 3-residue strands:
  intra-chain pairs (run ≥ 8 residues) at [i..i+2] and [j−2..j] with j ≥ i+7, plus inter-chain pairs (any two
  chains, 3-residue windows in each); `STYLE=all|intra|inter` (default all).
- Ideal references are the 30-atom structures hard-coded in the PLUMED source (Å; copied verbatim, ×0.1 → nm).
- Segment preparation: ALPHARMSD chains the 30 atoms whole (as RMSD); ANTIBETARMSD instead translates the second
  strand (atoms 15–29) by `x₆ + mic(x₂₁ − x₆) − x₂₁` (`CUTOFF_ATOMS=6,21`, used by PLUMED as **0-based** indices
  into the segment = the two strands' central CAs; corrected 2026-10-28, the first version used 5 / 20 = the N
  atoms). `NOPBC` skips the chaining; the translation code runs regardless of `NOPBC` (`align_strands` is set
  whenever the keyword exists, which for ANTIBETARMSD is always), **but without `STRANDS_CUTOFF` > 0 PLUMED's
  alignment atoms stay at their defaults 0, 0 and the shift is zero** (`SecondaryStructureRMSD.cpp:150-151,
  171-173, 306-314`; corrected 2026-10-28).
- Per segment: `TYPE` distance to the reference — **DRMSD is PLUMED's default** here (sqrt of the mean squared
  difference of inter-atomic distances, only pairs farther than `BONDLENGTH`=0.17 nm in the reference, no
  rotation; distances are raw deltas after the preparation above), or OPTIMAL / SIMPLE RMSD (align = displace =
  1, PLUMED RMSD semantics).
- CV = Σ_segments s(r_seg), s = RATIONAL switching function with parameters `R_0` (PLUMED default 0.08 nm), `D_0`,
  `NN`, `MM`: s(r) = (1 − q^NN)/(1 − q^MM), q = (r − D_0)/R_0. `STRANDS_CUTOFF` (ANTIBETARMSD, default off):
  segments whose two CAs are farther than the cutoff (minimum image) contribute 0.
- AVERAGE / MIN / custom LESS_THAN aggregators exist in PLUMED; not implemented.

## Our choices (G1–G6)

| Item | Choice | Why |
|---|---|---|
| kinds | `gyrate` (nm); `position` with required `component` (`x`/`y`/`z`), helper `cv.position_cv(name, entry)` → `<name>x,y,z` (the CV ABI is one scalar per CV, as `path_cv`); `alpharmsd`, `antibetarmsd` (dimensionless) — PLUMED 2.10 has no `BETARMSD` action; PARABETARMSD is not implemented | PLUMED parity; scalar ABI unchanged |
| G1 gyrate weights | `center: geometric` (default for this kind) = unit weights = PLUMED default; `center: mass` = MASS_WEIGHTED (mass centre and mass-weighted sum) | library groups already carry both centres; PLUMED default is unit weights |
| G2 position PBC | `pbc: true` (default): the point's coordinate is minimum-imaged against the origin (`mic`), as PLUMED's `pbcDistance(0, x)`; `pbc: false` = `NOPBC` raw; single atom (PLUMED) **or a group** (= PLUMED CENTER/COM + POSITION, the funnel/steering use case; group unwrapping is the library's chaining rule) | exact PLUMED semantics for atoms; the group extension composes two PLUMED actions |
| G3 SS input | `residues: "all"` (per-chain protein residues, terminal groups trimmed at the ends) or an explicit sorted list of 0-based residue indices (split into contiguous same-chain runs; PLUMED numbers are 1-based and the PLUMED parser converts) | resolution against the OpenMM Topology, like `phi:R` |
| G4 SS `type` | **required**, one of `drmsd` / `optimal` / `simple` (PLUMED's silent default is `drmsd`; the PLUMED parser injects it) | same explicitness rule as `rmsd` (docs/rmsd_path.md): no silent defaults with surprising numerics |
| G5 switch | `r_0` (nm, default 0.08), `d_0` (0), `nn` (default: PLUMED's shortcut default, confirmed empirically in the driver comparison), `mm` (as `nn`); integers with 1 ≤ nn < mm | RATIONAL closed form, exact at q = 0 |
| G6 implementation | gyrate / position reuse the points machinery (chained groups); SS: batched (S, 30, 3) segment tensors — chaining / strand translation / DRMSD are elementwise+gather; OPTIMAL / SIMPLE reuses the quaternion + Jacobi path (`backends/torch/rmsd.py`) batched over segments; the SS block runs in float64 | fixed shapes, no host sync, CUDA-Graph friendly (contract §1.2); no `.detach()` |
| G7 antibeta strand translation | **always** (PLUMED: only with `STRANDS_CUTOFF` > 0), with the CA pair 6 / 21; minimum image only with `pbc: true` | user decision 2026-10-28 ("还是改回去是对的 但是要写明白原因啊"): PLUMED's value without a cutoff depends on the second strand's periodic image, and OpenMM wraps each chain separately, so forces would depend on OpenMM's wrapping (trial on CUDA: rel dF 3.4e-3 vs 7.8e-12); identical to PLUMED when no strand pair is split. NOPBC: a non-periodic System has no box (zero box → NaN). Notes below, contract §1.3 |

Not done: GYRATION TYPE variants beyond RADIUS, POSITION `SCALED_COMPONENTS`, PARABETARMSD, the AVERAGE / MIN /
LESS_THAN aggregators, DNA/RNA backbones, `STRANDS_CUTOFF` task-skipping *performance* tricks beyond the value
zeroing, native OpenMM mirror (like rmsd / pathmsd: not mirrored), and the box (virial) derivatives of POSITION —
the library does not propagate CV box derivatives anywhere yet (contract, NPT note).

## Notes recorded during implementation

- **2026-10-28 (181, `experiments/2026-10-28_v1_validation/RESULTS.md`)**: the `plumed driver` comparison now
  passes (values ≤ 1e-14, bias energy 4.9e-13, forces 9.3e-13; ALPHARMSD default switch identical). Three bugs were
  found and fixed on the way: POSITION component names in the oracle's bias line; the oracle's MOLINFO PDB (OpenMM
  restarted residue numbers per chain and gave TER a serial, so PLUMED's chain-B segments used chain-A atoms); the
  antibeta alignment / cutoff atoms (5 / 20 → 6 / 21). **Deviation kept on purpose (user decision 2026-10-28:
  "还是改回去是对的 但是要写明白原因啊"):** we translate the second strand always, PLUMED only with
  `STRANDS_CUTOFF` > 0. PLUMED's value without a cutoff depends on the periodic image of the second strand (same
  configuration, chain B shifted by one box: 0.183 → 0.056), and OpenMM wraps each chain separately before
  TorchForce sees the positions, so PLUMED's rule would make forces depend on that wrapping (trial: rel dF 3.4e-3 on
  CUDA vs 7.8e-12). Identical to PLUMED when no strand pair is split, and always with a cutoff. Contract §1.3.
  On CUDA the TorchForce input is wrapped per OpenMM molecule, so each strand must lie in one bonded molecule
  (contract §1.3; a bond-less test system gives image-dependent values).

- **The antibeta strand translation must not touch a non-periodic box.** PLUMED minimum-images the strands' CA–CA
  vector even under `NOPBC` (`SecondaryStructureRMSD::performTask` runs `align_strands` unconditionally, and the
  driver always knows a box). Our wrapper passes a zero box for non-periodic Systems, where `mic` divides by zero;
  the first version NaN'd exactly there (caught by a frozen-TorchForce check, not by the plain module tests). The
  translation and the `strands_cutoff` distance now apply the image only with `pbc: true`: NOPBC uses the
  coordinates as given (contract §1.3).
- PLUMED's SS-RMSD gradients ignore the chain-rule terms of that strand translation; passing the translation through
  autograd gives exactly PLUMED's derivatives a.e., because the translation is a lattice-atom shift (piecewise
  constant): d shift / d x₅ = d shift / d x₂₀ = 0 almost everywhere.
- `SECONDARY_STRUCTURE_RMSD` with DRMSD measures **raw** deltas (no per-pair minimum image); PBC correctness comes
  entirely from the upstream chaining (ALPHARMSD) or strand translation (ANTIBETARMSD). Our implementation mirrors
  this exactly rather than applying `mic` per pair, because with a broken segment the two differ.
- The switch defaults are settled statically: the ALPHARMSD/ANTIBETARMSD shortcuts parse NN/MM/D_0 through
  `Action::parse`, which applies registered compulsory defaults (`src/core/Action.h:403`) — R_0 = 0.08 (set in
  `readShortcutWords`), D_0 = 0.0, **NN = 8, MM = 12**. Our defaults match; the runtime confirmation
  (`plumed driver` with all four omitted) is a prepared test, to be run on 181 (see below).
- **plumed4dev runs only on 181** (its kernel needs GLIBC 2.43/2.44; this batch was implemented on node `yayoi`,
  glibc 2.39 — `experiments/2026-10-25_cv_gyrate_position_secondary/RESULTS.md` has the details). The `plumed
  driver` comparison and force checks are prepared as `tests/plumed_driver/test_gyrate_position_ss_plumed.py` and
  were **not** run there yet.
- The GYRATION shortcut's `MASS` flag routes to `GYRATION_FAST MASS_WEIGHTED`; the driver comparison emits
  `GYRATION_FAST ... MASS_WEIGHTED` directly to avoid that indirection.
- GLY without an `HA2` atom, and residues without a full backbone, fail with the residue index and atom name
  (like PLUMED's "Could not find required backbone atom").
- TorchScript rejects variable ModuleList indexing; the secondary-structure blocks therefore emit their values
  through `torch.cat` + a single `index_copy`. `torch.jit.freeze` leaves all values unchanged (checked for the whole
  battery).
