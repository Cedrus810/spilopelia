# Physics contract (OpenMM_ES_Plan_v0.3.md §5.3, §11)

This file fixes the semantics that every runtime and backend must reproduce. Each entry gives the evidence it rests on.
(Condensed 2026-12-07; the full text with the investigation histories is `docs/archive/physics_contract_full_2026-12-07.md`.)

| § | Content | Phase |
|---|---|---|
| 1 | CV conventions (§1.5 Steinhardt q4 / q6, A6) | 1 |
| 2 | Static bias conventions | 1 |
| 3 | Parameter versions, commit timing, segment grid, restart, CV readout | 1 |
| 4 | Sidecar timing: update boundaries, strict / async, failures | 2 |
| 5 | MetaD on path B: PLUMED semantics, hill timing (decision D1), table interpolation, non-periodic CVs; §5.1 OPES_METAD; §5.2 eABF | 3, 4 |
| 6 | Multiple walkers (decision D2) | 3 |
| 7 | Force backends: TorchForce (default) and the MOLINK leg (`run.force_backend`) | MOLINK M1 |

The message-level rules are in `docs/protocol.md`; the decisions D1–D3 are in design doc §0.1.1.

## 1. CV conventions (Phase 1, `src/om_sampling/spec/cv.py`)

| Item | Contract | Evidence |
|---|---|---|
| Atom indices | 0-based (OpenMM). PLUMED is 1-based; `diagnostics/plumed_driver.py` converts | `tests/plumed_driver` |
| distance | \|p₁ − p₀\|, nm | numpy / PLUMED DISTANCE |
| angle | angle at the middle point between p₀−p₁ and p₂−p₁, [0, π] rad | PLUMED ANGLE (3 atoms) |
| torsion | (−π, π] rad, periodic, PLUMED TORSION sign convention | G0 (1.2e-11 rad), Phase 1 (5.1e-13) |
| combine | Σ cᵢ·diff(xᵢ, pᵢ)^nᵢ; diff wraps periodic arguments; output non-periodic; arguments are CVs of the configuration, since 2026-11-20 also combines (nested, evaluated in topological order; cycles and self references refused; user CG2, `docs/archive/design_cvgraph.md` S6) | PLUMED COMBINE `PERIODIC=NO` (a COMBINE may take a COMBINE) |
| group point | mass-weighted center (COM) by default, or geometric center (`center: geometric`, = CENTER) | PLUMED COM / CENTER with `--mc` masses |
| PBC (`pbc: true`, the default) | minimum image for vectors between points. **Group atoms are made whole by PLUMED's chaining in the given order**, X_i = X_{i-1} + mic(x_i − x_{i-1}) (user decision 2026-11-15 "A"); correct whenever consecutive atoms of the group are less than half a box apart (list atoms in molecule order). Before 2026-11-15: unwrapped relative to the group's first atom, wrong for molecules wider than half a box (`experiments/2026-11-14_molink_group_timing/RESULTS.md`) | image-invariance test; chain wider than half a box (`tests/torch_backend/test_cvset.py`, `tests/molink/test_molink_gyrate.py`); PLUMED. Ignored for non-periodic Systems |

**Why cross-molecule CVs need the minimum image:** the CUDA platform passes TorchForce coordinates that have been wrapped back into the box per molecule. See smoke 4 (`experiments/2026-10-15_ala2_smoke`).

### 1.1 Pair CVs (initial Phase 4, 2026-10-18)

`coordination`: unique unordered non-self pairs from two atom groups' Cartesian product; overlapping groups count
each pair once. `contacts`: explicit unique unordered atom pairs, with optional finite per-pair weights (default 1).
Both return the scalar sum of weighted switches, non-periodic and dimensionless. `contact_map()` declares one scalar
contacts CV per pair, preserving order. These groups are sets of atoms, not COM points.

Switch: `1/(1+(r/r0)^nn)`, `r0>0` in nm, even integer `nn>=2`. Optional cutoff requires both
`0 <= cutoff_start < cutoff`, and multiplies by `(1-t)^3*(1+3*t+6*t²)`, where
`t=clamp((r²-cutoff_start²)/(cutoff²-cutoff_start²),0,1)`. Value and first/second derivatives of the taper join
smoothly; value/gradient are exactly zero outside cutoff. This is a different definition from PLUMED D_MAX stretch.
**PLUMED form without cutoff (2026-11-22, `diagnostics/plumed_driver.py`)**: the switch is PLUMED RATIONAL with MM = 2 NN,
written as `SWITCH={RATIONAL R_0 NN MM}` (the `R_0= NN= MM=` keyword form adds an automatic D_MAX where the switch is
< 1e-5, measured 6e-3 off on 600 ala2 pairs); coordination → `COORDINATION GROUPA GROUPB` (disjoint groups only),
unit-weight contacts → `COORDINATION PAIR`, weighted contacts → `CONTACTMAP … SUM`. Evidence
`tests/plumed_driver/test_pairs_plumed.py` (CVs ≤ 3.4e-13, energy 1.6e-11, forces 1.0e-10). With a cutoff: refused.
Squared-distance evaluation gives finite gradients at coincident atoms; minimum-image branch surfaces remain
nondifferentiable. Existing PBC conventions apply to every pair independently.

Complete fixed pair sets are constructed once; shared pair distances are reused across pair CVs. No initial-distance
pruning or dynamic neighbour list is used. Cost O(P), tensor shapes fixed. Evidence: `tests/torch_backend/test_pairs.py`
(independent NumPy values, finite differences, PBC, pair counting, cutoff, coincidences, native OpenMM Reference
energy/forces). TorchScript tested; GPU/CUDA Graph measurements are still pending. Interfaces and restrictions:
`docs/archive/phase4_initial.md`. Full CV identity on resume: §3 Run identity.

**`drmsd` (2026-11-26, `docs/design_drmsd.md`, user "走起"; module 0.8.20).** Explicit unique unordered atom pairs
(as `contacts`), one reference distance `d0_k > 0` (nm) per pair (`parameters.reference`), optional `squared`
(default false). Value `DRMSD = sqrt((1/N) Σ_k (r_k − d0_k)²)` (nm), `squared`: the mean (nm²); `r_k` minimum-imaged when
pbc. Gradient `dMSD/dx_j = (2/N)(r_k − d0_k) v_k / r_k`, `dDRMSD = dMSD / (2 DRMSD)`; where the mean is exactly 0 the
value and the gradient are 0 (Σ(r − d0)∇r is 0 there too). `cv.pairs.drmsd_cv(name, A, B, ref_A, ref_B)` builds the
all-pairs-between-two-groups form with d0 from reference coordinates. PLUMED: `DRMSD REFERENCE=ref.pdb TYPE=INTER-DRMSD`
(the two groups as the reference's two TER blocks; `SQUARED` for the mean), run with plumed_all 2026-11-26
(`experiments/2026-11-26_drmsd/plumed_check/`). MOLINK: kind 7 pair sum with `pcv_fn 1` (term (r − d0)², d0 in the
pair's `pair_w` slot, weight 1/N) and `pcv_sqrt 1` (geomBias takes the square root), never S2-shared. Evidence
`tests/molink/test_molink_drmsd.py`: TorchForce vs numpy and autograd vs FD 1.0e-10; DHFR 3,540-pair and squared drmsd,
MOLINK mixed / double vs TorchForce double E 5.0e-5, F 2.4e-4 (bounds 2.3e-4 / 7.1e-4); mean 0 → value 0, forces 0 on
both legs; runner resume bitwise.

### 1.2 RMSD and path CVs (Phase 4, 2026-10-19; `docs/rmsd_path.md`)

`rmsd` = PLUMED RMSD (`type` optimal | simple, required; align / displace weights normalised to 1; both structures
centred with the align weights; OPTIMAL = Kearsley quaternion rotation; `squared` → nm², else nm). `pathmsd` = PLUMED
PATHMSD (OPTIMAL MSD to frames 1..N, λ in nm⁻²; s dimensionless, z nm²), one scalar CV per component (`cv.path_cv`).
PBC: atoms made whole by chaining in the given order (PLUMED makeWhole). Non-periodic outputs. Evidence:
`experiments/2026-10-19_rmsd_path/RESULTS.md` (vs numpy SVD Kabsch ≤ 2.2e-15; vs `plumed driver` CVs ≤ 1e-14, forces
≤ 2.4e-10 except near d = 0, where PLUMED's own derivative loses ~1e-8 relative to eigenvalue cancellation).

**Backend rule (all TorchForce modules):** openmm-torch runs every module through `torch.jit.freeze`, which strips
`.detach()`; stop gradients with `torch.no_grad()` only (`experiments/2026-10-19_rmsd_path/s1.log`). Do not use
`torch.linalg.eigh` (or other host-syncing linear algebra) in a TorchForce module: it breaks CUDA-graph capture (`s0.log`).

**Known limitation, not fixed (user decision 2026-11-01).** Trigger: a TorchScript-scripted CVSet (or frozen module)
containing an OPTIMAL RMSD / PATHMSD with align = displace weights (the repeated-squaring branch, `lowest_eigvec4`
inlined in `MSDBlock`), first called with grad-requiring positions, then with plain positions **outside**
`torch.no_grad()`: the output comes back with `requires_grad=True` (`.numpy()` raises). Not seen with unequal weights
(Jacobi branch), under `torch.no_grad()`, for a standalone scripted `lowest_eigvec4`, or with the graph executor's
optimization off from process start (profiling executor off or `_set_graph_executor_optimize(False)`, one process per
setting); the mechanism was not traced. Supported call modes: (a) grad-requiring positions (TorchForce, metric readout
`metric_from_state`); (b) value-only evaluation under `torch.no_grad()` (`evaluate_cvs`). Plain calls outside `no_grad`
are unsupported; the error is left visible (no `.detach()` workaround, profiling executor not switched off globally).
No force error was found in the tested inputs and paths: gradients after grad → no_grad → grad equal the eager ones
(`tests/torch_backend/test_rmsd.py::test_alternating_grad_modes`, within the 1e4 eps64 floors), and the DHFR TorchForce
probe (graphs on/off, replay on new positions, mixed vs double) agrees (`experiments/2026-11-01_perf_S0/RESULTS.md`).
Reproduction: `experiments/2026-11-01_perf_S0/repro_requires_grad_leak.py` (call modes), `repro_executor_modes.py`
(executor dependence); openmm_dev: Python 3.12.13, torch 2.12.0, OpenMM 8.5.2, CPU float64.

### 1.3 gyrate, position and secondary-structure CVs (Phase 4, 2026-10-25; `docs/archive/cv_gyrate_position_secondary.md`)

`gyrate` = PLUMED GYRATION TYPE=RADIUS: Rg = sqrt(sum_i w_i |x_i - c|^2 / sum_i w_i) over a flat atom list, unit
weights and the geometric centre by default (`center: geometric`; `center: mass` = MASS_WEIGHTED for both the centre
and the sum); group PBC rule as everywhere (chaining, §1). `position` = PLUMED POSITION, one
scalar CV per component x/y/z (`cv.position_cv`; single atom, or a group = CENTER/COM + POSITION): with `pbc: true`
the point's coordinate is minimum-imaged against the origin (PLUMED's `pbcDistance(0, x)`); components are
non-periodic and jump at cell boundaries, as in PLUMED; the box (virial) derivatives PLUMED sets for x/y/z are not
propagated (as for every CV here). `alpharmsd` / `antibetarmsd` = PLUMED ALPHARMSD / ANTIBETARMSD: backbone N CA CB
C O per residue (GLY uses HA2 in the CB slot; ACE/NME/NH2 are terminal groups, trimmed at chain ends by
`residues: "all"`, an error if listed); 6-residue windows (alpha) / two 3-residue strands (antibeta: intra with
j >= i+7, inter = window pairs of two chains, `style`); `type` required (drmsd | optimal | simple; PLUMED's default
is drmsd); RATIONAL switch with r_0 = 0.08 nm, d_0 = 0, nn = 8, mm = 12 by default (PLUMED's compulsory keyword
defaults), q = 1 handled by PLUMED's second-order series; `bondlength` = 0.17 nm (drmsd pair selection);
`strands_cutoff` = 0 (off). The segment set is fixed at resolution. ANTIBETARMSD's strand translation
(x_6 + mic(x_21 - x_6) - x_21 on atoms 15-29; segment-local 0-based 6 / 21 = the two strands' central CAs, PLUMED
`CUTOFF_ATOMS=6,21`, which PLUMED uses as 0-based indices) and the STRANDS_CUTOFF distance (same CA pair) apply the
minimum image only with `pbc: true` - a deliberate deviation: PLUMED minimum-images even under NOPBC (it always has
a box), and a non-periodic System has none (zero box -> NaN). **Second deviation (user decision 2026-10-28:
"还是改回去是对的 但是要写明白原因啊"): the translation is always applied.** PLUMED applies it only when
`STRANDS_CUTOFF` > 0 (otherwise its alignment atoms default to 0, 0 and the shift is zero,
`SecondaryStructureRMSD.cpp:150-151, 306-314`). Why we deviate: (a) without a cutoff PLUMED's value depends on the
periodic image of the second strand - the same configuration with chain B shifted by one box vector gives ab = 0.183
(compact) vs 0.056 (shifted) in `plumed driver`, the inter-chain pairs simply drop out; (b) OpenMM hands TorchForce
positions wrapped per molecule, i.e. each chain separately, so inter-chain strand pairs are split in practice and
PLUMED's rule would make energy / forces depend on OpenMM's wrapping and jump when a chain is rewrapped during MD
(trial of the PLUMED rule, 2026-10-28: bonded two-chain protein on CUDA rel dF 3.4e-3 vs 7.8e-12 with always-translate).
The two rules give identical values whenever no strand pair is split, and always with `strands_cutoff` > 0
(A1: ≤ 8.3e-17 vs `plumed driver`); `plumed driver` comparisons of split frames without a cutoff differ by design.
**Input positions on CUDA are wrapped per OpenMM molecule** (2026-10-28, A2): ANTIBETARMSD measures raw deltas inside
a strand (no chaining, as PLUMED), so each strand must lie in one molecule (bonded chain) - true for real proteins; a
bond-less test system gives image-dependent values. Evidence: `experiments/2026-10-25_cv_gyrate_position_secondary/
RESULTS.md` (numpy reference, TorchScript, frozen TorchForce, finite differences) and
`experiments/2026-10-28_v1_validation/RESULTS.md` (`plumed driver` values / bias energy / forces, CUDA A2).

### 1.4 hydration (2026-11-01; `docs/archive/cv_hydration.md`)

`hydration`: atoms = (solvent atoms, solute atoms), two disjoint groups of single atoms; N = Σ_i [1 − Π_j (1 − S(r_ij))]
with r_ij the pair distance (minimum image with `pbc: true`), S = 1 for r ≤ r_on, 0 for r ≥ r_off, and between them the
§1.1 quintic smoothstep in r² (1 − S = t³(10 − 15t + 6t²), t = (r² − r_on²)/(r_off² − r_on²)). Each solvent atom counts
at most once; as r_off − r_on → 0, N → the hard count of solvent atoms within the threshold of any solute atom. Exactly
zero beyond r_off. Dimensionless, non-periodic. Complete fixed W × L pair set, no neighbour list (as §1.1). No PLUMED
equivalent. Backend: the product is exp(Σ log max(q, 1e-30)) (`torch.prod`'s backward syncs with the host). Evidence:
`tests/torch_backend/test_hydration.py` (numpy reference, finite differences, lattice-image invariance, once-per-solvent
count, hard limit, CUDA Graph replay) and `experiments/2026-11-01_hydration_cv/RESULTS.md` (stored HSP90 frames vs the
hard count; production System on CUDA).

### 1.5 Steinhardt q4 / q6 (A6, 2026-11-13; `docs/archive/design_steinhardt.md`)

`q4` / `q6` (l = 4, 6): atoms = (centres,) or (centres, neighbours) - PLUMED `SPECIES` / `SPECIESA` + `SPECIESB`;
self pairs (the same atom index) never count. Per pair r_ij = x_j - x_i (minimum image with `pbc: true`), weight
sigma_ij = the §1.1 switch with a **required** cutoff (`r0`, even `nn`, `cutoff_start` < `cutoff`; exactly 0 with zero
gradient beyond the cutoff, so neighbour lists are exact). PLUMED's unnormalised vector
q~_lm(i) = sum_j sigma_ij Y_lm(r_ij / |r_ij|), m = -l..l, Y_lm with PLUMED's normalisation and sign
(`SphericalHarmonic.cpp`), and n_i = sum_j sigma_ij. PLUMED's per-atom value is Q_l(i) = |q~(i)| / n_i
(|q~|^2 = sum_m |q~_lm|^2; no sqrt(4 pi / (2l+1)) factor), undefined (0/0) for an atom without neighbours and
discontinuous when its last neighbour leaves. **The CV is the coordination-weighted mean
Q = sum_i |q~(i)| / sum_i n_i** (user decision S1 = (b), 2026-11-13): continuous when neighbours leave; equals PLUMED's
`MEAN` of Q_l(i) when all n_i are equal, otherwise a different (documented) average. If every centre is isolated
(sum_i n_i = 0) the value and its gradient are 0. Non-periodic, dimensionless. Evidence
(`experiments/2026-11-13_steinhardt/RESULTS.md`): numpy (scipy sph_harm_y) vs TorchScript values / finite-difference
gradients, rotation invariance, fcc / bcc / sc first-shell values; `plumed driver` (plumed4dev) Q4 / Q6 with the same
switch: Q, PLUMED's MEAN of Q_l(i), restraint energy and forces agree to <= 1.6e-10. MOLINK leg: cv_kind 13 (module
0.8.2; every centre x neighbour pair, pairs beyond the cutoff skipped, one force row per atom, no atomics); since 0.8.3
an optional neighbour-list mode (same value and forces bit for bit), and each centre's q~ and each atom's force are
left-to-right sums over its pairs in a fixed gather order (differs from 0.8.2 at rounding level only).
`local_q4` / `local_q6` (A6 step 2, 2026-11-14; `docs/archive/design_steinhardt.md` §6): q~(i) as above; LOCAL pairs = pairs
of distinct centres (by atom index) with a second §1.1 switch s' (`local_r0`, even `local_nn`, required
`local_cutoff_start` < `local_cutoff`). **Q_loc = sum_{i!=j} s'_ij Re<q~(i), q~(j)> / sum_{i!=j} s'_ij |q~(i)| |q~(j)|**
(user decision S2 = (c), 2026-11-14), Re<x, y> = Re sum_{m=-l..l} conj(x_m) y_m; 0 with zero gradient if the
denominator is 0. Continuous, bounded gradient (|q~(i)| -> 0 removes the centre's weight). PLUMED LOCAL_Q (implementation:
unit vectors v_i = q~(i) / |q~(i)|) gives per atom s_i = sum_j s'_ij v_i.v_j / sum_j s'_ij; Q_loc equals its MEAN when all
|q~| and all sum_j s'_ij are equal. PLUMED's LOCAL SPECIESA / SPECIESB form is not supported. Evidence
(`experiments/2026-11-14_local_q/RESULTS.md`): numpy / TorchScript / FD, perfect lattices = 1, `plumed driver` Q_loc,
MEAN of s_i, restraint energy and forces <= 4.4e-14 / 1.9e-12 / 4.0e-11; MOLINK module 0.8.4 (cv_kind 13 with
st_local; LOCAL pairs always all pairs).

### 1.6 trig and cvpath (PTP1B base code B1 / B2, 2026-11-22; `docs/archive/design_ptp1b_base.md` §1 / §2)

Derived CVs (no atoms; arguments are other CVs; nest with combine in topological order, `cv/selection.py`
`combine_order`, `DERIVED_KINDS`):
- **trig**: s = c · f(n · wrap(x − x0)), f = cos | sin, one argument x, defaults c = 1, x0 = 0, n = 1; wrap = the argument's
  periodic difference (as combine). A periodic argument needs an integer n (refused otherwise: the value would jump at
  the wrap). = PLUMED `CUSTOM ARG=x VAR=x FUNC=c*cos(n*(x-x0)) PERIODIC=NO` (for an integer n the missing wrap does not
  matter). Non-periodic output.
- **cvpath**: K ≥ 2 frames f_i (one value per argument), λ > 0, coefficients c_j (default 1), component s | z.
  D_i = Σ_j (c_j · wrap(x_j − f_ij))² — **c_j enters squared, as PLUMED FUNCPATHGENERAL** (`FuncPathGeneral.cpp`
  `fastpow(coefficients[j]*diff, 2)`; the design note's "Σ w_j Δ²" is this with w_j = c_j²). s = Σ_i i e^{−λD_i} / Σ_i
  e^{−λD_i} (i = 1..K), z = −(1/λ) ln Σ_i e^{−λD_i}, evaluated with D_min subtracted (z = D_min − (1/λ) ln Σ e^{−λ(D_i −
  D_min)}; PLUMED does not subtract it and floors an underflowing sum). PLUMED's periodic difference shifts once (|Δ|
  < 1.5 periods), ours wraps fully; they agree for arguments in their domain. Non-periodic output. MOLINK: ≤ 8 arguments,
  ≤ 64 frames, ≤ 8 paths per module (module 0.8.14, `comb_func` 3).
Evidence (`experiments/2026-11-22_ptp1b_base/RESULTS.md`): `plumed driver` CUSTOM / FUNCPATHGENERAL on ala2 (CVs ≤ 2.3e-12,
energy ≤ 7e-11, forces ≤ 1.9e-9, tolerance 1e4 eps); MOLINK vs TorchForce on DHFR within the tests/molink bound; FD.

## 2. Bias conventions (`src/om_sampling/spec/bias.py`)

With d = diff(s, at):

| Kind | Energy | PLUMED |
|---|---|---|
| harmonic | ½·κ·d² | RESTRAINT (SLOPE = 0) |
| upper_wall | κ·((d + offset)/eps)^exp when d + offset > 0 | UPPER_WALLS |
| lower_wall | κ·(−(d − offset)/eps)^exp when d − offset < 0 | LOWER_WALLS |

**Global parameters:**
- κ and at are OpenMM global parameters named `<bias>_<kappa|at>_<cv>`.
- exp, eps and offset are constants of the module.

## 3. Parameter versions and timing (path A, `runtime/openmm_torchforce.py`; since R5 the segment loop is `molink/runtime/segment.py` `SegmentRunner`, subclassed there)

**Commit point.** All parameter changes happen between `integrator.step(n)` calls, at the boundary step b = context step count.

**Which version governs which steps.** The version committed at boundary b governs steps (b, b+n]. This holds with CUDA Graphs on as well, with no one-step lag.
- Evidence: path A test C. The timeline with a one-step-late switch differs by 1.3e-2 nm at the first boundary, while graphs on vs off differs by only 5.4e-7 there.
- Same result for path B table commits (G0 item 4b).

**Version numbers.** Monotonic integers, no hashes.
- Version 0 is the initial parameter set, including the schedule value at the start step.
- Each boundary at which any parameter changes increments the version.
- Every version is recorded in `bias_versions.jsonl` as `{version, step, parameters}`.

**`colvar.dat` rows.** Each row at step b holds `step time_ps bias_version cv...`, where bias_version is the version in force when the CVs of R_b are read: for path A the version that governed (b − n, b]; with the MetaD lag-1 commit (§5) the one that governed (b − n + 1, b + 1], i.e. the version used for the force at R_b. The row at the start step holds the initial version.

**Segment grid.** Segment boundaries lie on start_step + k·n, where start_step is the step of the fresh start
(checkpointed). A run whose total is off this grid ends with a short segment; the next `run()` first completes it back
to the grid (since 2026-10-16, review P1-1). A short segment exists only at the end of a `run()`.

**Schedules (`update_schedule`).**
- The value at step t is linear interpolation between knots, held constant outside them. This is the same as PLUMED MOVINGRESTRAINT.
- It is evaluated at boundary b, so the value is piecewise constant over segments: (b, b+n] uses value(b).
- With n = 1 this is MOVINGRESTRAINT exactly. With n > 1 it is a different (piecewise-constant) protocol; state n with the results.

**Restart.**
- Uses `Context.createCheckpoint` / `loadCheckpoint` plus `state.json` (step, version, parameters, checkpoint file name). Rows and versions written after the checkpoint are truncated on resume.
- Writing (2026-11-06, `docs/archive/design_async_checkpoint.md`): the checkpoint bytes and `state.json` (compact JSON) are taken at
  the checkpoint boundary; by default (`async_checkpoint`, run key `run.async_checkpoint`) a background thread writes them
  (same files and order: `.chk` tmp + rename, then `state.json` tmp + rename, pruning last; since 2026-11-27 a Sidecar run's `tables_<step>.npz` between the two, §5 Restart) while the MD continues. At most
  one write is in flight; `run()` returns, and a Sidecar run sends BYE, only after the last write is on disk; a failed write
  is raised at the next checkpoint / the end of `run()`. A crash during a write = a crash before that checkpoint: the
  previous one is resumed (bitwise equal to the uninterrupted run, `tests/restart/test_async_checkpoint.py`).
- Same platform, DeterministicForces: the resumed run is bitwise identical to the uninterrupted run, including colvar and versions (`tests/restart`).
- `setPositions` / `setState` is not used. Repeating `setPositions` with identical coordinates changes a DeterministicForces trajectory (path A side finding).

**Hydrogen mass repartitioning (`run.hydrogen_mass_amu`, 2026-12-07; `docs/design_hmr.md`, `runtime/hmr.py`).** Absent = unchanged. Given (> 0 amu), the api repartitions a copy of the System by OpenMM `createSystem(hydrogenMass=...)`'s rule (H of each topology H–heavy bond gets the mass, the bonded atom loses the difference; residues whose atom pairs are all constrained, i.e. SETTLE water, skipped); needs a topology; recorded in run.json. Evidence `tests/api/test_hmr.py` (ala2: masses == createSystem's bitwise, energy / forces equal, api run at 4 fs).

**Trajectory frames (`run.trajectory`, 2026-11-02).** `{every_steps, atoms, file}`: a DCD frame (`runtime/trajectory.py`, the `openmm.app.DCDFile` layout) of the boundary readout's State at the start step and at every boundary with (step − start_step) % every_steps = 0 (every_steps a multiple of n); positions as integrated (not re-wrapped). Not run identity. A resume cuts the file back to the checkpoint step like colvar.dat (the resumed file equals the uninterrupted one byte for byte except the creation-time title, Reference test); a file missing, of another layout or short of frames continues in `<stem>_from<step>.dcd`. Evidence `experiments/2026-11-02_trajectory/RESULTS.md`.

**Run identity on resume (v1 tooling, 2026-10-27; decisions T7/T8/T10 of `docs/archive/design_v1_tool.md`).**
- A fresh start writes `identity.json` next to `state.json`: per CV `{kind, resolved atoms, pbc, parameters, units}` (secondary-structure CVs: the resolved `segments`; rmsd/path: the reference arrays as stored), per bias `{kind, cvs, parameters, update_schedule}`, plus `{segment_steps, update_stride, walkers, runner, mode}` and the platform name + precision. No hashes (§6.1 of the plan): the diff is by name.
- Every resume compares it field by field. Any CV/bias identity field, the segment grid, `update_stride`, the mode or the walker count changed → the resume is refused with a named diff ("CV phi.atoms: [...] != [...]"). A platform/precision change refuses by default; `allow_platform_change=True` continues without the bitwise guarantees (logged). Library versions are not identity — they go to `run.json` (`api.Job`, T9).
- An output without `identity.json` (predating this) resumes only with `allow_legacy_resume=True`, unchecked as before.

**CV readout (§5.5).**
- At each boundary: `getState(getPositions=True)`, then the same CVSet graph in float64 on `readout_device`.
- Value-only readout of large Steinhardt CVs (2026-11-22, `docs/archive/design_readout.md` O1): under `torch.no_grad()` a q4 / q6 / local_q block with more than 65536 pairs evaluates only the pairs whose taper argument t < 1 (dropped pairs have sigma = 0 exactly), so the value equals the all-pairs one up to float64 summation order (measured ≤ 2.7e-16 relative); the grad path (TorchForce forces, string metric) is unchanged. On CUDA the readout's `index_add` sums (pair CVs, Steinhardt) are atomics, so repeated readouts can differ at that level anyway.
- Each readout is a synchronization point. Its cost scales with 1/n.

## 4. Sidecar timing (Phase 2, `SidecarRunner`: `molink/runtime/sidecar_runner.py` since R5, subclassed in `runtime/openmm_torchforce.py`; protocol in `docs/protocol.md`)

**What the Sidecar sees.** At every boundary b the MD sends `(step b, time, bias_version_used, cv)`. Here
`bias_version_used` is the version in force when the CVs of R_b are read, the same as the colvar row (§3). The CVs
are the §5.5 readout: the same CVSet graph in float64.

**Update boundaries.**
- The update boundaries are the start of a fresh run and every update_stride-th segment boundary after it.
- They are counted in segments on the segment grid (§3), and the counter is checkpointed. A start step that is not a
  multiple of n therefore changes nothing (`tests/sidecar` test 6).
- The boundary at the end of a short last segment is off the grid and does not advance the counter. It is an update
  boundary only for path A with update_stride = 1 (the schedule is then applied at every boundary, as in the local
  runner); for MetaD it never is, so hills stay on the PACE grid when such a run is extended
  (`tests/metad` `test_short_segment_extension`).
- The MD flags them in the sample, and the Sidecar sends a target parameter set (`RESULT`) for these samples only.
- With update_stride = 1, every boundary is an update boundary, exactly as in the local runner.

**strict (default).**
- At an update boundary b the MD waits for RESULT(b) and commits it before the next segment. So the target computed
  from the sample at b governs (b, b + n], the same rule as §3.
- For the `schedule` method, the target is the same `BiasSpec.scheduled_values(b)` that the local runner uses. The
  run therefore reproduces the local Phase 1 run bitwise.
- The start (READY + initial RESULT = version 0) and every checkpoint are also sync points. The MD checkpoint is
  written only after the Sidecar checkpoint at the same step (joint checkpoint).

**async-lagged.**
- At each boundary b the MD commits the newest RESULT received so far, computed from a sample p ≤ b (normally
  p < b; p = b only if the reply beats the drain), and records `produced_at_step = p`. The version committed at b
  still governs (b, b + n].
- This is a different protocol from strict (v0.3 §5.3). Results must state the mode and the lag.
- Sync points are only the start and the final checkpoint (with several walkers also every checkpoint, §6), plus
  backpressure: at a checkpoint, the MD waits if the Sidecar is more than K checkpoints behind (`max_lag_checkpoints`,
  default 1; protocol §5). Waiting changes no value, only wall-clock time.

**Version records** in sidecar mode add `update_id` (the Sidecar's monotonic target counter) and `produced_at_step`.
Version numbers are still assigned by the MD.

**Failures** (§5.4):
- **Slow or paused Sidecar.**
  - strict: the MD waits; each wait is logged in `sidecar_sync.jsonl`.
  - async: the MD keeps the last committed version.
- **Crashed Sidecar that the MD launched.** The MD relaunches it, the Sidecar rolls back to its last checkpoint, and
  the MD replays every message after it. In strict mode the outcome is identical to an undisturbed run, and a
  replayed RESULT that differed from the first one would raise `SidecarStateConflict`. In async mode a replay may
  produce another target (several walkers: another arrival order); it is accepted.
- **No relaunch left.**
  - strict: `SidecarError`.
  - async: the MD continues with the last committed version to its next checkpoint, writes it with every
    unacknowledged message, and raises `SidecarError` (decision D4, 2026-10-17). The same command resumes and replays
    those messages to a new Sidecar.

**Restart.** `state.json` adds the Sidecar checkpoint `(step, seq)` it is consistent with **and that checkpoint's
state** (protocol esc.v2, decision D3: the Sidecar keeps no checkpoint files; since 2026-11-27 its arrays in `tables_<step>.npz`, §5 Restart), the MD seq and the pending messages. On
resume the MD hands the state back in HELLO, the Sidecar rolls back to it, and the pending messages are replayed. The
Sidecar's statistics and logs are then identical to an uninterrupted run.

**Not done:** local fallback when the Sidecar is late (§5.3 option 2).

## 5. MetaD on path B (Phase 3, `sidecar/methods/metad.py`, `PathBMetaD` and `SidecarRunner` in `runtime/openmm_torchforce.py`; the runner loop is `molink/runtime/sidecar_runner.py` since R5)

**Bias definition** (`kind: metad`, `spec/bias.py`): PLUMED `METAD` with `GRID_*`, diagonal `SIGMA`, `HEIGHT`, `PACE`,
optional `BIASFACTOR` + `TEMP` (well-tempered). Canonical state = the hills list in deposition order, held by the
Sidecar. The grid is derived from it (re-adding the hills in order reproduces it bit for bit).

| Item | Contract (= PLUMED 2.10 source) | Evidence |
|---|---|---|
| Kernel | v = h·(A·e^(−dp²) + B) for dp² = ½Σ((s_i − c_i)/σ_i)² < 6.25, else 0; A = 1/(1 − e^−6.25), B = −e^−6.25·A (the "stretch", kernel → 0 at the cutoff) | `MetaD::evaluateGaussianAndDerivatives`, `tools/Tools.h` |
| Grid | dx = (max − min)/nbin; periodic axes have nbin points (min + i·dx); values and derivatives at the points; a hill updates ceil(√12.5·σ/dx) points either side | `Grid.cpp` `Init`, `MetaD::getGaussianSupport` |
| Periodic difference | `Value::difference` with `Tools::pbc` (+100 offset rounding) | port |
| Bias at s for the height | PLUMED's spline on that grid (`GridBase::getValueAndDerivatives`, product-form Hermite with the stored derivatives) | port |
| WT height | h = h₀·exp(−V(s_b)/(k_B T (γ − 1))), V from the grid **without** hill b; k_B = 0.0083144621 kJ/mol/K (PLUMED's) | `MetaD::getHeight` |
| Hill centre | the §5.5 float64 readout at b, stored the way PLUMED stores every periodic value: `Value::applyPeriodicity` (min + difference(min, s), plus one period if below min), so it lies in [min, max) | `Value.h` `applyPeriodicity`; review P3 (a CV at +π stays on the grid) |

Replay against `plumed driver --noatoms` (READ + METAD, same parameters): centres **identical**, heights ≤ 3.8e-14
relative, V(s) ≤ 1.7e-12 kJ/mol, dV/ds ≤ 8.5e-12 kJ/mol/rad, each within a derived rounding bound; includes a case whose
hill support wraps onto itself (σ 1.2 on 12 bins) (`tests/metad/test_metad_grid.py`). The same holds for the hills the
MD deposited on the ala2 run (`tests/metad/test_metad_runner.py` check 2).

**Deposition steps.** A hill is deposited at every update boundary except the start of a fresh run (PLUMED: no hill on
the first step, `isFirstStep_`). Update boundaries are every `update_stride` segments (§4), so `pace` must equal
`segment_steps × update_stride` (checked at start). PLUMED deposits at `step % PACE == 0`; the two coincide when the
fresh run starts at a multiple of `pace` (e.g. 0); a run that stops off the grid and is extended stays on it (§3, §4).
A resumed or extended run does **not** skip the first boundary (PLUMED would after a restart): it must equal the
uninterrupted run.

**When a hill acts (decision D1 = PLUMED).** PLUMED adds hill b in `update()`, after the forces of step b have been
computed, so the force at R_b does not see hill b and the force at R_{b+1} does. Here:
1. at boundary b (context step count b) the CVs of R_b are read and sent to the Sidecar;
2. the MD runs `step(1)`: the force at R_b uses the table in force before hill b; the Sidecar deposits during it;
3. at step count b + 1 the table including hill b is committed (`setFunctionParameters` + `updateParametersInContext`);
   it governs steps (b + 1, …], i.e. the forces from R_{b+1} on;
4. then `step(n − 1)` to the next boundary.
Version records give the activation step b + 1 and `produced_at_step` b. The colvar row at b carries the version in
force at R_b. The hill of the last boundary of a run is deposited but its commit (at T + 1) is pending; it is stored in
the checkpoint (`lag_pending`) and done by the next `run()`.

Evidence (`tests/metad/test_metad_runner.py`, ala2, CUDA mixed, DeterministicForces): strict Sidecar run == a local
reference committing after `step(1)` bitwise; committing at b (one force evaluation early) diverges at the first
boundary after the first hill, so the test resolves a one-step timing error; the MD's committed table == the Sidecar
grid at every node (≤ 1.5e-14 kJ/mol; 1D and 3D tables also checked, `test_metad_grid.py`).

**Table interpolation (v0.3 §7.2).** The MD force comes from OpenMM's periodic cubic spline through the grid values;
PLUMED's force comes from its own Hermite form with the stored derivatives. Both differ from the exact kernel sum
between nodes. ala2 run, 20 hills, grid 60 × 50, σ = 0.35/0.30, 400 random points: V: OpenMM ≤ 7.8e-4 kJ/mol
(rms 1.2e-4), PLUMED ≤ 3.4e-3 (rms 2.4e-4); dV/ds: OpenMM ≤ 2.5e-2 kJ/mol/rad (rms 3.1e-3), PLUMED ≤ 0.33
(rms 1.3e-2), with max |dV/ds| 12.7. So the table force is not PLUMED's force; it is closer to the exact sum here.
This is a stated difference, not a bug; it shrinks with the grid spacing.

**Restart.** The active table is MD state (it is not in the OpenMM checkpoint); it is saved with the Sidecar state
(hills) and a commit pending at b + 1. Storage (since 2026-11-27, noted 2026-12-07): every float64-array table — the
MOLINK leg's active table, the tables and kernels in the Sidecar state — is written to `tables_<step>.npz` with the
checkpoint, state.json keeps `{"$npz": key}` placeholders and `sidecar.tables_file`; the TorchForce `PathBMetaD` active
table is a list and stays in state.json (`molink/runtime/sidecar_runner.py` `_checkpoint_arrays`,
`docs/design_boundary_binary.md` C2). On resume the table is set before stepping; the pending commit's target comes
from the Sidecar's READY (the target of its restored state); in strict mode its `update_id` is checked against the one
recorded in the MD checkpoint. MD crash with a pending commit, Sidecar crash + relaunch, and extending a finished run
are bitwise equal to the uninterrupted run (strict).

**async-lagged MetaD.** At b + 1 the MD commits the newest table received so far (produced at p ≤ b); intermediate
tables may be skipped (the table always contains every hill received). A different protocol from strict (§5.3).

**Integrators.** D1 relies on the force at R_b being evaluated at the start of the next step, as in OpenMM's built-in
integrators (tested: LangevinMiddle). A CustomIntegrator that evaluates forces at the end of a step would see the old
table at R_{b+1}; the runner logs a warning for any CustomIntegrator.

**Changing the bias between runs.** The Sidecar state records the bias definitions; a resume whose config differs
(e.g. another sigma, which would silently reinterpret the stored hills) is refused with `CONFIG_MISMATCH`. A path A
`update_schedule` cannot be combined with method `metad` (one method per Sidecar): refused at start.

**Non-periodic CVs (2026-10-19; user decisions N1–N4, `docs/archive/design_nonperiodic_tables.md`; evidence
`experiments/2026-10-19_nonperiodic_tables/RESULTS.md`).**

| Item | Contract | Evidence |
|---|---|---|
| Grid | PLUMED's: nbin + 1 nodes from GRID_MIN to GRID_MAX, hill support clipped at the edges | Sidecar vs `plumed driver`: centres identical, V ≤ 7e-15 kJ/mol (`test_metad_grid.py` non-periodic cases, 3 walkers WALKERS_MPI too) |
| MD table | non-periodic `Continuous{1,2,3}DFunction` = natural cubic spline through the nodes; OpenMM gives 0 (value and force) outside its range | S1 (Reference, CUDA double/mixed; not-a-knot control 0.10) |
| Clamp (N1) | the table argument is `min(max(cv, lo), hi)`, [lo, hi] = the interval if given, else the grid range: beyond it the bias keeps its boundary value and its force is 0 (no drop to 0) | `test_metad_nonperiodic.py` check 1: E ≤ 5e-13, F ≤ 3e-12 vs an independent spline |
| Clamp at a table end | pulled 8 ulp inside: OpenMM computes the last node as min + (n−1)·(max−min)/(n−1), which rounding can put below max, and its SplineFitter throws for an argument in between — **on every platform** (the CustomCVForce expression is evaluated on the host), which aborts the process. This also hits an unclamped CV that lands exactly there | `s1b.log`: grid [−0.8, −0.3]/20 aborts on Reference and CUDA at −0.3, not at −0.3 − 8 ulp |
| Outside the grid (N1) | a §5.5 readout outside the grid (the Sidecar's / PLUMED's test: a non-periodic axis accepts [min, max + dx)) stops the run with `CVOutsideGridError` before the colvar row or the sample of that step is written or sent; the last checkpoint is a clean resume point. Second line: the Sidecar answers `ERROR CV_OUTSIDE_GRID`, the MD raises `SidecarError` without relaunching (protocol §3). PLUMED stops at the first step outside; we only see the CV at boundaries, so an excursion between two boundaries is not detected (the clamp keeps it continuous) | check 5 (Reference), ala2 CUDA smoke c, `test_sidecar_outside_grid_error_code` |
| INTERVAL (N2) | PLUMED `METAD INTERVAL` (one non-periodic CV, `grid_min ≤ lo < hi ≤ grid_max`): grid nodes outside [lo, hi] hold the kernel at the nearest limit with derivative 0; a hill whose support crosses a limit updates the whole grid. The MD clamps at [lo, hi] | Sidecar vs PLUMED INTERVAL: identical centres, V ≤ 7e-15 (`test_interval_matches_plumed`); strict run vs PLUMED (check 3) |
| Mixed periodicity (N3) | refused at construction: an OpenMM table has one periodic flag | check 6 |

**FES (V6, `experiments/2026-10-19_wtmetad_fes/RESULTS.md`):** strict WT-MetaD on the exact x of the analytic double
well (barrier 8 kT), 32 replicas × 8 ns: the c(t)-reweighted FES equals the exact F(x) within statistical error over
U ≤ 12 kT (RMSE 0.037 kJ/mol, rms z 1.05). The bias estimate −γ/(γ−1)V deviates by up to 0.56 kJ/mol on the steep
sides (finite-σ smoothing suspected, not verified).

**Stated differences (V4, `v4.log`; 1D, grid [−1, 1]/80, σ = 0.05 = 2 dx, 299 WT hills, max |dV/ds| 121
kJ/mol/nm), vs the exact truncated-kernel sum:**
- interior cells: OpenMM V ≤ 3.9e-3 kJ/mol, dV/ds ≤ 0.57; PLUMED V ≤ 2.3e-3, dV/ds ≤ 0.39;
- the two cells at each grid edge: OpenMM's natural end condition (V'' = 0) gives dV/ds up to 6.4 (rms 1.6),
  PLUMED (stored derivatives) stays at 0.31. Keep the walls away from the last two cells.
- with INTERVAL, in the cell next to a limit: PLUMED's spline is not flat there (its inner node keeps its
  derivative): it differs from the clamped definition by up to 18 kJ/mol/nm, the MD's clamped natural spline by up to
  7.5; MD − PLUMED up to 0.07 kJ/mol and 18 kJ/mol/nm in that cell. Beyond one cell both are exactly constant.

**Limits.** Periodic CVs need the grid [−π, π]; non-periodic CVs as above; no mixing. 1–3 CVs. One MetaD bias per run.
Multiple walkers: §6. `state.json` grows with the hills (they stay there; the tables' storage: Restart above).

### 5.1 OPES_METAD on path B (Phase 4, 2026-10-20; `sidecar/methods/opes.py`, method `opes`; design `docs/archive/design_opes.md`, decisions P1–P4)

`kind: opes_metad` = PLUMED OPES_METAD with fixed SIGMA (P1). Canonical state = the compressed kernels (height, centre,
σ) in PLUMED's order + counter, sum_weights, sum_weights², Zed; it travels in the Sidecar state (D3), exact restart.

| Item | Contract (= PLUMED 2.10 `OPESmetad.cpp`) | Evidence |
|---|---|---|
| Constants | γ = BARRIER/kT unless BIASFACTOR (> 1 or `inf`); ε = e^{−BARRIER/((1−1/γ)kT)}; cutoff √(2 BARRIER/((1−1/γ)kT)); threshold 1; sum_weights₀ = ε^{1−1/γ} (NO_ZED: 1); kB = PLUMED's | O-V1 |
| V and weight | V = kT(1−1/γ) log(P/Z + ε), P = Σ kernels / sum_weights, **summed directly** (no grid); log weight at boundary b = V_b(s_b)/kT before kernel b | O-V1: every kernel, V, rct, zed, neff vs `plumed driver` within 10× measured rounding noise; nker identical |
| Deposition, timing | as MetaD (§5): every update boundary except the start of a fresh run; kernel b in the table committed at b + 1 (D1); pace = segment_steps × update_stride | O-V3: strict == local lag-1 reference bitwise; lag 0 diverges at the first boundary after the first kernel |
| σ, height, compression, Zed | σ = σ₀ (N_eff (d+2)/4)^{−1/(4+d)} unless FIXED_SIGMA, ≥ SIGMA_MIN; h = w Π σ₀/σ; merge into the nearest kernel (distance in its σ) below the threshold, recursively unless RECURSIVE_MERGE_OFF, periodic centres via `bringBackInPbc`; Zed by PLUMED's full or delta-kernel sum | O-V1 incl. merge decisions; negative controls ≥ 1.7e5× the tolerance |
| MD table | V at the grid nodes (user grid, P3), path B rules of §5 (periodic [−π, π], clamp, readout outside the grid stops the run, no mixing); table name `opes_<bias>`. MOLINK leg, 2-D non-periodic opes_metad / opes_explore (since module 0.8.22, noted 2026-12-07): the Sidecar sends `{kernels, zed, kdenorm}` instead of node values and builds no table, the module computes the table on the GPU; `OM_ES_OPES_TABLE=cpu` (default `gpu`) or `OM_ES_TABLE_FIT=host` restores node values (`sidecar/methods/opes.py` `opes_gpu_table_on`, `docs/design_opes_gpu_table.md`) | O-V2 (nodes = direct sum 4.4e-16), O-V3 (outside-grid stop), GPU smoke |

**Stated differences (O-V2, `experiments/2026-10-20_opes/RESULTS.md`).** (1) PLUMED's force is not −dV/ds: it
differentiates the shifted kernel as −d/σ·(shifted value); the gap kT(1−1/γ)/(q Z KDEnorm)·Σ h e^{−c²/2} d/σ
(q = P/Z + ε) is verified to 1e-13, and since e^{−c²/2} = ε by default it is of the order of the force where q ~ ε
(unexplored regions). (2) V has a derivative jump at each kernel cutoff; the table (a spline of V) smooths it. Double
well, 80 bins: table dV/dx − exact ≤ 6.8 kJ/mol/nm where q > 1e3 ε (max |dV/dx| 215), ≤ 45 where q < 10 ε; PLUMED's
force − exact ≤ 0.58 and ≤ 60 there. **FES effect (O-V4, `experiments/2026-10-20_opes_fes/RESULTS.md`):** on the double
well (8 kT, 32 × 8 ns) the reweighted FES equals the exact F within statistical error, and reweighting with the table
instead of the direct sum changes it by ≤ 0.016 kJ/mol (half its SE): not visible at FES level there.

**Limits.** No ADAPTIVE σ, NLIST, EXCLUDED_REGION, EXTRA_BIAS, CALC_WORK (P1/P2); EXPLORE is its own kind since 2026-11-18 (§5.1c). Several walkers: since 2026-11-23 (1120-08, `on_round` = PLUMED WALKERS_MPI; §6).
The Sidecar rebuilds the table at every deposition (Z and KDEnorm change V everywhere): each kernel is evaluated only in
its cutoff box (since 2026-11-02, `experiments/2026-11-02_perf_sidecar/RESULTS.md`); the kernels are cut into blocks of
128 by index, each block's per-node sum runs in kernel order and is cached, the table sums the blocks in order, and an
update recomputes only the blocks whose kernels changed (merge: one block; deletion by a recursive merge: the later
blocks; new kernel: the last block) (since 2026-11-25, user "修一修"). The table is a deterministic function of the
kernel list (cached == rebuilt from the state, bit for bit), differing from a single-sequence sum at the rounding level
(≤ 2 (n − 1) eps relative in P; `tests/opes/test_opes_table_blocks.py`; PTP1B timing
`experiments/2026-11-25_ptp1b_job_async/RESULTS.md`).

**lowrank_opes (2026-12-07; `kind: lowrank_opes`, method `lowrank_opes`, `sidecar/methods/lowrank_opes.py`; `docs/design_lowrank_opes.md`).** V(s) = kT(1−1/γ) ln(p(s)/Z + ε) with the OPES_METAD constants, no grid, any number of CVs; p = a mixture of R non-negative CP components in K local frames (1-D Gaussian bases), fitted by streaming weighted EM (weight e^{V_b(s_b)/kT}), frames frozen after `freeze_after`. Timing as §5.1 (b + 1 active); target `{bias: {mu, Q, pi, w, zed}}`. MD: `PathBLowRank` (`runtime/openmm_torchforce.py`, CustomCVForce of TorchForce CVs, 1-D factor tables + global parameters). The api refuses the MOLINK leg and walkers > 1. Tests `tests/opes/test_lowrank_*.py`.

**opes_kernels / kernel_table (2026-12-22; `sidecar/methods/opes_kernels.py`, `bias/kernel_table.py`, `PathBKernels` / `KernelTableBias`).** B(r) = pref · logaddexp(log p(y) − log Z, log ε), y = A r + b or y = r, log p = logsumexp_k(log(h_k / KDEnorm) − ½ Σ_j ((y_j − c_kj)/σ_kj)²): OPES_METAD's estimator (weights, KDEnorm, Zed, σ rescaling, compression) with **uncut, unshifted** Gaussian kernels, because the native module evaluates every kernel; the Sidecar uses the same function for the weights. σ, kernels and compression live in y. 1–8 dimensions, one walker, no grid (nothing stops outside a range). **Angles (module 0.8.27, 12-22):** along a periodic CV ½((y − c)/σ)² becomes (1 − cos(y − c))/σ² (von Mises; period 2π), and moments of a merge are taken on the shortest difference; an angle cannot enter a projection (A r has no period). Table full: the new kernel is merged into the nearest one (moments conserved) and counted in `forced_merges`. Timing as §5.1. `kernel_table` = such a table fixed from a file, no Sidecar; its arrays are kept in the run directory and compared on resume. Evidence `experiments/2026-12-22_opes_kernels/RESULTS.md`.

### 5.1f Composite: several adaptive table biases in one method (2026-11-23; `sidecar/methods/composite.py`, method `composite`, `PathBMulti`; design `docs/archive/design_multibias.md` §2, built on the §5 suggestions)

`sidecar: {method: composite}` with 1–4 biases of kind `opes_metad` / `metad` (config order = component order).

| Item | Contract | Evidence |
|---|---|---|
| Energy | V_total(x) = Σ_k V_k(s_k(x)); one table per component (TorchForce: one PathBMetaD each; MOLINK: one MOLINKForce each, M4: the CVs are evaluated once per component), same force group | MOLINK vs TorchForce double on both tables: E 5.9e-6 (bound 1.8e-5), F 2.3e-4 (bound 6.8e-4) |
| Pace | each PACE a multiple of segment_steps × update_stride; component k deposits at the update samples whose step is a multiple of its PACE | ox every 50, oy every 100 steps, both legs |
| Several deposits at one step | components in config order; each weight / height uses its own V_k only (= independent PLUMED actions without EXTRA_BIAS, `OPESmetad.cpp:1013-1015`) | each component vs `plumed driver` OPES_METAD on its samples: centres, σ, heights identical (difference 0) |
| Timing | one RESULT {table of every component}, b produced, b + 1 active (D1); the MD sets only tables that changed; one version, the version log names every component (`tables` summary per component) | strict == two independent OPESMethods + two tables, bitwise (Reference) |
| State, restart | Sidecar state {components: {bias: state}} in the MD checkpoint (D3); logs `hills_<bias>.jsonl` | MD crash with a pending commit + resume bitwise (Reference and MOLINK CUDA) |
| Errors | any component's MethodError (e.g. CV outside its grid) stops the run | — |
| Reweighting | `opes_dg`: w = exp((Σ_k V_k^final + U_static)/kT), OPES components only (MetaD needs c(t), refused) | `tests/analysis` composite: identity to 1e-9 |
| Frozen component (2026-11-25) | `sidecar.frozen_after_step: {bias: N}`: that component deposits only at update steps ≤ N, then its table stays; the others go on. N is in the Sidecar state (a resume with another N refuses) and in the identity (`biases.<bias>.frozen_after_step`, only when set). Names must be components, N an integer ≥ 0 | colvar and the other component's kernels = the unfrozen run bitwise; MD crash after the freeze + resume bitwise; changed N and a non-component name refused (`tests/opes/test_composite_runner.py::test_frozen_component`, Reference) |

**Limits.** Several walkers: §6 "Composite"; no OPES_EXPLORE / VES / OPES_EXPANDED / PBMetaD / eABF components; on the MOLINK leg the static biases stay in PathAMolink's own Force (no CVGraph S1 merge, which would put them in every table module). Evidence: `experiments/2026-11-23_opes_multiwalker/RESULTS.md`, `tests/opes/test_composite_runner.py`, `tests/molink/test_molink_composite.py`, `tests/analysis/test_opes_dg.py`.

### 5.1c OPES_METAD_EXPLORE on path B (2026-11-18; `sidecar/methods/opes_explore.py`, method `opes_explore`; design `docs/archive/design_opes_explore.md`, decisions OE1–OE5)

`kind: opes_explore` = PLUMED OPES_METAD_EXPLORE (`OPESmetad.cpp`, `mode::explore`) with FIXED_SIGMA (OE3). Same
kernel list / compression / Zed / table machinery as §5.1 (`OPESExploreMethod` subclasses `OPESMethod`); the
differences from OPES_METAD, all ported from the source:

| Item | OPES_EXPLORE | PLUMED |
|---|---|---|
| Estimated distribution | the target p_WT ∝ P^(1/γ) itself, from **unweighted** kernels: height = Π(σ0/σ) (= 1 with fixed σ); the log weight is still computed and logged but not used | :1012–1017, :1042–1045, :1100–1108 |
| KDE normalisation | counter (number of deposited kernels), not sum_weights | :720, :812, :1043 |
| Bias | V = (γ − 1)·kT·log(p/Z + ε); prefactor γ − 1; BIASFACTOR = inf refused | :399–405, :966–976 |
| σ | the user's SIGMA × √γ is σ0 (the target is wider) | :426–430 |
| ε, cutoff, sum_weights₀ | ε = exp(−BARRIER/((γ−1)kT)); KERNEL_CUTOFF = √(2·BARRIER/kT) (no prefactor); sum_weights₀ = ε^(γ−1) | :437, :441, :446–450 |
| No EXTRA_BIAS | as PLUMED | :515–521 |

Timing (D1, first boundary of a fresh run deposits nothing), table rules (periodic [−π, π], clamp, outside-grid stop,
no mixing, 1–3 dimensions), and the stated differences of §5.1 (PLUMED's force ≠ −dV/ds; derivative jump at the
kernel cutoff smoothed by the table) apply unchanged. PLUMED's EXPLORE **without** FIXED_SIGMA rescales σ with the
counter at every PACE (:1081–1089) — a different algorithm; our replay always passes FIXED_SIGMA. Table name
`opesexplore_<bias>`. Force backends: TorchForce (PathBMetaD, OE4) and, since 2026-11-18, MOLINK (PathBMolink: the same
table in the module, the same spec code `_init_table_spec`; crash-resume bitwise, final table vs TorchForce within 3× its
mixed-vs-double noise, `experiments/2026-11-18_molink_new_tables`).

Evidence: OE-V1 (`tests/opes_explore/test_opes_explore_replay.py` vs `plumed driver --noatoms` OPES_METAD_EXPLORE; 6
cases incl. compression / recursive merge / non-periodic): centres, σ, heights identical, other quantities ≤ 8.9e-15
(plumed_all and plumed4dev); OE-V2/V3 (Reference): table = direct sum at the nodes, strict == local lag-1 bitwise,
crash-resume bitwise, outside-grid stop; ala2 CUDA smoke via api.Job incl. resume (`experiments/2026-11-18_opes_explore`).
Not done: OE-V4 (exploration speed vs reweighted-FES error, long run).

### 5.1d VES_LINEAR_EXPANSION on path B (2026-11-18; `sidecar/methods/ves.py`, method `ves`; design `docs/archive/design_ves.md`, V1–V6 + §7)

`kind: ves` = PLUMED VES_LINEAR_EXPANSION (BF_LEGENDRE for non-periodic CVs, BF_FOURIER for periodic ones, unscaled)
+ OPT_AVERAGED_SGD (diagonal Hessian) + TD_UNIFORM or TD_WELLTEMPERED. 1–3 CVs. The MD sees V = Σ ā_i f_i(s) as a path B
table (`ves_<bias>`, PathBMetaD host) on the basis interval with `grid_bin` bins (= PLUMED GRID_BINS).

| Item | Contract (= PLUMED 2.10.1 `src/ves`) | Evidence |
|---|---|---|
| Basis | t = (s − mean)·(intrinsic range / range), clamped outside [min, max] (then derivatives 0); periodic s first through `applyPeriodicity` (as every PLUMED argument; moves s by ≤ 9e-14) | VE-V1 bitwise (Legendre), ≤ 1e-13 (Fourier WT) |
| Samples | one per segment boundary (incl. the initial sample of a fresh run, as PLUMED's step 0); only samples with every CV inside the interval enter the running means of f and f² | VE-V1; VE-V3 (outside run) |
| Iteration (every update boundary but the initial one) | g = ⟨f⟩_p − ⟨f⟩_π; H = β(⟨f²⟩ − ⟨f⟩²); no samples → no update (cleared g / H) but the iteration count advances; aux −= μ(g + H(aux − ā)); ā += (aux − ā)/(n + 1); means reset | VE-V1: a, aux, g, H per iteration bitwise (Legendre) |
| Target | uniform: ⟨f⟩_p = analytic uniform integrals (1, 0, …); welltempered: every `targetdist_stride` iterations F = −V(ā) + kT·logp_prev (min 0), logp = βF/γ, p = e^(−logp) normalised with trapezoid weights (periodic all dx, non-periodic half ends), ⟨f_0⟩_p = 1; starts uniform | VE-V1 incl. 2D |
| MD | table nodes = analytic V (≤ 6e-14); interior spline error O(h⁴) (ratio 17.8 for 2× bins); outside the interval: boundary value, zero force, **no stop** (unlike §5 N1) | VE-V2 |
| Runs | strict == local lag-1 reference bitwise; crash + resume bitwise; outside-interval run completes, samples dropped | VE-V3 (`tests/ves`); ala2 CUDA smoke via api.Job |

**Stated differences.** ⟨f⟩_π is a boundary-subsampled estimator (PLUMED averages every step): update_stride samples
per iteration (the first one +1); with 2+ CVs, PLUMED zeroes the force on every CV when one is outside the interval,
our clamped table keeps the force on the inside ones; a resumed run does not skip its first boundary (PLUMED's RESTART
would). **Limits.** One walker; TorchForce and (since 2026-11-18) MOLINK legs, the MOLINK host keeps the no-stop rule
(`experiments/2026-11-18_molink_new_tables`); no FULL_HESSIAN, BIAS_CUTOFF, MASK,
EXP_DECAYING_AVER, OPTIMIZATION_THRESHOLD, SCALED, other BF_/TD_/OPT_, COEFFS files. Evidence:
`experiments/2026-11-18_ves/RESULTS.md`.

### 5.1e OPES_EXPANDED (umbrella line) on path B (2026-11-18; `sidecar/methods/opes_expanded.py`, method `opes_expanded`; design `docs/archive/design_opes_expanded.md`, EX1–EX6 + §7)

`kind: opes_expanded` = PLUMED OPES_EXPANDED with one ECV_UMBRELLAS_LINE embedded (the CVs and umbrella parameters are
given directly; PLUMED's ARG would be the ECV components). 1–3 CVs. Table `opesexp_<bias>` on a user grid (PathBMetaD
host); table rules as §5 (periodic [−π, π], clamp, a readout outside the grid stops the run, no mixing).

| Item | Contract (= PLUMED 2.10.1 `OPESexpanded.cpp`, `ECVumbrellasLine.cpp`) | Evidence |
|---|---|---|
| States | n = 1 + round(L/(σ·SPACING)) centres on the line CV_MIN → CV_MAX (midpoint if 1); all-periodic full-period lines drop the duplicate last centre; ADD_P0 prepends Δu = 0; Δu_k = Σ_j ½(difference(c_jk, s_j)/σ)² (periodic s through applyPeriodicity) | EX-V1 (incl. 18 + P0 periodic) |
| Bias | V = −kT(diffMax + log(Σ e^{diff−diffMax}/N)), diff_k = −Δu_k + ΔF_k/kT; no bias (all-zero table) before the initialisation | EX-V1 bitwise; EX-V2 nodes ≤ 3e-13 |
| Observation | first step skipped (except OBSERVATION_STEPS = 1); observations at update boundaries; at the n-th: init (first point clamped at BARRIER/kT, then the running log-mean-exp, PLUMED's branches), counter = 1, no update that step | EX-V1 incl. obs = 1 |
| Update | every later update boundary: updateDeltaF with V(s) of the current ΔF (D1: the new table acts from b + 1) | EX-V1; EX-V3 strict == lag-1 bitwise, lag-0 diverges at init + 1 segment |
| Restart | ΔF, counter, rct and the pending observations in the Sidecar state (D3); crash inside the observation phase or after the init + resume bitwise | EX-V3 |

Unchanged (all-zero) tables are not committed and do not bump the version (SidecarRunner `_set_target`). **Limits.** One
walker; TorchForce and (since 2026-11-18) MOLINK legs (`experiments/2026-11-18_molink_new_tables`); no MULTITHERMAL / MULTIBARIC (need an energy channel, design §3.4),
LINEAR / CUSTOM / UMBRELLAS_FILE ECVs, LOWER_HALF_ONLY, WALKERS_MPI, DELTAFS / STATE files. Evidence:
`experiments/2026-11-18_opes_expanded/RESULTS.md`.

### 5.1b PBMetaD on path B (2026-11-18; `sidecar/methods/pbmetad.py`, method `pbmetad`, `PathBPBMetaD`; design `docs/archive/design_pbmetad.md`, decisions PB1–PB5)

`kind: pbmetad` = PLUMED PBMETAD (`src/bias/PBMetaD.cpp`) with GRID_*, fixed SIGMA per CV, one shared HEIGHT, optional
BIASFACTOR; TEMP is required (kT enters the combination). Canonical state = the hills of every family (CV) in
deposition order, held by the Sidecar (D3); the grids are derived (re-adding the hills reproduces them bit for bit).

| Item | Contract (= PLUMED 2.10.1) | Evidence |
|---|---|---|
| Families | one 1-D bias per CV (no PF), each its own PLUMED grid / Hermite spline; periodic CVs need [−π, π]; periodic and non-periodic CVs may be mixed; any N | PB-V1 |
| Kernel | h·e^(−dp²) for dp² = ½(Δ/σ)² < 6.25, 0 beyond — **no stretch** (PBMetaD.cpp keeps stretchA = 1, stretchB = 0, :306–307; METAD stretches). Support ceil(√12.5·σ/dx) | PB-V1; negative control: MetaD's stretched kernel moves heights 1.6e-3 relative |
| Deposition | every update boundary except a fresh run's first (D1 timing as §5); V_i at s_i read before any hill of the round; height_i = h₀·softmax_i(−V_i/kT) (bmin-shifted, PLUMED's order), WT: × e^(−V_i/(kT(γ−1))) with the family's own V_i; one hill per family, centre via applyPeriodicity | PB-V1: centres identical, heights ≤ 3.7e-15 relative vs `plumed driver`, 5 cases (2 periodic / 2 non-periodic / 4 mixed, WT and not) |
| V_pb and force | V_pb = bmin − kT ln(Σ e^((bmin−V_i)/kT)/N); dV_pb/ds_i = softmax_i·dV_i/ds_i | PB-V1: V_pb ≤ 7e-15 kJ/mol, dV/ds ≤ 5e-13 |
| MD force | CustomCVForce with N `Continuous1DFunction`s and the same bmin-shifted expression (exact, not an approximation); non-periodic arguments clamped to the grid (8 ulp inside), a readout outside a family's grid stops the run (`CVOutsideGridError`, N1); commit = concatenated family tables, changed tables updated, one `updateParametersInContext` | PB-V2 (Reference): E ≤ 7e-15 kJ/mol, F ≤ 1.4e-8 kJ/mol/nm vs scipy splines + log-sum-exp; ~800 kT tables stay finite (unshifted: inf) |
| Runs | strict == local lag-1 reference bitwise; MD crash with a pending commit + resume bitwise; outside-grid clean stop | PB-V3 (`tests/pbmetad`); ala2 CUDA smoke via api.Job incl. resume |

**Limits.** One walker (PB4); no ADAPTIVE, TAU, SELECTOR, PF, INTERVAL, grid-less mode (PB1–PB3); TorchForce leg, and since 2026-11-18 the MOLINK
leg (`PathBPBMolink`, module 0.8.7 `pb_*` families: the same bmin-shifted sum with the softmax force written directly,
N <= 64; `docs/archive/design_pbmetad_molink.md`, `experiments/2026-11-18_pbmetad_molink/RESULTS.md`). The table interpolation differences of §5 apply per
family. E underflows only if every V_i/kT > ~745 (§3.6 of the design). Evidence: `experiments/2026-11-18_pbmetad/RESULTS.md`.

### 5.2 Subsampled eABF + CZAR on path B (Phase 4, 2026-10-20; `sidecar/methods/eabf.py`, `PathBEABF`, method `eabf`; design `docs/archive/design_abf.md`, decisions A1–A6)

`kind: eabf`, one CV (A3) or two CVs (2026-11-03, `docs/archive/design_abf_2d.md`, decisions B1–B6; three are refused).
PLUMED DRR semantics (2.10 `src/drr`) except where stated; no PLUMED oracle (the local build has no DRR action).

| Item | Contract | Evidence |
|---|---|---|
| Extended variable | λ = x₂ − x₁ of a dummy pair (mass 2m each, m = κτ²/4π²; k = 0 bond; zero charge / LJ in NonbondedForce; other all-particle forces refused; without PBC a tether on the pair's centre and y, z, which exerts no force on x₂ − x₁) | A-V2; smoke 3 |
| Force | `½κ d² + U(λ')`, d = ξ − λ (wrapped for a periodic CV), λ' = λ wrapped (periodic) or clamped 8 ulp inside the grid; optional walls κ_w (λ − at)² beyond `at`; defaults κ = kT/width², τ = 0.5 ps | A-V2: E ≤ 2.3e-13, F ≤ 2.8e-13 vs analytic |
| Statistics | every boundary sample (incl. the start) feeds the ABF grid over λ (brought back into the domain) and the CZAR grid over ξ with the spring force κ(ξ − λ); samples outside a grid are not counted, the run goes on (A5) | A-V1 vs numpy reference, negative controls |
| Bias table | U at the λ bin edges, U(e_{j+1}) = U(e_j) + factor_j ⟨κ(ξ−λ)⟩_j width, factor = clamp(2 count / FULLSAMPLES − 1, 0, MAXFACTOR); periodic: mean slope removed (closure) | A-V1 |
| Timing | as MetaD D1 (A2): the table of boundary b is committed at b + 1 | A-V3: strict == local lag-1 reference bitwise; lag 0 diverges |
| Restart | Sidecar state = both grids (counts, sums) + sample count; dummies in the OpenMM checkpoint | A-V3: crash + resume bitwise |

**Two CVs (`EABF2DMethod`, B1–B6).**
- Per CV: a dummy pair (λᵢ = x₂ᵢ − x₁ᵢ, its own k = 0 bond; without PBC its tether origin is offset in y, `PAIR_Y0`),
  κᵢ = kT/wᵢ², mᵢ = κᵢτᵢ²/4π², optional per-CV kappa / tau / maxfactor / walls. Both CVs periodic (grid [−π, π]) or
  both non-periodic; mixed is refused (one periodic flag per OpenMM table, B3).
- Statistics: PLUMED's N-D grids (`DRRGridND`; address Σ shiftsᵢ·indexᵢ, first CV fastest); the CZAR gradient per axis
  with DRR's 1D stencils along that axis; `store_getbias` clamps the factor by MAXFACTORS[i] component after component
  (as PLUMED). Evidence B-V1: counts identical, sums / bias forces / CZAR ≤ 7.7e-12 vs an independent numpy reference.
- Bias table: `Continuous2DFunction` on the bin-edge nodes ((n₁+1)×(n₂+1), first CV fastest), U = the least-squares
  potential of the ABF bias field bᵢ = factorᵢ⟨fᵢ⟩ (`GradientIntegrator`: node Laplacian, Neumann / periodic, U(node 0)
  = 0, factorised once, direct solve). **Only the conservative part of PLUMED's per-bin bias force acts on λ (B2).**
  Evidence B-V2: second order, pure curl → |U| ≤ 1.7e-3 of a same-size gradient field's, 1D = cumulative sum,
  deterministic.
- Output: the CZAR gradient is not integrated during a run (B5); `czar_fes_2d` integrates it offline on the sampled
  bins (largest connected set).
- Evidence B-V3 / B-V4: forces vs analytic with a bilinear table E ≤ 4.5e-13, F ≤ 1.2e-12 (with walls and clamp);
  strict == local lag-1 reference bitwise, lag 0 diverges; MD crash + resume bitwise; the 1D run is bitwise unchanged
  by the 2D code. `tests/eabf/test_eabf_2d.py`, `experiments/2026-11-03_eabf_2d/RESULTS.md`.
- FES level (B-V6, 2026-11-04): on MullerBrown2D (0.05 nm bins) **not matched** — mostly the CZAR stencil's
  discretisation error on a grid twice as coarse as the narrowest well, the rest not attributed; the two-CV CZAR is not
  validated at the FES level there (`experiments/2026-11-04_eabf_2d_fes/RESULTS.md`). On a smooth curved double well
  (`experiments/2026-11-04_eabf_2d_fes_v2/RESULTS.md`) the offline FES integrated over one mask common to all replicas
  (bins with >= 5 samples in each) agrees within statistical error (RMSE 0.089 kJ/mol, rms z 1.13; barrier +1 kJ/mol
  control rms z 5.2); per-replica masks do not. **Offline FES of several replicas must use a common mask that leaves out
  bins with very few samples:** `czar_fes_2d(methods, min_count)` does this since 2026-11-04 (a list of replicas → one
  common mask; min_count has no default).

**Stated differences from PLUMED DRR:** statistics only at segment boundaries (FULLSAMPLES counts boundary samples);
λ integrated by the system's integrator (its temperature and friction, not DRR's FRICTION / EXTTEMP); the bias acts
through a spline of its integral (PLUMED applies the piecewise-constant force directly); periodic closure of the table.
FES-level check (A-V4, double well 8 kT, 32 × 48 ns, `experiments/2026-10-20_eabf_fes/RESULTS.md`): the CZAR FES
equals the exact F within statistical error; naive ABF over λ deviates up to 4.8 kJ/mol and equals the
spring-convolved A_λ within its SE (the expected finite-κ bias).

## 6. Multiple walkers (Phase 3, decision D2: one shared Sidecar, ZeroMQ instead of MPI; protocol in `docs/protocol.md` §7)

N walkers are separate MD processes, each with its own System/Context, positions, velocities and seeds. They share one
bias: the Sidecar's hills.

**strict = PLUMED METAD with `WALKERS_MPI`** (`MetaD::update`, walkers_mpi branch):
- **Deposition round.** At every update boundary b, the update samples of all N walkers form one round, in which:
  - every walker's height is computed on the grid as it was **before** the round;
  - for well-tempered MetaD, the height takes PLUMED's round trip h·γ/(γ−1) followed by ·(γ−1)/γ, which can change
    it by an ulp;
  - the hills are added in walker order 0, 1, …, N−1.
- **Timing.** Every walker receives the same table and commits it at b + 1 after `step(1)`, as for one walker (D1).
  So hill (b, k) acts on every walker from its force at R_{b+1}.
- **Barrier.** A walker cannot pass an update boundary before every walker has reached it, like the MPI barrier.

**async (multiple walkers).**
- Each walker's hill is added as its sample arrives: height from the grid at that moment, no rescale, arrival order.
- Each walker commits the newest table it has received at b + 1. There is no barrier at update boundaries, but
  checkpoints are sync points, so the walkers stay within one checkpoint interval of each other.
- This is a different protocol from strict, closer to PLUMED's `WALKERS_DIR`.
- It is not reproducible: after a crash, a resume or a relaunch, every hill is still deposited exactly once, but the
  order (and with WT the heights) can differ from an uninterrupted run.

**Restart.**
- Walkers checkpoint at the same steps, and a Sidecar state is a consistent cut across them (protocol §7).
- A walker crash stops the whole job. The same command resumes every walker from their newest common checkpoint. In
  strict mode the resumed run equals the uninterrupted one, including when the walkers had stopped at different
  checkpoints.
- A Sidecar crash is relaunched by the launcher. In strict mode the run again equals the uninterrupted one.
- One walker cannot be restarted on its own while the others go on.

**Evidence.**
- `tests/metad/test_metad_grid.py`: 3 walkers × 149 rounds of `MetaDMethod.on_round` vs `mpirun -np 3 plumed
  driver --multi 3` with WALKERS_MPI: centres identical, heights within the rounding bound; without rounds the heights
  move by 6.6e-2 (negative control).
- `tests/protocol/test_multiwalker.py` (3 fake walkers): rounds equal the in-process reference; Sidecar kill + relaunch
  resyncs each walker exactly once with identical hills; a lost RESULT re-attaches only that walker; a walker behind
  the shared state is refused (start barrier and re-attach); walkers with different run layouts are all refused;
  async + relaunch: no false conflict, every (step, walker) hill once.
- `tests/metad/test_metad_multiwalker.py` (2 ala2 walker processes started by the launcher): strict == a local
  two-Context reference bitwise; hills == `plumed driver --multi 2` WALKERS_MPI; walker crash + resume of all walkers,
  Sidecar crash + relaunch, and walkers left at different checkpoints (resumed from the older one) are all bitwise
  equal to the uninterrupted run; async: every (step, walker) hill exactly once, also after a walker crash and rerun.

**OPES_METAD (2026-11-23, 1120-08, `OPESMethod.on_round`).** strict = PLUMED OPES_METAD with WALKERS_MPI
(`OPESmetad.cpp:1007-1235`): in each round every walker's log weight is its V(s_w) under the bias before the round;
sum_weights / sum_weights² grow by the sum over walkers and the counter by the number of walkers (so N_eff and the
rescaled σ are common); kernels are added in walker order with compression; Zed is recomputed once after the round.
async: each walker's kernel as its sample arrives (a single-walker update each). Timing, barrier and restart as for
MetaD above. Evidence: `tests/opes/test_opes_multiwalker_replay.py` vs `mpirun -np N plumed driver --multi N` (centres
identical, the rest within 10× the measured rounding noise; sequential deposition as negative control);
`tests/opes/test_opes_multiwalker_runner.py`, 2 ala2 walker processes (CUDA mixed): strict == local reference bitwise,
walker crash + resume and Sidecar crash + relaunch bitwise, async each (step, walker) kernel once.

**Composite (2026-11-25, `CompositeMethod.on_round`).** Each round goes to
every component (config order) marked as updates only where the step is a multiple of its PACE and ≤ its
`frozen_after_step` (one round = one step: a component takes the whole round or none), through the component method's
own `on_round` (OPES as above, MetaD as above); components do not see each other (= two PLUMED bias actions, each with
WALKERS_MPI). strict / async, barrier and restart as above. Evidence: `tests/opes/test_composite_multiwalker_runner.py`
(2 ala2 walker processes, OPES + well-tempered MetaD, CUDA mixed): strict == local OPESMethod + MetaDMethod given the
filtered rounds, bitwise; each component == `plumed driver --multi 2` WALKERS_MPI on the run's samples; walker crash +
resume bitwise; a frozen component takes no walker's samples after its step, and with a freeze in the real 2-walker run
strict == the local reference bitwise, crash + resume bitwise, async each (step, walker) deposited once per component
and every commit produced <= activation - 1 (`experiments/2026-11-25_composite_mw_accept/RESULTS.md`). api
multi-walker Jobs on both legs: `tests/api/test_api.py::test_multiwalker_composite_via_system_loader` (Reference),
`tests/molink/test_molink_composite.py::test_job_composite_multiwalker` (MOLINK, CUDA).

**Per-walker systems and GPUs (api, 2026-11-25).** `system: {loader: ..., walkers:
{k: {loader params}}}` gives walker k its own loader parameters (e.g. another `system` / `pdb` as its start; `loader` and
`walkers` cannot be overridden; only with sidecar.walkers > 1; keys 0..K-1). The method contract is unchanged: one shared
bias, the same multi-walker rules as above. W1: before any process starts, the launcher resolves the CVs on every
distinct walker System and refuses unless every walker gets walker 0's CV atoms. W2: `run.walker_gpus: [g_0, ...]` (one per
walker) starts walker k with CUDA_VISIBLE_DEVICES = the launcher's visible device g_k; not in the identity (as the
platform properties). run.json records each walker's loader parameters and walker_gpus. Evidence:
`tests/api/test_api.py::test_walker_systems_*`, `test_walker_gpus_argv` (CPU).

**Limits.**
- Only `metad`, `opes` and `composite` of metad / opes components (the other methods refuse walkers > 1).
- The walkers must use the same `segment_steps`, `checkpoint_every`, start step and total steps; the start barrier
  refuses them otherwise.
- Tested with 2 (MD) and 3 (protocol) walkers on one node over IPC. Walkers on several nodes (`tcp://`) are deferred.
- Several walker processes sharing one GPU (e.g. NVIDIA MPS) is a deployment choice, not part of these semantics; its
  performance is to be measured on a 4090/5090.

## 7. Force backends (MOLINK leg, 2026-11-05; `docs/archive/design_molink_leg.md`)

- `run.force_backend: torch` (default) puts path A on a TorchForce; `molink` puts the static biases on a MOLINKForce
  running the C ABI module `ost_geom_bias` (`runtime/molink_force.py` `PathAMolink`). Same CV / bias semantics as §1–§2
  (M1: distance / angle / torsion / position with single-atom points; harmonic / upper_wall / lower_wall), same global
  parameter names and order, same float64 §5.5 readout. Coordinates reach the module as float32 (MOLINK ABI), also on a
  double Context. Unsupported kinds are refused, never silently computed by TorchForce. Where "no atomics" is stated
  below, the module's reductions and gathers use fixed orders, so a call is bitwise reproducible
  (`experiments/2026-11-10_molink_a2_groups/RESULTS.md`).
- Path B (M2, 2026-11-05): metad / opes_metad tables (`PathBMolink`; since 2026-11-18 also opes_explore / ves /
  opes_expanded, same spec code as PathBMetaD; pbmetad on `PathBPBMolink`, module 0.8.7) and eabf (`PathBEABFMolink`)
  run on the same module. Since 2026-11-20 a job with static biases and a table bias puts both in one MOLINKForce by
  default (`PathAMolink(merge=True)`, `run.cv_sharing`, identity `platform.molink_merged_force`,
  `docs/archive/design_cvgraph.md` S1: same energies / forces to float32 summation, not the same bit pattern as two
  Forces). Table spline coefficients are OpenMM's own SplineFitter coefficients (decision K2 (a)), so the bias equals
  PathBMetaD / PathBEABF to rounding (`experiments/2026-11-05_molink_m2/RESULTS.md`): computed on the host, except a 2-D
  non-periodic table since module 0.8.21 (noted 2026-12-07), which is fitted on the device (`table_fit`: only node
  values are uploaded; coefficients bitwise those of the host fit; `OM_ES_TABLE_FIT=host` restores the host fit;
  `runtime/molink_force.py` `table_fit_on`, `docs/design_gpu_spline.md`); since 0.8.22 such opes_metad / opes_explore
  tables are built on the GPU from the Sidecar's kernels (§5.1 MD table).
- CV kinds on the module (module version = first with it):
  - coordination / contacts (M3, 0.3.0, 2026-11-07): §1.1, same pair list `cv.pairs.pair_indices`, same switch and
    taper, per-pair minimum image; pair sums in double, no atomics (`experiments/2026-11-07_molink_coordination/RESULTS.md`).
  - alpharmsd / antibetarmsd (§1.3, same segments / reference / switch / bond length / strand translation and strands
    cutoff as the TorchForce leg): `type: drmsd` since M3; `optimal` / `simple` since 0.8.1 (2026-11-13, A4): after the
    same segment preparation, D = RMSD to the reference centred with the mean, uniform align = displace weights 1/30,
    OPTIMAL rotation by Jacobi (held fixed, w' = w), SIMPLE none, as `rmsd.segment_msd`; separate segment kernel, no
    atomics (`experiments/2026-11-13_molink_ss_rmsd/RESULTS.md`).
  - rmsd (R1, 0.4.0, 2026-11-08; `docs/archive/design_molink_leg.md` §3.1): §1.2 optimal / simple, squared, align /
    displace weights, chaining iff pbc and > 1 atom, as the TorchForce leg; the 4x4 eigenproblem by cyclic Jacobi in
    double in the module (at most 10 sweeps, stops at an exactly zero off-diagonal); w' != w uses PLUMED's first-order
    perturbation as MSDBlock; no atomics (`experiments/2026-11-08_molink_rmsd/RESULTS.md`).
  - gyrate (0.4.1, 2026-11-08): §1.3 RADIUS as a kind-9 MSD entry with reference 0, SIMPLE, weights 1 / masses, atoms
    made whole by chaining (`msd_whole` 1, the §1 group rule, module 0.8.6; 0.4.1–0.8.5 runtimes sent `msd_whole` 2 =
    against the first atom).
  - hydration (0.5.0, 2026-11-10; A1 of `docs/archive/design_molink_leg.md` §3.2): §1.4 as cv_kind 10, every solvent x
    solute pair on every call, pair vectors minimum-imaged iff the CV uses PBC. The product is exact (warp prefix /
    suffix products, no log / exp, no floor), so a saturated solvent atom (some q = 0) has an exactly zero gradient; the
    TorchForce leg's exp(sum log max(q, 1e-30)) differs by < ~1e-19 per solvent atom. At most 256 solute atoms per CV
    (create error beyond). No atomics (`experiments/2026-11-10_molink_hydration/RESULTS.md`).
    With molink's neighbor list (0.7.0, 2026-11-11; `hydration_neighbor_list=True`): pairs from the runtime's list
    "hyd<CV index>" (solvent, solute, d_max = r_off; needs a NonbondedForce with a cutoff >= r_off); pairs not in it are
    beyond the cutoff, where q = 1 exactly, so value and forces equal the all-pairs ones bit for bit
    (`experiments/2026-11-11_molink_neighbor_hydration/RESULTS.md`). Comparing whole trajectories of two Contexts needs
    DeterministicForces on both: by default OpenMM CUDA's own forces differ between Contexts at the rounding level,
    with or without a neighbor list (`diag_dynamics2.log`).
  - group points and combine (0.6.0, 2026-11-10; A2): points of distance / angle / torsion / position may be groups (§1
    group point and PBC rules: COM by default, CENTER with `center: geometric`, atoms made whole by chaining when the CV
    uses PBC since 0.8.6, up to 0.8.5 against the first atom); combine (§1) over any non-combine CV of the module,
    periodic arguments wrapped; arguments no bias uses are added to the module. At most 128 group points per module.
  - pathmsd (A3 = R2, 0.8.0, 2026-11-11): §1.2 PATHMSD s / z as cv_kind 12; every frame is an OPTIMAL squared MSD entry
    of the RMSD kernel (own align / displace weights, chaining iff the CV uses PBC and has > 1 atom, as CVSet), the s
    and z CVs of one path share the frames; s / z and ds/dd_k by one thread per path CV in frame order, dE/dd_k summed
    over the path CVs in order; no atomics (`experiments/2026-11-11_molink_pathmsd/RESULTS.md`).
  - Steinhardt, drmsd, trig / cvpath: §1.5, §1.1, §1.6.
- Async execution (`run.molink_async`, default false; 2026-11-24, user "做"): every MOLINKForce of the job (path A,
  path B, composite components) gets molink's `setAsyncExecution(True)` before the Context is created: gather on the
  Context's stream, module / neighbor-list conversion / scatter on a side stream overlapping OpenMM's bonded /
  nonbonded / PME, joined in post-computation (molink/docs/MOLINK_ASYNC_EXECUTION_DESIGN.md; needs molink's async build,
  async-20261124T204854 or later, refused with force_backend torch). Same numbers as synchronous: colvar / kernels
  bitwise on vs off and across a switch on resume (`tests/molink/test_molink_async.py`; molink's own checks of forces,
  trajectories and checkpoint restarts), so recorded in run.json, not part of the identity. Timing:
  `experiments/2026-11-24_layer_streams/RESULTS.md` (5090, PTP1B).
- Identity: with molink the identity's platform section records `force_backend: molink`; TorchForce runs' identity is
  unchanged. Changing the backend on a resume refuses like a platform change (allow_platform_change=True overrides).
- Evidence (`experiments/2026-11-05_molink_m1/RESULTS.md`): energy / forces vs TorchForce double within 3x TorchForce's
  own mixed-vs-double difference (periodic triclinic and non-periodic), setParameter on the next evaluation, SegmentRunner
  resume bitwise, api round trip.
