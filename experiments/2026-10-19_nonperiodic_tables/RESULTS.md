# Path B non-periodic tables (2026-10-19, 181, openmm_dev)

Design: `docs/design_nonperiodic_tables.md` (§6 lists S1–V6). The user decided N1–N4 as proposed (2026-10-19). S1
and V2 were done before the decision, without runtime changes; V1, V3–V5, the GPU smoke and the regression runs after
the implementation. V6 (FES on the analytic double well) is a long job and is not done.

## Summary

| Step | Result |
|---|---|
| S1 OpenMM non-periodic tables | natural spline; exactly 0 outside; `min`/`max` clamp works (Reference, CUDA double/mixed) |
| S1b spline-end abort | OpenMM aborts the process for an argument between its last node and max (rounding); clamp limits pulled 8 ulp inside |
| V2 Sidecar grid vs PLUMED | identical centres, V ≤ 7e-15 kJ/mol; edge clipping exercised; 3-walker WALKERS_MPI too |
| V3 INTERVAL vs PLUMED | identical centres, V ≤ 7e-15; whole-grid updates exercised |
| V1 path B force on a non-periodic CV | E ≤ 5e-13, F ≤ 3e-12 vs an independent spline; clamp outside grid / interval |
| V5 runner (Reference, analytic double well) | strict == local reference bitwise; lag-0 control diverges at step 75; hills == PLUMED (also with INTERVAL); crash + resume bitwise; outside grid stops cleanly; Sidecar error code; mixed periodicity refused |
| V4 interpolation | stated differences (edge cells, interval limit cell), below |
| GPU smoke (ala2, CUDA mixed, graphs) | intra- and cross-molecule distance WT-MetaD with walls, hills == PLUMED; narrow grid stops cleanly |
| Regression | `tests/metad` (runner + multiwalker, incl. both PLUMED replays = STATUS item 1) 17 passed; `tests/sidecar` + `tests/protocol` + `tests/spec` 47 passed |

## S1: what OpenMM 8.5.2 non-periodic tables do

```bash
cd experiments/2026-10-19_nonperiodic_tables
/home/ruigengji/miniforge3/envs/openmm_dev/bin/python s1_table_smoke.py   # writes s1.log, s1_results.json
```

Setup: one particle, no PBC, CV s = x (and y) through `CustomExternalForce` inside `CustomCVForce` (path B structure,
trivial CV, no torch). 1D grid [−0.7, 1.3], 13 nodes; 2D grid 13 × 10 nodes. References are independent:
`scipy.interpolate.CubicSpline(bc_type="natural")`.

| Question | Reference double | CUDA double | CUDA mixed |
|---|---|---|---|
| Q1 node values reproduced (max \|d\|, kJ/mol) | 8.9e-16 (2D 2.8e-15) | 8.9e-16 (2D 2.1e-15) | 1.4e-7 (2D 9.2e-8) |
| Q2 1D value vs natural spline | 1.3e-15 | 1.3e-15 | 2.9e-7 |
| Q2 1D force vs −natural spline' | 9.8e-15 | 2.3e-10 | 1.8e-6 |
| Q2 negative control: value vs not-a-knot spline | 0.103 | 0.103 | 0.103 |
| Q3 outside [min, max] (1D 4 points, 2D 5 points incl. corner) | E = 0, F = 0 | E = 0, F = 0 | E = 0, F = 0 |
| Q4 `tab(min(max(s,A),B))` value vs V(clamp(s)) | 1.3e-15 | 1.3e-15 | 2.9e-7 |
| Q4 force inside (A, B) | 9.8e-15 | 2.3e-10 | 1.8e-6 |
| Q4 outside: E = V(A) or V(B), F = 0 | exact, F = 0 | exact, F = 0 | exact, F = 0 |
| Q4 2D clamp outside in x: E = V(A or B, y), F_x = 0, F_y = ∂V/∂y | yes | yes | yes |
| Q5 2D on node rows y = y_j vs 1D natural spline of that row: value / dV/dx | 1.1e-15 / 1.4e-14 | 1.0e-15 / 2.3e-10 | 3.4e-8 / 3.1e-7 |

Scale: |V| ≤ ~3 kJ/mol, |V'| ≤ ~6 kJ/mol/nm. Double errors are float64 rounding (CUDA double force 2.3e-10 is
OpenMM's force accumulation, the same order as G0); mixed errors are float32 scale (eps32 = 1.2e-7 relative).

**Conclusions (verify design §3.2):**
- Non-periodic `Continuous{1,2}DFunction` interpolates with the **natural** cubic spline (the not-a-knot control is
  10⁶ times further away than float64 rounding); 2D on node rows equals the 1D natural spline of the row.
- Outside the range the **value and the force are exactly 0** on all three platforms/precisions (header claim
  confirmed).
- Clamping the argument with Lepton `min`/`max` works: outside, the energy is the boundary value and the force 0;
  inside it is the plain table.
- At exactly s = A or s = B the min/max tie picks a one-sided derivative (Reference: inside derivative at A, 0 at B;
  CUDA mixed: inside derivative at both, x rounded to float32). The force is discontinuous there by construction; a
  measure-zero point. The first run's reference used 0 at both ends and reported a 1.67 mismatch at A — that was the
  reference's convention, not OpenMM (diagnosis: `s1_clamp_diag.log`); the script now compares off the two end points
  and records them separately.

## V2: Sidecar MetaD grid on non-periodic CVs vs PLUMED

```bash
PYTHONPATH=src python -m pytest tests/metad/test_metad_grid.py -s -p no:cacheprovider   # log: v2_test_metad_grid.log
```

**13 passed in 24.6 s.** New tests (the existing periodic cases now share a helper `_compare_with_plumed`; their
printed numbers are unchanged):
- `test_hills_match_plumed_nonperiodic[d, biasfactor]`, (1, 8), (2, 6), (2, none): distance-type CVs on grids
  [0.2, 1.4] × [0.3, 1.0], 48 × 35 bins, sigma 0.08 / 0.06; a reflected random walk keeps every sample inside the
  grid; 49–63 % of the samples have a support clipped by an edge (asserted > 5 %).
  - centres identical (0 differ), heights ≤ 4.3e-16 relative (bound ~2e-12), V(s_k) ≤ 7.1e-15 kJ/mol
    (bound ~3e-11), dV/ds ≤ 4.6e-13 (bound ~2e-9). The bounds are the module's existing rounding bounds, with dx
    now taken from the actual grid range.
- `test_nonperiodic_negative_control`: the same hills on a grid wrongly built periodic change V by 19.7 kJ/mol near
  the edges (bound 1.7e-11), so the comparison detects a wrapped-instead-of-clipped support.

**Conclusion:** the Sidecar's existing non-periodic branches of `PlumedGrid` (nbin + 1 nodes, clipped support, spline
stopping at the last node, table export without duplicates) equal PLUMED 2.10 within rounding. Untested before today.

## Implementation (after N1–N4)

- `spec/bias.py`: optional `interval: [lo, hi]` (one CV, `grid_min <= lo < hi <= grid_max`).
- `sidecar/methods/metad.py`: `CVOutsideGridError`; PLUMED INTERVAL in `PlumedGrid.add_hill` (nodes outside at the
  nearest limit, derivative 0, whole grid when the support crosses a limit); periodic CVs refuse `interval`.
- `runtime/openmm_torchforce.py` `PathBMetaD`: periodic flag per CV; mixed periodicity refused; non-periodic table
  argument `min(max(cv, lo), hi)`, limits 8 ulp inside the table ends; `check_inside` (Sidecar/PLUMED grid test);
  `SidecarRunner` checks every readout before the colvar row and the sample.
- `sidecar/worker.py`, `sidecar/multi.py`, `transport/protocol.py`: `ERROR CV_OUTSIDE_GRID` (message only, no
  traceback); the MD raises `SidecarError` at once (no relaunch).
- `diagnostics/plumed_driver.py`: `INTERVAL` in both replays.
- Tests: `tests/metad/test_metad_grid.py` (non-periodic, INTERVAL, typed error, multi-walker non-periodic),
  `tests/metad/test_metad_nonperiodic.py` (new).

## S1b: the spline-end abort (found by V5)

The first V5 run aborted the whole pytest process: `evaluateSplineDerivative: specified point is outside the range
defined by the spline`. Grid [−0.8, −0.3], 20 bins: OpenMM's last node is −0.8 + 20·(0.5/20) = −0.30000000000000004,
and the clamped argument −0.3 lies between it and max. Discriminating check (`s1b_spline_end_abort.py`, `s1b.log`,
each case in a subprocess, Reference and CUDA double):

| Case | Reference | CUDA |
|---|---|---|
| a. clamp at −0.3 exactly, x = −0.2 | abort | abort |
| b. clamp at −0.3 − 8 ulp | E = V(last), F = 0 | same |
| c. no clamp, x = −0.3 exactly | abort | abort |
| d. grid [−1, 1]/80 (last node exactly 1.0), clamp at 1.0 | fine | fine |

So the cause is OpenMM's node rounding, it hits every platform (the CustomCVForce expression is evaluated on the host)
and also an unclamped CV landing exactly there (c). Fix: clamp limits at a table end pulled 8 ulp inside (the node
formula is off by at most ~3 ulp of the range's magnitude). After the fix the V5 out-of-grid test passes (below).

## V3 and Sidecar-level tests

```bash
PYTHONPATH=src python -m pytest tests/metad/test_metad_grid.py -s -p no:cacheprovider   # logs: v2_*.log, v3_*.log
```

- `test_interval_matches_plumed[8.0, None]`: interval (0.35, 1.2) on the [0.2, 1.4] grid; 40 % of the samples
  outside the interval, 77 % of the hills update the whole grid; centres identical, V ≤ 7.1e-15 kJ/mol, dV/ds ≤ 9e-13.
- `test_interval_negative_control`: without INTERVAL the bias outside differs by 8.0 kJ/mol (bound 1.3e-11); with it
  the bias more than one cell outside equals its limit value (≤ 7e-15); in the cell next to the limit it differs by
  0.10 (PLUMED's grid, see contract §5). The first version of this test expected flatness there too and failed: the
  expectation was wrong, not the port (PLUMED replay agrees).
- `test_multiwalker_rounds_nonperiodic_match_plumed`: 3 walkers × 119 rounds on the 2D non-periodic grid vs
  `mpirun -np 3 plumed driver --multi 3` WALKERS_MPI: centres identical, heights ≤ 3.8e-16 relative.
- `test_outside_grid_is_a_typed_error`, `test_interval_validation`.

## V1 and V5: `tests/metad/test_metad_nonperiodic.py` (Reference, analytic double well, 9 tests)

The CV is the exact x coordinate of the double-well particle: x = (d_A² − d_B²)/(4L) with anchors (mass 0) at
(±2, 0, 0) — COMBINE of two distances, no new CV kind. Log: `v1_v5_test_nonperiodic.log`.

| Check | Result |
|---|---|
| 1. readout, table E/F vs scipy natural spline at clamp(x), no interval / interval (−0.7, 0.6) | readout 5.6e-16 nm; E ≤ 5.1e-13 kJ/mol (bound 6.0e-12); F_x ≤ 2.7e-12 (bound 5.5e-9); outside: boundary value, F = 0; controls: not-a-knot 1.2e-3, missing interval clamp 0.22 |
| 2. strict Sidecar vs local lag-1 reference, 1000 steps | positions, colvar, hills identical (20 hills, heights 0.706..1.0, x −0.72..−0.17); lag-0 control first differs at step 75 |
| 3. hills vs PLUMED | centres identical, heights ≤ 1.4e-16 rel; with INTERVAL (−0.6, 0.4) (12 % of rows outside) ≤ 1.5e-16 |
| 4. MD crash at 175 (checkpoint 150, commit pending at 151) + resume | bitwise == uninterrupted |
| 5. grid [−0.8, −0.3] | `CVOutsideGridError` at step 425 (x = −0.228), last colvar row 400, no sample of 425 sent, 0 relaunches |
| 5b. MD check off | Sidecar `ERROR CV_OUTSIDE_GRID`, MD `SidecarError`, 0 relaunches (3 repetitions) |
| 6. φ-like torsion + x in one bias | refused |

## V4: interpolation vs the exact kernel sum (`v4_interp.py`, `v4.log`)

1D grid [−1, 1]/80 (dx 0.025), σ 0.05, 299 WT hills; 4000 random points; OpenMM = Reference table through the
runtime's clamped expression.

| | V interior | V edge (2 cells) | dV/ds interior | dV/ds edge |
|---|---|---|---|---|
| OpenMM natural spline | 3.9e-3 (rms 9.5e-4) | 3.3e-2 (rms 1.2e-2) | 0.57 (rms 0.14) | **6.4** (rms 1.6) |
| PLUMED Hermite | 2.3e-3 (rms 6.2e-4) | 2.3e-3 | 0.39 (rms 0.10) | 0.31 |

max |V| 17.3 kJ/mol, max |dV/ds| 121 kJ/mol/nm. With INTERVAL (−0.6, 0.5), in the cell next to a limit: MD − PLUMED
≤ 0.07 kJ/mol and ≤ 18 kJ/mol/nm (PLUMED's spline is not flat there; the clamped definition is). A possible remedy
for the edge cells (extend the MD table a few nodes beyond the grid) is listed in the design doc §9, not done.

## GPU smoke: ala2, CUDA mixed, CUDA Graphs, strict (`gpu_smoke_ala2.py`, `gpu_smoke.log`, `gpu_smoke/`)

The GPU was shared with another user's idle process (pid 2539017, env openmm_dpa4c, 260 MiB, 0 %); correctness only.

| Case | Result |
|---|---|
| a. dintra (intra-molecule), grid [0.35, 1.05]/140, walls 0.5 / 0.9 | 2000 steps, dintra 0.565..0.759, 40 hills (down to 0.40), vs PLUMED centres identical, heights 2.7e-16 |
| b. dcross (cross-molecule, minimum image), grid [0.15, 1.65]/150, upper wall 1.4 | 2000 steps, 0.66..0.95, 40 hills, vs PLUMED centres identical, heights 2.4e-16 — first path B run on a cross-molecule CV |
| c. dintra, grid start ± 0.01 | stopped at step 50 with `CVOutsideGridError`, 0 relaunches |

## Regression (logs `regress_*.log`)

- `tests/metad/test_metad_runner.py` + `test_metad_multiwalker.py`: 17 passed in 203 s, including
  `test_hills_vs_plumed` (20 hills: centres identical, heights 1.3e-16) and `test_hills_vs_plumed_walkers_mpi` (24
  hills, identical) — STATUS open item 1, now run on 181 with the backpressure code.
- `tests/sidecar` + `tests/protocol` + `tests/spec`: 47 passed in 145 s.
- Final run of both changed test files, `tests/metad/test_metad_grid.py` + `test_metad_nonperiodic.py`: **28 passed
  in 62 s** (`final_metad_grid_nonperiodic.log`). (One earlier full run of the grid file took 164 s against 25 s
  before; wall-clock only, not investigated.)

## Not done

- V6: WT-MetaD FES on the analytic double well vs the exact F(x) (long job; plan first).
- The edge-cell remedy (design §9).
- Non-periodic MetaD on 2D/3D in the runner (the grid and table code is shared with 1D and checked at the grid level;
  the runner tests use one CV).
