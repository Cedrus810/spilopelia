# Restrained string: step 1 (numerical core + S-V1) (2026-10-21, 181)

Design: `docs/design_string.md` (S1–S6, user 2026-10-20; "可以往下做" 2026-10-21). Plan step: §6 step 1.

## Literature check before starting

[M06] and [E07] are paywalled with no preprint. The algorithm was checked against the open restatement by the same
authors, [MRV14] Maragliano, Roux, Vanden-Eijnden, JCTC 10, 524 (2014), §3.1 (https://pmc.ncbi.nlm.nih.gov/articles/PMC6980172):
mean force κ⟨θ − z⟩ (Eq. 26), metric M (Eq. 4, 27), evolution z ← z − hM∇W (Eq. 19), piecewise-linear equal-arc-length
reparametrization (Eq. 20–21) — all as in the design. New: the restrained estimate is the gradient of the κ-smoothed
W_κ (Eq. 25, variance kT/κ), so the S-V2/S-V3 references must be MEPs of W_κ (design updated). Not verified: end-point
treatment, a "smoothing of the string" step mentioned for [M06] (not implemented).

## What was built

- `sidecar/methods/string_method.py`: wrap / unwrap of periodic CVs along the string, scaled arc length (S5),
  equal-arc-length reparametrization on the polyline, evolution z − hMg (optional fixed ends, S4), trapezoidal free
  energy along the string, the step fraction λ = h·max eig(κ^½ M κ^½), initial linear string.
- `models/analytic.py` `MullerBrown2D`: Mueller–Brown surface scaled to nm / kJ/mol (defaults 0.5 nm, 0.25 kJ/mol per
  unit: barriers ≈ 26 and 9 kJ/mol), z confined; energy, gradient, Hessian, OpenMM expression.

## S-V1 (`tests/string/test_string_core.py`, `s_v1.log`)

| Check | Result |
|---|---|
| (a) evolve + reparametrize vs an independent reference (np.interp per coordinate; loops), mixed units, a periodic CV crossing ±π | max \|d\| 1.1e-16 / 2.2e-16 (bound 64 eps); no jump across the branch cut; end images as specified (free or fixed) |
| (b) zero-T string on Mueller–Brown, exact gradient, N = 31 / 61 / 121 | converged (last move ≤ 7e-16 nm); both saddles (found by `scipy.optimize.root`, one negative Hessian eigenvalue each) lie on the polyline within 3.5e-3 / 4.1e-4 / 1.05e-4 nm; barrier from `profile()` off by 0.54 / 0.11 / 0.029 kJ/mol (≈ second order) |
| MEP residual (grad U)⊥ / max\|grad U\| | 0.178 / 0.094 / 0.049: first order in Δs (0.93). Straight initial line: 0.43 (negative control) |

**The first-order residual is a property of linear-interpolation reparametrization, not a defect (confirmed).**
At the fixed point each tangential step h·g∥ is pulled back onto a chord, whose sagitta balances h·g⊥:
g⊥ ≈ ½ k |g∥| Δs (1 − f), k the curvature, f = h|g∥|/Δs. Checked image by image on the converged N = 121 string:
ratio 0.93–0.99, correlation 0.9999 (`s_v1_residual_mechanism.log`; a first version of this model carried the sign of
g∥ and failed — the sagitta always points to the centre of curvature; corrected). The remainder after removing this term
is mainly O(h): at N = 121 it falls 5.3× for h → h/4 (`s_v1.log`; at N = 61 other terms still show, 2×,
`s_v1_residual_mechanism2.log`). It does not depend on h otherwise (`s_v1_residual_diag.log`).
Consequence: the converged string sits off the MEP by O(Δs) where the path is steep and curved; saddles and the barrier
converge at second order. A cubic-spline reparametrization (used in the [E07] reference code, per its web page) would
reduce this; not in the design — the user's call if it matters.

## Steps 2–3: metric, protocol, method `string`, S-V4 (`tests/string/test_string_md.py`, `s_v4.log`)

Built:
- `PathABias.metric_from_state`: M_ab = Σ_k m_k⁻¹ ∂θ_a/∂x_k ∂θ_b/∂x_k from the float64 readout graph by autograd
  (mass-0 particles excluded); the runner sends it as the optional `metric` field of every CV_SAMPLE when the Sidecar
  method is `string`; `string` refuses async mode.
- `sidecar/multi.py`: optional method hooks `on_walker_sample` (every sample of every walker, before rounds) and
  `per_walker_targets` (RESULT and READY carry each walker's own entry; keys are strings so a JSON round trip of the
  state does not change the target's identity); the method log mechanism (`log_name` → `string.jsonl`).
- `StringMethod` (method `string`, options `sidecar.string.{bias, points, h, discard_steps, scales, fixed_ends}`):
  samples with b_k + D < step ≤ b_{k+1} averaged per image; at b_{k+1} g = −κ⟨wrap(θ − z)⟩, M̃ = ⟨M⟩, z ← iterate;
  one record per iteration (z, ⟨θ⟩, g, M̃, step fraction, free energy along the string, new z, displacement).

| Check | Result |
|---|---|
| metric | Cartesian x, y of one particle: M = I/m exactly (0.0); torsion + distance of 4 massive atoms vs a numpy FD Jacobian: rel 7.1e-12 |
| S-V4 strict, 4 images as walkers (launcher) vs an in-process reference | final positions / velocities of every image bitwise equal; final string identical; each walker's last committed `at` is its own image |
| S-V4 walker 1 crash at 450 + rerun | bitwise equal to the uninterrupted run, `string.jsonl` identical |
| S-V4 Sidecar crash at the round of 400 + relaunch | bitwise equal, `string.jsonl` identical |

Regression after steps 2–3: `tests/protocol`, `tests/sidecar`, `tests/metad` multiwalker + nonperiodic, `tests/eabf`,
`tests/string`, `tests/spec`: 81 passed (8 min 35 s, `regress.log`).

**Finding (affects any in-process multi-Context reference on the Reference platform):** all Contexts of one process
draw from one random-number stream: a Langevin Context's trajectory changes (0.018 nm after 25 steps) when another
Context of the same process steps in between; created again and stepped alone it is identical. A first S-V4 version
with Langevin therefore differed from the separate-process walkers from the first segment on (test design, not the
string code); S-V4 now uses a Verlet integrator (no random numbers). CUDA was not checked (the MetaD multi-walker
reference on CUDA is bitwise, so its Contexts do not share a stream there).

## Next (design §6)

S-V2 / S-V3 (finite-temperature string on Mueller–Brown vs the MEP of W_κ; polar CVs for the metric): long runs,
plan first. S-V5 GPU smoke.

S-V2 preparation (2026-10-21): reference MEP of W_κ (κ 2000, 16 images, `sv2_reference.py`): W_κ barrier along it
23.23 kJ/mol. Smoke `sv2_run.py` 16 images × 3 iterations: with a checkpoint every 100 steps the images ran at
19–32 steps/s (61 NFS checkpoint writes per image; Sidecar waits only ≤ 32 s of 315 s); with one checkpoint per
iteration 140–180 steps/s (6000 steps in 42 s) — the checkpoint frequency was the bottleneck. Also fixed in the walker
script: a hard-coded run id, torch intra-op threads pinned to 1. Plan: `SV2_PLAN.md`.

## S-V2: finite-temperature string vs the MEP of W_κ (2026-10-22, 181)

Parameters confirmed by the user 2026-10-22 (design S6): κ 2000 kJ/mol/nm² (σ_κ = 0.035 nm), 2000 steps per
iteration, first 500 discarded, step fraction λ 0.3, 16 images, free ends, 150 iterations (300 000 steps per image);
Reference platform, Langevin 300 K, γ 5/ps, dt 2 fs (`SV2_PLAN.md`). Run `sv2_run/` (16 walkers + 1 Sidecar,
15:49:59–16:13:25, 23.5 min, ≈ 217 steps/s per image, 0 resyncs / relaunches; `sv2_run.log`). Analysis
`sv2_analyze.py` → `sv2_analysis_first75.log` (main), `sv2_analysis_first50.log` (planned window), `sv2_autocorr.log`.

| Item | Result |
|---|---|
| Plateau (part 1) | rms normal distance of the string to the W_κ MEP: 0.135 nm (straight start) → 0.020 (it. 50) → 0.004 (it. 75), then flat at 0.0023–0.0044 nm; per-iteration displacement 0.0016–0.0036 nm on the plateau. **Later than planned** (plan: ≈ 20 iterations from (1−λ)^k): the decay e-folds in ≈ 21 iterations, consistent with the slow string modes relaxing at λ·H⊥/κ with H⊥ ≪ κ, not at λ. Average taken over 75–149 (the planned 50–149 still contains the transient: `sv2_analysis_first50.log`) |
| Path (part 2) | normal offset of the averaged images from the W_κ MEP: max 0.0047 nm (13 % of σ_κ), typically 0.0005–0.002 nm; string-position SE 0.0002–0.003 nm; rms z 2.99 (4 blocks), 2.87 (from τ_int) — but that SE is too small, see T1 |
| Is the SE right? | **No — corrected 2026-10-22 by T1 below.** First check (superseded): integrated autocorrelation time of each image's per-iteration offset 1.2–7.4 iterations, τ-based SE = 4-block SE (`sv2_autocorr.log`); this misses the slow string modes because the fast noise dominates each image's variance. The earlier conclusion "statistically significant, not attributed" is withdrawn |
| Detection power (part 4) | U-MEP (zero-T string on U, same N, h, reparametrization) is 0.050 nm off the W_κ MEP (image 4) = 10× the largest run offset, 76× its SE; the run clearly converges to the W_κ MEP, not to U's |
| Profile (part 3) | string profile vs the same trapezoid rule on the exact ∇W_κ (quadrature) at the averaged string: rms z 0.96, max \|z\| 1.57 (cumulative sum, neighbouring z correlated). Barrier 22.90 ± 0.46 kJ/mol vs 23.17 (exact ∇W_κ, same string), 23.23 (reference); U along the U-MEP 24.82 (+4.2 SE), U on the run's string 26.84 |
| Trapezoid error | with N = 16 the trapezoid of the exact gradient differs from W_κ itself by up to 0.9 kJ/mol (23.17 vs 23.78 at the barrier): the profile has to be compared with the same quadrature rule, not with W_κ values (found on the smoke data) |

Deviation from the design: design §3 S-V2 says the error comes from the scatter of several replicas; `SV2_PLAN.md`
used block averages of one run instead. Replicas with different seeds would also tell whether the offset pattern
repeats (systematic) or not — not run (needs a seed option in `tests/string/string_case.setup`, which fixes
20261021 + k).

S-V3 preparation (2026-10-22): polar case `sv3_case.py` (r = anchor distance, φ = torsion about a z axis through P;
checked: φ = azimuth independent of z, readout M = diag(1/m, 1/(m ρ²)) exactly); z confined with kz 60000 because r
is the 3D distance (deviation, in the plan); reference `sv3_reference.json` (M̃ MFEP of W_κ in (r, φ); the M = I/m
path lies up to 0.064 nm off it); smoke `sv3_smoke/` (16 images × 3 iterations, 19 s, 587 steps/s per image).
Plan: `SV3_PLAN.md`.

### T1 offline: is the S-V2 offset a mean-force bias, a string-update effect, or noise? (2026-10-22, user plan T1)

Only the existing `sv2_run/sidecar/string.jsonl`; no new MD. Iterations 75–149.

| Step | Result |
|---|---|
| Mean force at the same centre (`sv2_force_residual.py` → `.log`) | residual b = κ(z − ⟨θ⟩) − ∇W_κ(z) (quadrature at the logged z of every iteration and image): all 32 normal / tangential components consistent with 0, rms z 1.15 (SE from τ_int; per-iteration residuals have τ ≈ 0.2–0.8 iterations). Quadrature error 1.4e-4 kJ/mol/nm (61 vs 121 points), negligible vs SE 0.4–4 kJ/mol/nm. **No detectable bias of the mean-force estimate** (time step, equilibration, window) at this level |
| Does b explain the path offset? | the zero-T reference string on ∇W_κ + b (b = plateau-mean residual per image, held constant) reproduces the observed offsets: fixed-normal offset rms 0.0023 nm observed, rms difference observed − predicted 0.0008 nm (`sv2_offset_se.log`) |
| SE of the offset propagated from the force statistics (`sv2_offset_se.py` → `.log`) | J = d(fixed-normal offset)/d(constant force bias) by finite differences on the reference string (linear: \|Jb − nonlinear\| 2.2e-4 nm vs 4e-3); SE_offset = J·SE_b (b's 32 components taken independent; cross-correlations not estimated). Interior images 1–14: rms z **1.25** (max 1.98), χ² **11.2 / 14 dof**; with the 4-block SE the same offsets give rms z 2.53. The block SE is 1–7× too small (median ≈ 2): the soft normal modes (response 0.5–2.2·10⁻³ nm per kJ/mol/nm) relax over ~20 iterations, so the plateau holds only a few independent samples of them. End image 15: z 2.87, and its offset equals the response to its own force residual (b_n z = −2.3) |
| Failed first version (`sv2_offset_se_polyline_failed.log`) | with the signed distance to the reference polyline the linearity check failed (3.3e-3 nm): interior images sit on its vertices, where that distance is not differentiable in the tangential direction. Fixed-normal projection (z_i − zr_i)·n_i used instead (as in the user's offline check) |

**Reading.** The check that distinguishes the cases is the χ² of the offsets under the force-propagated covariance: an
offset produced by the string update itself (e.g. noise through the nonlinear reparametrization) would not be the
response to the measured mean forces and would not fit it. It fits (11.2 / 14), and the mean force itself shows no
bias. So the S-V2 path offset is **consistent with sampling noise of the mean forces amplified by the soft normal
modes** (user's third row: finite sampling / slow modes). Not yet confirmed by independent seeds (frozen centres or
string replicas): not run.

### T2 preparation: exact S-V3 reference, wrong-metric option (2026-10-22)

- Reference on the run's actual 3D model (`sv3_reference.py --model 3d` → `sv3_reference.json`, `.log`): quadrature in
  (r, φ, z) with volume element r dr dφ dz (z by Gauss–Hermite), restrained mean force and mean metric
  M̃ = diag(1/m, ⟨1/ρ²⟩/m); grid converged to 2e-8 (mean) / 7e-9 (⟨1/ρ²⟩), ±20σ vs ±6σ changes the gradient by 1e-4
  kJ/mol/nm. The former 2D approximation (`sv3_reference_2d.json`) was off by 6.2e-5 nm (path), 2.3e-4 kJ/mol
  (profile). Correct-M̃ vs M = I/m MFEP: up to 0.064 nm apart in the plane, barriers 22.08 vs 22.17 kJ/mol.
- `StringMethod` option `fixed_metric` (negative controls; default unchanged), test
  `tests/string/test_string_method_options.py`; `tests/string` 13 passed (4 min 53 s, `regress_t2.log`).
- Smokes (3 iterations each, run concurrently, 550–570 steps/s per image): `sv3_smoke/` (readout metric) and
  `sv3w_smoke/` (`--wrong-metric`: metric = I/12 used, readout logged as `metric_readout`); strings 0.008 nm apart after
  3 iterations. In the first smoke a few force-residual components kept their sign over 3 iterations (2–3σ by
  τ-based SE); too few iterations to tell, checked in the full runs (part 3 of `sv3_analyze.py`).
- Plan: `SV3_PLAN.md` (revised per T2).

## S-V3: metric check with polar CVs, correct metric vs the wrong-metric negative control (2026-10-22, 181)

Parameters confirmed by the user 2026-10-22 (`SV3_PLAN.md`): P = (0, 0.6) nm, α0 235°, κ_r 2000 kJ/mol/nm², κ_φ 320
kJ/mol/rad², scales (1 nm, 0.4 rad), h 1.0386e-3, 16 images, 2000 steps/iteration, 500 discarded, 150 iterations, kz
60000. Two runs at the same time (19:34–19:48, 14 min each, ≈ 400 steps/s per image, 0 resyncs): `sv3_run/` (readout
metric) and `sv3w_run/` (`--wrong-metric`, M = I/m). Analysis `sv3_analyze.py` → `sv3_analysis.log`,
`sv3w_analysis.log`; `sv3_force_residual_check.log`.

| Item | correct metric (`sv3_run`) | wrong metric (`sv3w_run`) |
|---|---|---|
| Convergence (part 1) | **not on a plateau at 150 iterations**: rms / max distance to the correct reference 0.012 / 0.042 nm (it. 70) → 0.0033 / 0.010 nm (it. 149), still falling (e-fold ≈ 55 iterations; slowest at images 12–14, r ≈ 0.4–0.6 nm, where the φ step ∝ 1/(m r²) is small) | plateau from ≈ iteration 100: rms / max distance to the M = I reference 0.0022 / 0.006 nm |
| Last iteration (149): distance to correct ref / to M = I ref (rms, max) | 0.0033, 0.010 / 0.016, 0.034 nm | 0.020, 0.062 / 0.0022, 0.0057 nm |
| Average over 75–149 (part 2) | mixes in the transient: image 13 still 0.023 nm off; to correct rms 0.0063, to M = I rms 0.014 | to M = I: max 0.0064, rms 0.0027 nm; to correct: max 0.068 (image 13), rms 0.022 nm |
| Mean force at the logged centres (part 3, τ-based SE) | rms z 1.04 (r), 1.33 (φ) over 16 images | rms z 1.10 (r), 1.34 (φ) |
| Profile (part 4) vs trapezoid of the exact gradient on the averaged string | rms z 0.44; barrier 22.22 ± 0.30 vs 22.10 | rms z 0.69; barrier 22.45 ± 0.31 vs 22.31 |

**The two runs are not independent**: their mean-force residuals correlate at 0.98 (r) / 0.99 (φ) with nearly equal
values, because `sv3_case.setup` gives both runs the same seeds (Langevin 20261022 + k, velocities 11 + k) and the same
start; a strongly damped particle in a restraint well driven by the same noise follows nearly the same fluctuations
while the centres are close. For the negative control this only makes the comparison sharper (common noise cancels);
it does mean the wrong-metric run is not an independent replica. The 4-block z of part 3 (rms ≈ 3.7, max 17) is not
usable: with 3 dof the t distribution has variance 3 and heavy tails; the τ-based SE gives rms z ≈ 1.2, so the
2–3σ signs seen in the first smoke do not persist (no mean-force bias detected).

**Extension of the readout-metric run to 300 iterations** (user 2026-10-22 "继续跑"; 19:59–20:08, resumed from the
common checkpoint at step 300000, 0 resyncs; `sv3_run.log`). The 150-iteration analysis is kept as
`sv3_analysis_150it_first75.log`. Main analysis `sv3_analysis.log` (iterations 225–299):

| Item | correct metric (`sv3_run`, 225–299) | wrong metric (`sv3w_run`, 75–149, unchanged) |
|---|---|---|
| Plateau | from ≈ iteration 180–195: rms / max distance to the correct reference 0.001–0.0025 / 0.003–0.008 nm per iteration (after ≈ 0.04 nm max at 70) | from ≈ 100 |
| Averaged string → own reference (rms, max) | **0.0011, 0.0032 nm** (correct M̃) | **0.0027, 0.0064 nm** (M = I/m) |
| Averaged string → the other reference (rms, max) | 0.016, 0.039 nm (M = I/m) | 0.022, 0.068 nm (correct M̃) |
| Fixed-normal offsets from the own reference | interior rms 0.00125 nm; largest at images 12, 13: −0.0025, −0.0036 nm (4-block z −15, −5.5) | interior rms 0.0023 nm |
| Mean force at the logged centres | 4-block rms z 1.51 (max 4.2) | τ-based rms z ≈ 1.2 (above) |
| Profile vs trapezoid of the exact gradient | rms z 1.26 (max 4.0, block SE); barrier 21.89 ± 0.16 vs 22.04 kJ/mol | rms z 0.69 |

**Reading.** The metric check separates the two cases: each string converges to the MFEP of its own metric and is
10–20× farther (rms) from the other one; the references are 0.064 nm apart at image 13, the barriers only 0.1 kJ/mol,
so the path position is the discriminating quantity, as planned. With the correct metric the string needs ≈ 190
iterations (vs ≈ 100 with M = I/m and ≈ 75 in S-V2): the φ step ∝ ⟨1/ρ²⟩/m is small where r is large. Open: the
0.0025–0.0036 nm offsets at images 12–13 are judged only against the 4-block SE, which T1 showed to be too small
(soft modes); the T1 test (SE propagated from the mean-force statistics through J, here in (r, φ) with the correct
metric) has not been run for S-V3. The two runs share random numbers (above), so they are not independent replicas.
