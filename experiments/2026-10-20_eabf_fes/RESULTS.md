# A-V4: subsampled eABF + CZAR FES on the analytic double well vs the exact F(x) (2026-10-20, 183)

Plan: `PLAN.md` (user "可以"). Design: `docs/design_abf.md` §4 A-V4. The eABF twin of V6 / O-V4.

## Run

- `DoubleWell2D(barrier=20)` (8 kT), CV = exact x, path B eABF (`PathBEABF`, method `eabf`), strict Sidecar, Reference.
  Grid [−1.2, 1.2]/96, PLUMED defaults (κ = 3990 kJ/mol/nm², τ 0.5 ps, FULLSAMPLES 500); segment 50 steps (statistics
  every 50 steps), table commit every 500 steps.
- 32 replicas × 4×10⁶ steps (8 ns) on 183, `launch_183.sh`, PIDs in `pids.txt`. Started 20:00:07; the 32 simultaneous
  imports from NFS took ~7 min (processes in IO wait); integrating from ~20:07 at ~1700 steps/s per replica; all 32
  exited by 20:44:38 at step 4 000 000; no traceback / error in the logs; `/dev/shm` clean on 183.

## Analysis of the 8 ns run (`av4_analyze.py`, `analysis_8ns.log`, `analysis_8ns.json`)

Each replica's final CZAR grid (from `state.json`) → gradient per bin → PMF at the bin edges (cumulative, as PLUMED
`write1DPMF`). Region: edges with U_x ≤ 30 kJ/mol whose two adjacent bins were sampled by every replica: x ∈ [−0.7, 0.7],
57 edges (the least-sampled region bin has 2 samples in some replica). Constants aligned per replica; SE = std/√32.

| Estimator | RMSE (kJ/mol) | max \|dev\| | median SE | rms z | max \|z\| (x) |
|---|---|---|---|---|---|
| **CZAR (over ξ)** | **0.092** | 0.258 (+0.10) | 0.222 | 0.40 | 1.09 (+0.10) |
| naive ABF (over λ) | 0.854 | 3.408 (+0.70) | 0.223 | 3.67 | 15.7 (+0.70) |

CZAR by band (|x| < 0.4 / 0.4–0.6 / 0.6–0.7): max |dev| 0.26 / 0.09 / 0.19 kJ/mol, rms z 0.45 / 0.20 / 0.48.

**Reading.**
- **CZAR agrees with the exact FES within its statistical error** (no point beyond 1.1 SE). rms z 0.40 is below 1; the
  57 PMF points are strongly correlated (cumulative integration, one aligned constant), so this is not interpreted.
- **The resolution is weaker than in V6 / O-V4:** median SE 0.22 kJ/mol (V6 0.034, O-V4 0.035), so 3 SE ≈ 0.67 kJ/mol,
  while a barrier wrong by 1 kJ/mol changes the aligned exact profile by at most 0.53 kJ/mol here. **This run cannot
  resolve an error of that size**; it does rule out errors of ≳ 0.7 kJ/mol in the CZAR FES over the region. More
  sampling would sharpen it (SE ~ 1/√T: about 6× longer for 3 SE ≈ 0.27); not run.
- **naive ABF over λ deviates** up to 3.4 kJ/mol at the edge of the region (x = 0.7, the sparsely sampled steep side);
  the naive estimator is not expected to be unbiased; reported only.
- A stencil-error estimate for CZAR's d ln ρ̃ printed by a first version of the script (138 kJ/mol/nm) was wrong (it
  used the unbiased F''' while CZAR differentiates the biased density) and was removed; no estimate is given.

## Extension to 48 ns (main result)

User 2026-10-20 evening: "丢到183". `launch_extend_183.sh` (same command, `--steps 24000000`) started 21:01:20 on 183;
the new PIDs are in `pids.txt` after the line `# extension`. Each replica resumed from its 8 ns checkpoint. Checked
2026-10-21 06:26: none of the 32 PIDs alive, all 32 `runs/r*.ext.log` end with "reached step 24000000" (r0 9905 s,
r31 9708 s), no traceback / error, `/dev/shm` clean. Analysis 2026-10-21 (`analysis.log`, `analysis.json`; region now
x ∈ [−0.725, 0.725], 59 edges, every region bin ≥ 4104 samples per replica):

| Estimator, 48 ns | RMSE (kJ/mol) | max \|dev\| | median SE | rms z | max \|z\| (x) |
|---|---|---|---|---|---|
| **CZAR (over ξ) vs exact F** | **0.020** | 0.040 (−0.525) | 0.038 | **0.50** | 1.00 (+0.35) |
| naive ABF (over λ) vs exact F | 1.229 | 4.832 (−0.725) | 0.038 | 29.3 | 110 (+0.725) |
| naive ABF vs A_λ (F convolved with the spring Gaussian) | 0.020 | 0.044 (−0.725) | 0.038 | 0.51 | 0.99 (+0.35) |

CZAR by band (|x| < 0.4 / 0.4–0.6 / 0.6–0.725): max |dev| 0.037 / 0.040 / 0.036 kJ/mol, rms z 0.44 / 0.67 / 0.36.

**Reading.**
- **CZAR equals the exact FES within its statistical error** at a resolution now comparable to V6 / O-V4: 3 SE ≈ 0.11
  kJ/mol, while a barrier wrong by 1 kJ/mol shifts the aligned exact profile by up to 0.72 kJ/mol (6.5× the
  resolution). So an error of that size in the eABF bias, the λ coupling or the CZAR estimator would have shown.
- The SE fell 5.8× (0.222 → 0.038) for 6× the time, more than the 1/√T expectation (2.4×): in the first 8 ns the bias
  was still building up (the 8 ns run had region bins with 2 samples in some replica; now ≥ 4104).
- **The naive-ABF deviation is the finite-κ smoothing, confirmed:** naive ABF over λ differs from F by up to 4.8 kJ/mol
  on the steep sides, but equals A_λ(l) = −kT ln ∫ e^{−βF(x)} e^{−βκ(x−l)²/2} dx (spring width √(kT/κ) = 0.025 nm)
  within its SE (rms z 0.51) (`av4_naive_check.py`, `naive_check.log`). This is the expected bias of the naive
  estimator, which CZAR removes.

## Not done

- 2D; async; comparison against PLUMED DRR (not built locally).
