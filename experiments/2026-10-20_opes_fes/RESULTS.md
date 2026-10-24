# O-V4: OPES_METAD FES on the analytic double well vs the exact F(x) (2026-10-20, 183)

Plan: `PLAN.md` (user: "丢给183 … 同意"). Design: `docs/design_opes.md` §4 O-V4. The OPES twin of V6
(`../2026-10-19_wtmetad_fes`): same system, CV, thermostat, grid, pace, bins, region and statistics; only the bias differs.

## Run

- `DoubleWell2D(barrier=20)` (8 kT), CV = exact x, path B OPES_METAD on a non-periodic table, strict Sidecar
  (method `opes`), Reference platform. σ0 0.05 nm, BARRIER 30 kJ/mol (γ = 12.0 default), pace 1 ps, grid [−1.2, 1.2]/96.
- 32 replicas × 4×10⁶ steps (8 ns, 8000 kernels each; 59–66 after compression) on 183, `launch_183.sh`, PIDs in
  `pids.txt`. Started 13:38:42 (integration from 13:42:09), all 32 exited by 14:19:52 having reached step 4 000 000;
  no traceback / error in `runs/r*.log`; `/dev/shm` clean on 181 and 183. ~2800 steps/s per replica in parallel.
- Raw output `runs/r<k>/` stays on NFS; not meant for git.

## Analysis (`o_v4_analyze.py`, `analysis.log`, `analysis.json`)

The OPES state at every step is rebuilt by replaying `samples.jsonl` through `OPESMethod`; the replayed final state
equals each replica's checkpointed Sidecar state bit for bit (self-check in the script, passed for all 32).
Region U_x ≤ 30 kJ/mol (74 bins of 0.02 nm), constants aligned per replica, SE = std/√32, z = (mean − exact)/SE.

| Estimator | RMSE (kJ/mol) | max \|dev\| | median SE | rms z | max \|z\| (x) |
|---|---|---|---|---|---|
| **E2 reweight with the table bias the MD applied, vs bin-averaged exact** | **0.028** | **0.095** | 0.035 | **0.81** | 2.72 (+0.01) |
| E2′ reweight with the direct kernel sum (PLUMED's V) | 0.028 | 0.089 | 0.035 | 0.80 | 2.44 (+0.01) |
| E1 −V/(1−1/γ), t = 2 ns | 0.462 | 1.707 (−0.73) | 0.054 | 5.82 | 15.5 (+0.69) |
| E1, t = 4 ns | 0.333 | 1.329 (−0.73) | 0.043 | 5.21 | 14.5 (−0.73) |
| E1, t = 8 ns | 0.248 | 1.036 (+0.73) | 0.036 | 5.02 | 15.0 (−0.73) |

V6 (WT-MetaD, same setup) for comparison: E2 RMSE 0.037, rms z 1.05, median SE 0.034.

**Reading.**
- **E2 (main check): the reweighted OPES FES equals the exact FES within its statistical error** (rms z 0.81 over 74
  points; largest |z| 2.72 is unremarkable among 74 points). Resolution 3 SE ≈ 0.1 kJ/mol; a barrier wrong by 1 kJ/mol
  shifts the aligned exact profile by up to 0.78 kJ/mol, ~7.5× that.
- **The table vs direct-sum difference found in O-V2 does not show at FES level:** E2 − E2′ is at most 0.016 kJ/mol
  (median SE of that difference 0.005), i.e. under half the FES's own SE. The applied table and the direct sum differed
  by up to 2.5 kJ/mol at some sample (`max_abs_vtab_minus_vdir_at_samples`), but such samples are in the barely
  visited tails, where their weight is small. Per |x| band E2 has rms z 0.86 / 0.77 / 0.75 for |x| < 0.4 / 0.4–0.6 / 0.6–0.73.
- **E1 (bias estimate) deviates beyond its SE at the edges of the region:** |x| ≥ 0.6 (U ≈ 20–30 kJ/mol) max 1.04
  kJ/mol, rms z 9.4; |x| < 0.6 max ≤ 0.21 kJ/mol, rms z 2.8–3.9 (8 ns). Expected sources: OPES's bias saturates towards
  −BARRIER (F̂ ≤ BARRIER·γ/(γ−1) = 32.7) and ε biases it where P/Z ~ ε; finite σ smooths it (as V6's E1). **Which of
  these it is was not verified**; E1 is reported, not used as the check (as in PLAN.md and V6).

## Not done

- A BARRIER / σ series to attribute the E1 edge deviation; async, several walkers (not supported, P2); 2D FES.
