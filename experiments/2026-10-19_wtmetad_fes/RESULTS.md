# V6: WT-MetaD FES on the analytic double well vs the exact F(x) (2026-10-19, 183)

Plan: `PLAN.md` (user "跑", 183, 32 replicas). Design: `docs/design_nonperiodic_tables.md` §6 V6. This is the first
FES-level check of WT-MetaD in this project.

## Run

- `DoubleWell2D(barrier=20)` (8 kT at 300 K), CV = exact x (two anchor distances via COMBINE), path B WT-MetaD on a
  non-periodic table, strict Sidecar, Reference platform. σ 0.05 nm, h 1.0 kJ/mol, pace 1 ps, γ 8, grid [−1.2, 1.2]/96.
- 32 replicas (seeds 1000+k, velocities 2000+k) × 4×10⁶ steps (8 ns, 8000 hills each), `v6_run.py`, on 183
  (idle before the start). Started 19:17:13, all 32 at step 4 000 000 at 19:49:34 (checked by PID and `state.json`),
  no errors in the logs, `/dev/shm` clean. Per replica ~1800–2000 steps/s in parallel (3000 alone).
- Smoke runs (timing basis): `smoke/` (barrier 8, 20k steps), `smoke_b20/` (181) and `smoke_183/` (183): 100k
  steps in ~35 s. Side observation: replica 0 on 181 and on 183 gave identical trajectories (Reference).
- Raw output `runs/r<k>/` (~9.6 MB each, ~300 MB total) stays on NFS; not meant for git.

## Analysis (`v6_analyze.py`, `analysis.log`, `analysis.json`)

Region: U_x ≤ 30 kJ/mol (12 kT; both wells and the barrier, |x| ≤ 0.73 nm, 74 bins of 0.02 nm). Each replica's
additive constant is matched over the region; mean over the 32 replicas, SE = std/√32, z = (mean − exact)/SE.

| Estimator | RMSE (kJ/mol) | max \|dev\| | median SE | rms z | max \|z\| (x) |
|---|---|---|---|---|---|
| **E2 reweighting (c(t)), vs bin-averaged exact** | **0.037** | **0.117** | 0.034 | **1.05** | 2.93 (−0.09) |
| E2 vs exact at bin centres | 0.093 | 0.390 (x −0.73) | 0.034 | 2.17 | 7.44 (−0.73) |
| E1 −γ/(γ−1)·V, t = 2 ns | 0.195 | 0.762 (−0.73) | 0.073 | 2.40 | 7.39 (−0.73) |
| E1, t = 4 ns | 0.124 | 0.476 (−0.71) | 0.053 | 1.92 | 6.95 (−0.69) |
| E1, t = 8 ns | 0.122 | 0.560 (+0.73) | 0.038 | 2.43 | 10.24 (+0.73) |

**Reading.**
- **E2 (the main check) agrees with the exact FES within its statistical error:** rms z = 1.05 over 74 points is
  what pure noise gives; a largest |z| of 2.93 among 74 points is unremarkable (for 74 independent normal values,
  P(max |z| ≥ 2.93) ≈ 0.22; the bins are not fully independent, so this is indicative). RMSE 0.037 kJ/mol = 0.015 kT.
- **Resolution:** 3 SE ≈ 0.1 kJ/mol; a barrier wrong by 1 kJ/mol changes the aligned exact profile by up to 0.78
  kJ/mol, about 8 times that. So an error of that size in the deposited bias or the reweighting would have shown (a one-step hill timing error
  would not: it is far below this resolution, and is covered by the bitwise tests instead).
- **Bin centres vs bin averages:** a histogram estimates −kT ln⟨e^{−βF}⟩ over its bin, which on the steep sides
  differs from F at the centre by ~kT (Δx²/24)(βF′)² ≈ 0.4 kJ/mol. Comparing against the bin-averaged exact F removes
  the 0.39 kJ/mol deviation at x = −0.73 (and the rest of the excess z) — the comparison discriminates between "a
  binning artefact of the reference" and "an error of the run", and supports the former. The first analysis run
  compared with bin centres; this was corrected before any conclusion.
- **E1 (bias estimate) has deviations beyond its SE,** largest at the steep edges of the region (|x| ≈ 0.7) and up to
  0.56 kJ/mol at 8 ns. A finite σ smooths the bias (order σ²/2·F″: 0.8 kJ/mol at the well bottoms, more on the steep
  sides), so E1 is not expected to match point by point. **That this is the cause is not verified** (no
  σ-extrapolation was run); E1 is reported, not used as the check.

## Not done

- A σ or grid-spacing series to confirm the E1 smoothing explanation.
- async mode, several walkers, a 2D non-periodic FES: not part of this plan.
