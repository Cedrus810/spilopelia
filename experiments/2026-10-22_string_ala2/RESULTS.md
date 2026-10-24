# S-V5: restrained string on ala2 φ/ψ, GPU engineering check (2026-10-22, 181, RTX 2080 Ti)

Design: `docs/design_string.md` §3 S-V5; user plan `docs/STATUS.md` T3 (4 ala2 images first: forces and metric with
CUDA Graphs on/off, per-image centre dispatch, periodic unwrap, checkpoint + resume in a new process; then 16 images;
no path-convergence or performance claim). This file so far: the first smoke ("先热跑一下看看", user 2026-10-22).

Setup (`sv5_case.py`, `sv5_walker.py`, `sv5_run.py`): ala2 explicit water (openmmtools `alanine-dipeptide-explicit`,
PME 0.9 nm, HBonds), CVs φ, ψ (torsions, periodic), path A harmonic restraint κ = 200 kJ/mol/rad² on CUDA (mixed,
CUDA Graphs on), Langevin 300 K, 1/ps, 2 fs; 4 images = 4 walker processes on one GPU + 1 Sidecar; string from C7eq
(−1.45, 1.29) to C7ax (1.22, −1.22) rad; 2000 steps per iteration, 500 discarded; every image starts from the
minimized crd structure (C7eq) and is pulled to its centre during the first discarded steps (smoke only). κ, h and the
end points are smoke choices, not user-given (S6).

| Check | Result |
|---|---|
| Runs end to end | 4 images × 3 iterations (6000 steps): 33 s wall after start-up (38 s with imports), ≈ 245 steps/s per image with 4 images sharing the 2080 Ti (readout + metric every 25 steps; not a performance number), 0 resyncs, `/dev/shm` clean (`sv5_smoke/`, `sv5_smoke.log`) |
| Per-image centre dispatch | every walker's last committed `at` (bias_versions.jsonl) equals its own image's `z_new` in the Sidecar's last record |
| Restraint follows the centres | the images' sampled φ/ψ sit near their centres (e.g. image 2: ⟨φ, ψ⟩ = 0.52, −0.42 for centre 0.33, −0.35) |
| Metric readout (`metric_check.log`) | CUDA and CPU readout identical on the same states (≤ 7e-15); equals an independent finite-difference Jacobian metric exactly at a thermal frame; only the 4 heavy φ atoms (C, N, CA, C) enter φ's row. M depends strongly on the geometry: raw crd (fully extended, φ = ψ = π) M_φφ = 20.9; minimized C7eq 39.7 with M_φψ = −17.5; thermal average over 2 ps 37.4 / −14.8; along the string the diagonal is 36–72 |
| Step size | first smoke took h from the raw crd metric → step fraction up to 1.16 (overshoot; `sv5_smoke_h_from_raw_crd/`); fixed: h from the metric of the minimized structure (the walkers' start) → step fraction 0.32–0.67 along the string |

## The four T3 checks (user "可", 2026-10-22)

| Check | Result |
|---|---|
| 1. Bias forces, CUDA Graphs on vs off (`check_graphs.py` → `.log`) | 12 MD frames, the centre changed on every frame (4 of them across the ±π cut), 3 evaluations each (graph replay): mixed + graphs on vs mixed + graphs off **bitwise equal** (forces and energy, every frame); double + graphs off vs an independent float64 reference F = −Σ κ wrap(θ − z) ∇θ: 8.2e-13 relative; the mixed-precision noise scale (mixed vs double) 1.0e-5 relative |
| 2. String across the ±π branch cut (`sv5_branchcut/`, `sv5_branchcut_check.log`) | end points (−1.45, 1.29) → (−2.5, −2.6): the shortest path crosses ψ = π. The Sidecar keeps the string unwrapped (image 3: ψ = 3.657), equal arc lengths, no 2π jumps; the MD gets the wrapped centre (ψ = −2.626); image 3 samples on the far side (circular mean ψ −2.65) |
| Centre dispatch, all runs (`sv5_dispatch_check.log`) | every walker's last committed centre equals the Sidecar's `wrap(z_new)` of its own image exactly (0.0), 4-image smoke, branch-cut run and 16 images. (A first check with my own wrap formula (z + π) mod 2π − π differed by 2–4e-16 and was a false alarm; deleted) |
| 3. Checkpoint + resume in a new process (`sv5_resume_P/A/B`, logs) | with `--deterministic` (CUDA DeterministicForces), graphs on: P = fresh start to 2000, copied to A and B; A 2000 → 8000 in one process, B 2000 → 4000 and then a new process 4000 → 8000: `colvar.dat` of all 4 images (322 lines) and `string.jsonl` **identical**. A first version that started A and B fresh differed from step 0 (`sv5_resume_fresh_*`): the start-up minimization is not reproducible on CUDA |
| Determinism (`determinism_check.log`) | 500 Langevin steps from one checkpoint twice: bitwise equal (graphs on and off); repeated force evaluations at fixed positions: equal with graphs on; with graphs off the first bias-group evaluations differ from later ones by 2.4e-4 kJ/mol/nm (TorchScript's profiling executor switching kernels: my guess, not verified); `LocalEnergyMinimizer` twice from crd: 0.01–0.03 nm apart (cause inside OpenMM, not traced) |
| 4. 16 images on one 2080 Ti (`sv5_16img/`, `sv5_16img.log`, `sv5_16img_gpu.log`) | runs (3 iterations, 0 resyncs, `/dev/shm` clean); start-up 84 s (torch imports of 17 processes); 60 steps/s per image (aggregate ≈ 960 steps/s, same as with 4 images, ≈ 980); GPU memory peak 6.0 GB of 11 GB (≈ 370 MB per context); mean GPU utilisation 49 % while the processes used ≈ 7.8 CPU cores — CPU side / sync every 25 steps, an observation, no performance claim (2080 Ti, §12) |

**Reading.** The GPU engineering loop works: forces identical with and without CUDA Graphs (also right after
centre changes), periodic centres across the branch cut handled, each image gets its own centre, resume in a new
process bitwise equal to the uninterrupted run (with DeterministicForces), 16 images fit on one 2080 Ti. Not shown
(by design): path convergence on ala2, performance. Without DeterministicForces a resume is only statistically
equivalent; the fresh start is not reproducible because of the minimizer.
