# RMSD and path CVs (Phase 4, design §7.6 P2; 2026-10-19)

Semantics = PLUMED 2.10 `RMSD` and `PATHMSD` (`src/colvar/RMSD.cpp`, `src/tools/RMSD.cpp`, `src/colvar/PathMSDBase.cpp`),
read on 2026-10-19. Evidence: `experiments/2026-10-19_rmsd_path/RESULTS.md`.

## What PLUMED computes

- **Weights.** Every reference atom has an alignment weight w′ (PDB occupancy) and a displacement weight w (PDB
  beta). Each set is normalised to sum 1 (all 1/n if the sum is ≤ ε).
- **Centres.** Both structures are centred with the alignment weights; the reference is stored centred.
- **SIMPLE** (PLUMED's default `TYPE`): d² = Σ w_i |(x_i − c′(x)) − (y_i − c′(y))|², no rotation.
- **OPTIMAL:** d² = Σ w_i |x_i − c′(x) − R y_i|², R the rotation that minimises Σ w′_i |x_i − c′(x) − R y_i|², from the
  eigenvector of the lowest eigenvalue of the 4×4 quaternion matrix built from rr01 = Σ w′_i (x_i − c′(x)) ⊗ y_i
  (Kearsley). PLUMED's "safe" mode recomputes d² from R (not from the eigenvalue).
- `SQUARED` returns d² (nm²), else d (nm).
- **PBC:** unless `NOPBC`, the atoms are made whole by chaining in the order given: x_{i+1} ← x_i + pbc(x_{i+1} − x_i).
- **PATHMSD:** frames k = 1..N (each its own weights, OPTIMAL, squared): d_k = MSD to frame k;
  s = Σ k e^{−λ(d_k − d_min)} / Σ e^{−λ(d_k − d_min)}, z = −(1/λ) ln Σ e^{−λ(d_k − d_min)} + d_min (nm²). λ in nm⁻².

## Our choices

| Item | Choice | Why |
|---|---|---|
| CV kinds | `rmsd` (one scalar); `pathmsd` with `component: s` or `z`, built with `cv.path_cv(name, ...)` → CVs `<name>s`, `<name>z` | the CV ABI is one scalar per CV (as `contact_map`); the frames' MSDs are computed once per step for both components |
| `type` | **required** (`optimal` or `simple`) | PLUMED silently defaults to SIMPLE, which surprises; being explicit costs nothing |
| reference input | inline (`reference`: n×3 nm, optional `align` / `displace` weights, default 1) or `reference_pdb` (PLUMED format: Å, occupancy = align, beta = displace, serial = 1-based atom index; several frames separated by END/ENDMDL for paths) | PLUMED-compatible files can be reused |
| eigen-decomposition | own batched cyclic Jacobi on the 4×4 matrix (float64, fixed sweeps), no `torch.linalg.eigh` | `eigh` invalidates CUDA-graph capture inside TorchForce (`s0.log`); a fixed-shape iteration has no host sync |
| gradient, w′ = w | rotation computed without autograd, under `torch.no_grad()` (Hellmann–Feynman: ∂d²/∂R = 0 at the optimum, as PLUMED's `alEqDis` branch) | exact first derivative, no division by eigenvalue gaps |
| gradient, w′ ≠ w | PLUMED's first-order perturbation of the lowest eigenvector (only λ₀ − λ_l, l = 1..3), written as q + Σ_l v_l (v_lᵀ (m − m̄) v₀)/(λ₀ − λ_l) with m̄ a copy of m made under `torch.no_grad()` (never `.detach()`, see below) | same derivative as PLUMED; avoids autograd-through-eigh, which divides by every eigenvalue gap |
| precision | the RMSD part runs in float64 whatever the platform precision | 4×4 eigenproblem and the centred second moments; cheap |
| PBC | PLUMED's chaining, vectorised: x_0 + cumsum(mic(x_{i+1} − x_i)) | identical to PLUMED for any atom order PLUMED accepts |
| neighbour list (`NEIGH_SIZE`) / close structure (`EPSILON`) | not supported: every frame every step | dynamic sets break fixed shapes; PLUMED's approximations change the CV |
| periodicity | non-periodic outputs | path B MetaD uses non-periodic tables (contract §5) |

## Findings during implementation (2026-10-19)

- `torch.jit.freeze`, which openmm-torch applies to every TorchForce module, strips `.detach()`; the first version froze
  the rotation with `.detach()` and gave NaN forces on CUDA. The eigen-solve now runs under `torch.no_grad()`, and a
  test compares frozen and plain modules (`s1.log`, RESULTS).
- Near d = 0 PLUMED's RMSD derivative is less accurate than ours (eigenvalue-based normalisation); the comparison bound
  accounts for it (RESULTS, "Frame 0").
- Speed not measured (GPU shared); the Jacobi solver's kernel count is a candidate for the §12 ledger.

## Not done

Gradients at d = 0 (RMSD, not MSD) are singular, as in PLUMED; degenerate lowest eigenvalue (ill-defined rotation) has
no special handling, as in PLUMED.
