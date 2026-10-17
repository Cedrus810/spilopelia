# Phase 1 results: Torch CV/Bias library, path A (2026-10-15)

**Basis:** `OpenMM_ES_Plan_v0.3.md` §10 Phase 1 (and §7.6 P0, §5.3, §5.5, §11).

**Status:** all five Phase 1 items are built and tested.

**Completion criterion:** a user declares a 2D φ/ψ CV and runs umbrella windows in OpenMM without writing TorchScript (YAML + `examples/ala2_phi_psi/umbrella.py`).
- **Smoke run:** 2 windows × 2000–3000 steps, resume included.
- **Not run:** no production umbrella run, and no WHAM/MBAR analysis.

**Machine:** 181 (2080 Ti), openmm_dev. During this work the GPU was shared with another window's job (`replay_s1.py`, PID 286642, user kasuga). Correctness results are unaffected. **No performance number from this file may be used.**

## Code (`src/om_sampling/`, layout per §9)

| Module | Content |
|---|---|
| `spec/cv.py`, `spec/bias.py`, `spec/config.py` | `CVSpec` / `BiasSpec` as plain data, plus a dict/YAML front end. Bias kinds: harmonic, upper/lower walls (PLUMED semantics). `update_schedule` gives time-dependent restraints. `umbrella_windows` builds a window grid |
| `cv/selection.py` | Atom entries: int, `"R:NAME"`, groups, and the torsion shortcuts `"phi:R"` / `"psi:R"` |
| `cv/reference.py`, `bias/reference.py` | numpy float64 reference semantics |
| `backends/torch/` | `CVSet`: every CV in one TorchScript module — one gather, one `index_add` for all group centers, batched distance/angle/torsion with per-CV minimum image, then COMBINE. `BiasSet`: per-CV harmonic and walls, with κ and at taken from global parameters |
| `runtime/openmm_torchforce.py` | `PathABias`: resolves the spec, builds the module, and adds the TorchForce. It generates a `forward` signature matching the parameter count, sets global parameters `<bias>_<kappa\|at>_<cv>`, and handles CUDA Graphs. It also provides the §5.5 CV readout. `SegmentRunner`: segments, a colvar with the governing bias version, monotonic versions in `bias_versions.jsonl`, schedule commits, and checkpoint/resume |
| `diagnostics/plumed_driver.py` | Translates a spec into PLUMED input and runs `plumed driver` (with a `--mc` mass file). It parses CV values, bias, and per-atom forces |
| `diagnostics/native_mirror.py` | The same config as a native `CustomCVForce`: the mixed-precision noise scale (§11) and the future `T_native` baseline (§12) |

Contracts are in `docs/physics_contract.md`. Example config: `configs/ala2_umbrella.yaml`.

**Probe:** `probe_codegen.py` / `.log`.
- TorchForce passes global parameters positionally, as shape-(1,) tensors in the positions dtype: float32 under mixed precision, float64 under double.
- A `forward` signature generated at runtime (`exec` + `linecache`) scripts and runs under CUDA Graphs, and `setParameter` reaches it.

## Tests (`tests/`, logs in this directory)

**ala2 case (`tests/ala2_case.py`)**
- **Frames:** the 21 G0 frames.
- **CVs:**
  - `dcross`: CA–water O, cross-molecule;
  - `dintra`, `ang`, `phi`, `psi` (shortcuts);
  - `comw`: COM of the ALA backbone ↔ COM of one water;
  - `cenm`: geometric center of 3 water O's from different molecules ↔ CA. The waters are chosen to stay compact: the largest offset from the first atom is 0.705 nm, against a half box of 1.643 nm;
  - `comb`: COMBINE of dintra and φ.
- **Biases:** harmonic on φ/ψ with the ψ center at 2.9 (near the branch cut); harmonic on dcross/comw/comb/cenm; an upper wall (active on 14/21 frames); a lower wall with exp = 4, eps = 0.5 (active on 17/21).

**Tolerance rule:** same as G0/path A.
- double: floor 1e4·eps64·max|Q|;
- mixed: 10 × (native mixed − native double).

| Test | Result |
|---|---|
| `torch_backend/test_cvset` (TorchScript, CPU f64 vs numpy) | CVs ≤ 2.7e-15 (tolerances 1.7e-12 to 1.0e-11); energy 9.1e-13 (tolerance 2.7e-9) |
| — PBC image invariance (peptide and each water shifted by random lattice vectors) | All CVs change by ≤ 8.0e-15 |
| `plumed_driver/test_plumed` (TorchForce CUDA double + readout vs `plumed driver`, identical coordinates) | CV readout vs PLUMED ≤ 1.6e-12. The numpy reference agrees with PLUMED by the same amounts. Bias energy dE 8.0e-10 (tolerance 2.7e-9). Forces on all 2269 atoms: dF 9.3e-9 (tolerance 3.1e-8, \|F\| ≤ 14106). Force on non-CV atoms is exactly 0 |
| `finite_difference/test_fd` (CUDA double, 3 frames, 117 components) | Worst \|F−FD\| / (Richardson estimate + floor) = 0.033, the 1/30 expected for an exact force. Worst relative error 2.0e-6 |
| `torch_backend/test_mixed` (CUDA mixed, graphs on/off, without `cenm`) | Mixed-precision noise: E 8.6e-4, F 1.9e-2. Torch mixed vs native double: dE 1.2e-3, dF 2.2e-2 (tolerance 8.6e-3 / 1.9e-1), the same with graphs on and off. Torch double, graphs on vs off: dF exactly 0 |
| `restart/test_restart` (CUDA mixed, DeterministicForces, graphs on; a moving restraint changes the parameters every segment) | A run crashes at step 250 after its last checkpoint (150) and resumes in a fresh System/Context. It is **bitwise identical** to the uninterrupted run (positions and velocities), and colvar and versions are identical after the 2 stale rows are truncated. Version v is committed at step 50·v. Each colvar row carries version step/50 − 1 (the one that governed the preceding segment). Each committed parameter set equals the schedule's interpolated value at that step |
| `ensemble/test_umbrella_analytic` (user path: dict → `umbrella_windows` → PathABias → SegmentRunner; non-periodic, Reference platform; 5 windows × 100k steps) | ⟨r⟩ and Var(r) vs the exact biased density (with the r² Jacobian): worst \|z\| = 1.55 (criterion 4σ, block error with 20 blocks). Negative controls on the same data: the 2κ ("lost ½") error is seen at up to 16.6σ. The missing-Jacobian error is seen at up to 5.0σ, exceeding 4σ in only 2 of the 5 windows. **So for errors of the Jacobian kind this test has only marginal power** (more steps per window would raise it) |

**Example smoke** (`ala2_us_smoke.log`, `ala2_us_smoke_resume.log`):
- Windows 47 (φ = −90°, ψ = 150°) and 103 (φ = +60°, ψ = 30°): 2000 steps each, CUDA mixed, graphs on, 500-step segments.
- Starting from the minimized crd, both relax to their centers.
- Re-running the same command skips finished windows. Raising `--steps` to 3000 resumes from `checkpoint_2000`, with continuous colvar rows.

## Findings recorded while doing this

1. **The native `CustomCVForce` is not a double-precision reference** (`diag_native_double.py` / `.log`).
   - In CUDA double, its forces differ from PLUMED by 7.5e-9 to 3.4e-7 depending on the term. TorchForce differs by ≤ 9.3e-9.
   - In path A, direct `Custom*Force` and TorchForce were exactly equal, so the difference comes from the `CustomCVForce` layer.
   - The magnitudes are consistent with the inner-CV force being quantized at 2^-32 (OpenMM fixed-point accumulation) and then multiplied by dV/ds: the estimate is within 2× of the observed value for all 5 terms. **This is not verified any further.**
   - So the double-precision comparison is against PLUMED, and the native mirror is only used for the mixed-precision noise scale.
   - The first run of `test_mixed` failed on exactly this: 3.6e-7 against a tolerance of 3.1e-8. The run log is not kept; the numbers are in `diag_native_double.log`.
2. **Appending a row to a file on NFS by reopening it each time costs about 20 ms.**
   - The first `SegmentRunner` reopened `colvar.dat` for every row, giving 23 ms per segment.
   - It now keeps the file open and flushes after each row: 6 ms per 10-step segment on the Reference platform, of which about 3 ms is the integration itself.
   - Not fixed: each boundary still performs one `getState(positions)` and one torch call (§5.5); the §12 performance work will measure this.
3. **TorchForce on the Reference/CPU platform** costs 275 / 438 µs per step on a 2-particle system (TorchScript interpreter and autograd overhead). This is usable for analytic-model tests, but not as a performance number.

## Not done (needs a decision or another phase)

- **Phase 0 performance ledger** (T_base / T_native / T_torchA / T_torchB, ms/step with graphs, nsys). Still blocked: the 181 GPU was occupied by other windows' jobs throughout. Per §12 it should be measured on a 4090/5090. `native_mirror` can now supply T_native for any config.
- **A production 2D umbrella run on ala2** (144 windows × 1 ns) and its WHAM/MBAR analysis. This is a long GPU job, so it needs a plan approved before it starts. pymbar 4.2.0 is installed in openmm_dev.
- **Path B CV builder** (one TorchForce per CV) is Phase 3 work and is not built here.
