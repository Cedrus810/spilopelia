# Spilopelia

<p align="left">
  <b>English</b> | <a href="README_zh.md">简体中文</a>
</p>

An OpenMM enhanced-sampling runtime that keeps collective variables (CVs) and bias forces **on the GPU**. On modern GPUs, unbiased MD integration is fast enough that evaluating CVs and bias forces on the host (e.g., via host-side plugins) becomes the dominant bottleneck. Spilopelia moves CV and bias evaluation into the OpenMM simulation loop behind two interchangeable backends:

- **PyTorch / TorchForce backend** (differentiable reference and default path), and
- **Native CUDA backend** — the C-ABI module `ost_geom_bias` (currently **0.8.22**), executed inside OpenMM via `MOLINKForce` with optional asynchronous side-stream overlap (`run.molink_async`).

Both backends share the same sampling runtime, bias-update timing, and joint checkpoint/recovery contracts. A ZeroMQ **Sidecar** manages history-dependent bias updates, statistics, and multi-walker coordination; its state is stored inside the joint MD checkpoint for exact restarts. PLUMED is used solely as an independent numerical and performance reference — production runs do not depend on it.

*Spilopelia* is the genus of the spotted dove (珠颈斑鸠) — same family as the pigeon, but a faster bird. Python package: `om_sampling` (`src/om_sampling/`).

> 📄 **Technical report**: [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) (6 December 2026, measured results for `ost_geom_bias` 0.8.22).

---

## Implemented Capabilities

### Biasing & Sampling Methods (shared runtime, both backends)

| Method | Summary |
|---|---|
| **Static bias** | Tabulated grids, harmonic restraints, and upper/lower walls |
| **Well-Tempered MetaD** | Periodic and non-periodic tabulated bias; hill timing aligned with PLUMED |
| **OPES_METAD** | Fixed-sigma, single- and multi-walker (`WALKERS_MPI` semantics), incremental block-cached tables; GPU table construction and 2-D bicubic spline fitting on the native leg (`0.8.22`) |
| **Composite bias** | Multiple independent table-bias components (OPES / MetaD) with optional component freezing and multi-walker support |
| **eABF + CZAR** | 1-D and 2-D subsampled extended-system ABF with CZAR free-energy estimator |
| **Restrained String** | One image per walker sharing a single Sidecar |
| **Multi-walker** | Shared Sidecar over one transport; per-walker starting structures and GPU assignment supported |
| **PBMetaD** | $N$ 1-D tables with a native log-sum-exp combiner on the MOLINK leg |
| **OPES_METAD_EXPLORE, VES, OPES_EXPANDED** | First versions (single walker; umbrella-line ECV for OPES_EXPANDED); deterministic state/force/recovery verified |

Bias tables are delivered as OpenMM `Continuous*` tables (or constructed and spline-fitted directly on the GPU for 2-D non-periodic OPES in module `0.8.22`). Joint checkpoints are written asynchronously in a background thread with binary `.npz` array storage for numeric table/kernel state. Resume identity uses `run_id`, sequence numbers, and monotonic version counters (never content hashes).

### Native CV Families (`ost_geom_bias` 0.8.22)

- **Geometric & group**: `distance`, `angle`, `torsion`, `position`, group `COM` / `CENTER` (chained minimum-image reconstruction)
- **Derived & composite**: nested `COMBINE`, `trig` ($\cos/\sin$ periodic embedding with offset), `cvpath` (CV-space path)
- **Pair & contact**: `coordination`, `contacts`, `drmsd` (pair distance RMSD)
- **Reference & structure**: `RMSD` (`OPTIMAL` / `SIMPLE`, distinct align/displace weights), `ALPHARMSD` / `ANTIBETARMSD` (`DRMSD`, `OPTIMAL`, `SIMPLE`), `gyrate`, `PATHMSD` ($s$ and $z$ with shared-frame MSD)
- **Solvent & order**: `hydration` (optional OpenMM neighbor-list mode), Steinhardt order parameters `q4` / `q6` / `local_q4` / `local_q6` (pair-once fixed-point force accumulation)

### Execution Architecture

Shared pair/MSD/group primitives, deterministic fixed-order force gather, PATHMSD frame reuse, OpenMM neighbor-pair integration (hydration and Steinhardt list mode), single-`MOLINKForce` merging with cross-CV pair deduplication and plan reporting (CVGraph v1), module-owned branch streams, and optional asynchronous `MOLINKForce` overlap (`run.molink_async`).

---

## Representative Performance (CUDA mixed, NVIDIA RTX 5090)

| System & Workload | Measured Result | Scope |
|---|---|---|
| **DHFR** (23.6k atoms), 2-D $\phi/\psi$ WT-MetaD | **1,098 vs 579 ns/day** (`openmm-plumed`, 8 threads); **1.90×** loop throughput | Complete `Job` incl. sidecar, commits, background checkpoints: median 840 ns/day |
| **DHFR**, PATHMSD (5 / 20 refs) | **+0.043–0.083 ms/step**; **2.6–3.8×** below fastest tested PLUMED setting | Static bias, 10 paired rounds |
| **DHFR**, Hydration ($W=7023, L=256$) | All-pairs `+0.142` → neighbor `+0.058` ms/step (whole-step ≈1.42×) | Neighbor mode default off (slower at $L=25$) |
| **SERT** (111.5k atoms), 2-D OPES_METAD | **254 vs 135** (`TorchForce`) and **1.8 ns/day** (`openmm-plumed`, 16 threads) | Plain MD 335 ns/day; 2 × 50 ns runs ($\Delta F$ unconverged) |
| **PTP1B** (48.6k atoms), C1–C5 ladder (2–29 CVs) | MOLINK **0.226–0.315** vs PLUMED **0.404–0.768** (C1–C4) and TorchForce **0.648–1.409** ms/step | Unbiased OpenMM 0.209 ms/step; module `0.8.15` medians (`0.8.19` + async C5 profiled: 0.199 ms/step) |
| **PTP1B**, adaptive OPES jobs (55k steps) | C3 + OPES: **243.0 vs 708 µs/step (2.92×)**; composite: **272.8 vs 473 µs/step (1.73×)** | `run.molink_async`, module `0.8.19`, 3 alternating rounds vs `openmm-plumed` (1 thread) |
| **PTP1B**, G2 (`drx + f`) 2-D OPES (fresh start, 200k steps) | **225 vs 475 µs/step (2.11×)** vs `openmm-plumed` (1 thread) | `run.molink_async`, module `0.8.22`, 2 alternating rounds (fresh-start state only) |
| **PTP1B**, G2 (`drx + f`) at 50 ns mature bias (11.6k kernels) | **~357 → ~228 µs/step**; joint checkpoint **238 → 4.7 ms** | `0.8.20` → `0.8.22` (GPU OPES table + GPU spline + binary checkpoint); unbiased OpenMM ~206–209 µs/step |

> All performance claims are tied to the stated GPU, build, and protocol. Neither the SERT nor the PTP1B trajectories claim converged equilibrium $\Delta G$.

---

## Getting Started

Spilopelia is currently installed/run from source. Reference environment: Python 3.12, OpenMM 8.5.2, `openmm-torch` 1.5.1 (for the TorchForce path), PyTorch (CUDA), and PyZMQ. The native CUDA leg additionally requires the `molink` runtime and SDK on `PYTHONPATH` / `MOLINK_SDK_INCLUDE`.

```bash
# Quick CPU protocol smoke test (no GPU, no PyTorch import required)
export PYTHONPATH=src:/path/to/molink
python -m pytest tests/protocol -p no:cacheprovider
```

To build the native CUDA module (`ost_geom_bias`) with your active OpenMM conda environment:

```bash
export MOLINK_SDK_INCLUDE=/path/to/molink/sdk/include
bash src/om_sampling/backends/molink/build.sh
```

High-level jobs run through `om_sampling.runtime.api.Job`, which manages configuration validation, resume-identity checks (`identity.json`, `run.json`), and joint checkpoints. Worked examples live in [`examples/`](examples/) (`harmonic_distance`, `wtmetad_single_walker`, `sidecar_restart`, `user_system`) and sample YAML configs in [`configs/`](configs/).

Full test grouping and matrix: `tests/run_matrix.sh {cpu|plumed|gpu|crash|all}` (details in [`docs/VALIDATION.md`](docs/VALIDATION.md)).

---

## Documentation Map

| Topic | Document |
|---|---|
| **Technical report (measured results)** | [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) |
| Architecture & design baseline (v0.3) | [`OpenMM_ES_Plan_v0.3.md`](OpenMM_ES_Plan_v0.3.md) |
| Physics contract (CV/bias semantics, timing, multi-walker) | [`docs/physics_contract.md`](docs/physics_contract.md) |
| MD ↔ Sidecar protocol (`esc.v2`) | [`docs/protocol.md`](docs/protocol.md) |
| RMSD & PATHMSD specification | [`docs/rmsd_path.md`](docs/rmsd_path.md) |
| Validation matrix & test grouping | [`docs/VALIDATION.md`](docs/VALIDATION.md) |
| Medium/long-term roadmap (v1.1 → v2.0 → v3.0) | [`docs/ROADMAP_v2_2026-11-29.md`](docs/ROADMAP_v2_2026-11-29.md) |
| GPU CV Atlas (194 CV candidates, 12 GPU primitives) | [`spilopelia_GPU_CV_Atlas_2026-11-10.md`](spilopelia_GPU_CV_Atlas_2026-11-10.md) |

---

## Project Status

The runtime and both backends are functional and regression-tested at native module **`0.8.22`**. A preprint manuscript covering DHFR, SERT OPES, and the PTP1B complexity ladder, kernel rework, mature-bias boundary optimization, and 900 ns three-arm sampling is being finalized for release.

## License

MIT — see [LICENSE](LICENSE).
