# spilopelia

OpenMM enhanced-sampling runtime that keeps collective variables and biases **on the
GPU**. On fast GPUs the MD loop itself is quick; computing CVs and bias forces on the
host (as PLUMED does) becomes the bottleneck — spilopelia moves that work into the
simulation loop, behind two interchangeable backends:

- a **PyTorch/TorchForce** backend (default path), and
- an optional **native CUDA backend** — the C-ABI module `ost_geom_bias`
  (source and `build/molink/` = **0.8.5**), executed through MOLINKForce.

Both backends share the same sampling runtime, bias-update timing, and
checkpoint/recovery contracts. A ZeroMQ **sidecar** handles history-dependent bias
updates, statistics and multiple walkers; its state lives inside the MD checkpoint,
so restarts are exact. PLUMED is used only as an independent numerical and
performance reference — production sampling does not depend on it.

*Spilopelia* is the genus of the spotted dove (珠颈斑鸠) — same family as the
pigeon, but a faster bird. Python package: `om_sampling` (`src/om_sampling/`).

## What is implemented

**Biasing methods** (either backend, shared runtime):

| Method | Notes |
|---|---|
| Static bias | grids / tables |
| Well-tempered MetaD | periodic and non-periodic tabulated bias; hill timing aligned with PLUMED |
| OPES_METAD | semantics traced to PLUMED source; converged/verification evidence in `experiments/` |
| eABF + CZAR | 1-D and 2-D subsampled extended-system ABF with CZAR estimator |
| Restrained string | image = walker, one shared sidecar |
| Multi-walker | shared sidecar, MPI-style walkers over one transport |

Bias tables for path B are written as OpenMM `Continuous*` tables; checkpointing is
asynchronous and backgrounded by default; resume identity uses `run_id`, sequence
numbers and monotonic version counters (never content hashes).

**Native CV families** (`ost_geom_bias` 0.8.5): distance / angle / torsion /
position, group COM / CENTER, COMBINE, coordination / contacts, ALPHARMSD /
ANTIBETARMSD (DRMSD, OPTIMAL, SIMPLE), RMSD (OPTIMAL / SIMPLE, distinct weights),
gyrate, hydration (optional OpenMM neighbour-list mode), PATHMSD (s and z,
shared-frame), and Steinhardt order parameters q4 / q6 / local_q4 / local_q6
(pair-once fixed-point accumulation). Availability of a CV does not certify every
CV × method × walker combination — see `docs/STATUS.md`.

**Execution layer**: shared pair/MSD/group primitives, fixed-order force gather,
PATHMSD frame reuse, neighbour-pair interface (hydration is the verified consumer).
Native CUDA-Graph replay and a general CV-graph compiler remain unimplemented
designs.

## Representative performance (DHFR 23,558 atoms, CUDA mixed, RTX 5090)

| Workload | Result | Scope |
|---|---|---|
| 2-D φ/ψ WT-MetaD | 1098 vs 579 ns/day (openmm-plumed, 8 threads); **1.90× loop throughput** | whole Job incl. sidecar, commits, background checkpoints: median 840 ns/day |
| 1-D coordination WT-MetaD (~1e5 pairs) | 1041 vs 410 ns/day (PLUMED, 16 threads); **2.54×** | loop throughput; PLUMED stretches its switch, so definitions differ slightly |
| OPTIMAL RMSD (159 CA / 1268 heavy) | native overhead +0.040 / +0.077 ms/step vs PLUMED +0.149–0.177 | static-bias overhead, not whole-run speedup |
| PATHMSD (5 / 20 refs) | +0.043–0.083 ms/step; 2.6–3.8× below the fastest tested PLUMED setting | static bias, 10 paired rounds |
| Hydration (W=7023, L=256) | all-pairs +0.142 → neighbour +0.058 ms/step (whole-step ≈1.42×) | neighbour mode default remains off (slower at L=25) |

Ranges, rotation rounds and caveats live in the linked `experiments/…/RESULTS.md`
reports (entries in `docs/STATUS.md`). Performance claims always name the card they
were measured on.

## Getting started

The runtime is not on PyPI; run from a checkout. Requires OpenMM with
`openmm-torch` (TorchForce path) and PyZMQ; the reference environment pins
openmm 8.5.2 / openmm-torch 1.5.1 / torch cu129.

```bash
export PYTHONPATH=src
python -m pytest tests/protocol    # quick, no GPU, no torch import
```

Run through the tooling layer (`runtime/api.py`): `api.Job` wraps system,
configuration, resume-identity checks and run records (`identity.json`,
`run.json`). Worked examples live in [`examples/`](examples/) — from
`harmonic_distance` and `wtmetad_single_walker` to `sidecar_restart` and
`user_system`.

Full test matrix: `tests/run_matrix.sh {cpu|plumed|gpu|crash|all}` (groups and
timings in `docs/VALIDATION.md`). Latest records: `tests/molink` 148 passed with
the neighbour-capable MOLINK build (127 passed / 21 skipped on the default build);
Torch backend 77 passed; runtime regression 166 passed (11-07 record).

## Documentation map

| Topic | Document |
|---|---|
| Design baseline (v0.3; v0.2 superseded, kept as history) | [`OpenMM_ES_Plan_v0.3.md`](OpenMM_ES_Plan_v0.3.md) |
| Current status, snapshot and evidence index | [`docs/STATUS.md`](docs/STATUS.md) |
| Physics contract: CV/bias semantics, hill timing, multi-walker | [`docs/physics_contract.md`](docs/physics_contract.md) |
| MD ↔ sidecar protocol `esc.v2` | [`docs/protocol.md`](docs/protocol.md) |
| Native (MOLINK) line design and roadmap | [`docs/design_molink_leg.md`](docs/design_molink_leg.md) |
| GPU CV Atlas: candidate map (194 CVs, 12 primitives) | [`spilopelia_GPU_CV_Atlas_2026-11-10.md`](spilopelia_GPU_CV_Atlas_2026-11-10.md) |
| Design notes per feature | `docs/design_*.md`, `docs/cv_*.md`, `docs/rmsd_path.md` |
| Latest handovers (implementation / paper) | [`docs/HANDOVER_2026-11-14.md`](docs/HANDOVER_2026-11-14.md), [`docs/HANDOVER_2026-11-13.md`](docs/HANDOVER_2026-11-13.md) |
| Manuscript framework and evidence map | [`paper/manuscript.md`](paper/manuscript.md), [`paper/author_notes.md`](paper/author_notes.md) |

Phase evidence is kept per topic under `experiments/<date>_<topic>/RESULTS.md`.

## Status

The runtime and both backends are functional and regression-tested; the native
module is at 0.8.5 with RMSD / PATHMSD passing direct comparisons against PLUMED.
The manuscript framework is written (main text, SI, figures 1–3); the molecular
application has **not been selected** yet, so no application-specific result is
claimed. Next implementation items: the `api.Job` neighbour-list entry and the
Steinhardt large-N performance hook.

## License

MIT — see [LICENSE](LICENSE).
