# V1 tooling — unified entry, resume identity, run provenance, portable examples (2026-10-25, design; NOT started)

Goal (user, 2026-10-25): make the project usable by others on their own systems, with results they can re-verify —
"别人拿到就能用、结果能够复核" 的 V1。 This document plans the recommended first package (user: "我最建议下一包做")
and records the roadmap for the rest. Nothing here is implemented yet; T1–T11 are decisions for the user.

## 0. V1 roadmap (user's six items, in build order)

| # | Item | Batch |
|---|---|---|
| 1 | Unified OpenMM entry (static / MetaD / OPES / eABF one way; user supplies System, Topology, config; examples free of machine paths) | **this package** |
| 2 | Full resume identity check + run provenance (reject resume on any CV/bias semantic change with a named diff; record versions, platform, precision, seeds, code version) | **this package** |
| — | PLUMED / GPU acceptance of the 2026-10-25 CV batch (prepared, needs 181) | **this package** |
| 3 | Validation matrix as infrastructure (CPU quick / PLUMED oracle / GPU + graphs / crash-recovery groups, per-CV pass table, runnable report) | minimal version in this package (markers + script + table); full automation later |
| 4 | Analysis module (WHAM/MBAR, MetaD/OPES reweighting, periodic CVs, overlap, ESS, replica uncertainty) | next package, own design |
| 5 | Real-protein benchmark + performance ledger (fixed small protein; numerical / sampling / performance acceptance; timing split MD / CV forward / backward / readout / sidecar on a high-end card) | later, own design (needs item 3 + the §12 ledger anyway) |
| 6 | Standard ML-CV ingestion (foreign TorchScript models: features, normalization, PBC, units, model version; gradient + CUDA-Graph validation; one export→sampling example) | later, own design (user flags it as the most valuable *new feature*) |

Not in any batch yet (unchanged from STATUS): 2D eABF (Poisson), OPES multi-walker / adaptive σ, `tcp://` walkers.

## 1. Current state (code facts, 2026-10-25)

- **Entry.** `PathABias.from_config(cfg, system, topology)` exists, but every method is hand-wired in its own
  script: `examples/wtmetad_single_walker/wtmetad.py` spends ~40 of 125 lines on plumbing (find the metad bias →
  `PathBMetaD` → integrator with hardcoded seeds 7919+k / 104729+k → Context → optional minimization →
  `SidecarRunner(..., metad=...)`, plus a separate launcher path for walkers). eABF and OPES have experiment
  scripts only, no example at all. Switching systems means copying and editing these scripts.
- **Machine-specific paths.** `examples/wtmetad_single_walker/wtmetad.py:32` and `examples/ala2_phi_psi/umbrella.py:25`
  hardcode the openmmtools ala2 data directory under `/home/ruigengji/...`.
- **Resume identity.** `SegmentRunner._resume` (`runtime/openmm_torchforce.py:587`) compares **CV column names
  only**; the full semantic check is a recorded gap (`docs/phase4_initial.md`, STATUS "not covered").
- **Run records.** `state.json` holds {step, checkpoint, version, run_id, parameters, cv_names, start_step, sidecar
  state}; `config.resolved.yaml` is dumped on a fresh start. Nothing records python/openmm/openmm-torch/torch
  versions, platform + precision, seeds, or a code version.
- **Tests.** ~15 subdirectories, grouped only by directory; which ones need plumed4dev / GPU / 181 is written in
  `CLAUDE.md` prose, not machine-readable; there is no per-CV pass table.

## 2. Unified entry (`src/om_sampling/runtime/api.py`; decisions T1–T6)

```python
from om_sampling.runtime import api
job = api.Job.from_config("config.yaml", system=system, topology=topology,
                          positions=positions, box=box, outdir="runs/x",     # or a registered loader (T3)
                          platform="CUDA", precision="mixed", cuda_graphs=True,
                          seed=20261025)                                      # derived per walker (T4)
job.run(steps)        # rerunning the same command resumes / extends (existing runner semantics)
```

- **T1 (shape).** One `Job` class in a new `runtime/api.py`; wiring by bias kind — `metad`/`opes_metad` →
  `PathBMetaD` + sidecar method, `eabf` → `PathBEABF` + sidecar method, static kinds → path A only, no biases →
  readout-only. `sidecar.walkers > 1` goes through the existing `multiwalker.run_walkers` launcher. Reject
  (fail-closed) bias combinations that were never validated together (e.g. metad + eabf in one config).
  *Recommendation: as written.*
- **T2 (integrator).** `run:` block fixes LangevinMiddle (temperature, friction, timestep) — the only integrator
  used in any validated experiment here. Other integrators are refused in v1 with a clear message.
  *Recommendation: fixed for now; generalize on demand.*
- **T3 (system loading).** Python API takes `system`/`topology` objects (works for any code that builds a System).
  A small loader registry covers file formats we can validate: `amber` (prmtop + crd) and the analytic models;
  anything else stays user code (`system_loader: mymodule.make_system` in the config). No force-field building in
  this package. *Recommendation: as written.*
- **T4 (initial state + seeds).** One `run.seed`; walker k derives integrator seed and velocity seed from it
  (documented formula), replacing the hardcoded 7919+k / 104729+k. Optional `run.minimize: {tolerance, max_steps}`
  block; default no minimization (restarting from a checkpoint never minimizes — unchanged).
- **T5 (examples).** Rewrite the five examples on `api` (target ≤ ~30 lines each); ala2 data located via
  `openmmtools.data` import when present, overridable by `--ala2-dir` / config; no absolute paths anywhere. New
  `examples/user_system/`: a `make_system.py` skeleton + config — the acceptance demo for "换一个体系,无须复制
  修改实验脚本".
- **T6 (config keys).** `run:` gains: platform, precision, cuda_graphs, mode (strict|async), segment_steps,
  checkpoint_every, temperature_K, friction_per_ps, timestep_ps, seed, minimize, walkers (under `sidecar:` as
  today). Unknown `run:` keys fail closed. (Later additions: force_backend, async_checkpoint, trajectory; 2026-11-15
  hydration_neighbor_list / steinhardt_neighbor_list, MOLINK only, not in the identity: `docs/design_api_neighbor_list.md`.)

## 3. Resume identity + run provenance (decisions T7–T10)

- **T7 (identity contents).** On a fresh start the runner writes `identity.json` next to `state.json`:
  per CV `{kind, resolved atoms, pbc, parameters (canonical order), units}` (secondary-structure CVs: `segments`;
  rmsd/path: the reference arrays as stored), per bias `{kind, cvs, parameters, update_schedule}`, plus
  `{segment_steps, mode, walkers, pace == segment_steps × update_stride checked}`. On resume, compare field by
  field. **No hashes** (project rule, §6.1 of the plan): the rejection message lists CV name, field, old and new
  value ("CV phi: atoms [8, 10, 14, 16] != [8, 10, 14, 17]"). *Recommendation: as written.*
- **T8 (policy matrix).** Any CV/bias identity field, segment grid, mode or walker count changed → **refuse to
  resume** (extending with the same identity stays allowed, as today). Platform or precision changed → refuse by
  default, `Job(..., allow_platform_change=True)` override (bitwise guarantees are gone then, and the log says so).
  Library-version drift (openmm / openmm-torch / torch / numpy / python) → warn loudly, allow.
  *Recommendation: as written.*
- **T9 (provenance record).** `run.json`, written at fresh start and appended on each resume: the versions above,
  platform name + properties actually used, derived seeds per walker, code version = package `__version__` plus
  the optional `OM_ES_CODE_VERSION` env var (PBS scripts can set it; we do not run git).
- **T10 (legacy outputs).** Existing output dirs (no `identity.json`) resume only with
  `allow_legacy_resume=True`; the log records that no identity was checked. *Recommendation: as written.*

## 4. Validation matrix, minimal version (decision T11)

- pytest markers `cpu` / `plumed` / `gpu` / `crash` on the existing tests (they already partition cleanly; the
  CLAUDE.md table moves into the markers), a `tests/run_matrix.sh {cpu|plumed|gpu|all}` wrapper that writes
  `tests/_out/matrix_<date>.log`, and `docs/VALIDATION.md`: one table, rows = every CV kind + every method,
  columns = the four groups, cells = passed (date + evidence pointer) / not run / not applicable. The matrix is
  maintained by hand (the runs are machine-specific); the script makes the "run everything in group X" part
  one command. *Recommendation: markers + script + table now; scheduled automation out of scope.*

## 5. Acceptance of the 2026-10-25 CV batch (runs on 181; part of this package)

- **A1**: `tests/plumed_driver/test_gyrate_position_ss_plumed.py` (values / energy / forces vs `plumed driver`,
  and the NN=8/MM=12 default-switch confirmation); record in the batch's RESULTS.md and close STATUS open item 0.
- **A2**: GPU smoke: gyrate + position on ala2 and the synthetic protein on CUDA, CUDA Graphs on/off, plus a
  frozen-module forces check (the zero-box NaN class from 2026-10-25 was caught exactly there).
  This session's node (yayoi) has no GPU and cannot run plumed4dev — both stay listed for 181.

## 6. Acceptance of this package

- **V-T1** tamper matrix: each identity field changed → resume refused with a named diff; unchanged resume still
  bitwise (existing `tests/restart` keeps passing).
- **V-T2** one entry, three systems: analytic model, ala2 (umbrella + WT-MetaD incl. `--walkers 3`), synthetic
  protein with static bias — all launched through `api.Job`, zero copied scripts, no absolute paths.
- **V-T3** every example runs in the `cpu` group on the analytic models; ala2 examples smoke on 181.
- **V-T4** `run.json` / `identity.json` contents checked by tests (versions match the live environment).
- **V-T5** A1 + A2 above.

## 7. Order of work

identity + provenance (pure runtime, CPU-testable) → `runtime/api.py` + example rewrites → markers / matrix /
VALIDATION.md → 181: A1/A2 + full `plumed`/`gpu`/`crash` groups + the regressions listed in the 2026-10-25 commit
draft. The performance ledger and analysis module get their own designs when their turn comes.
