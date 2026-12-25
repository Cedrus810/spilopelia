# Validation matrix (v1 tooling, docs/archive/design_v1_tool.md §4, decision T11; maintained by hand, 2026-10-27)

One row per CV kind and per method; one column per test group. Cells: ✅ passed (date, evidence) / smoke (ran
end-to-end but narrower than the group's usual checks) / not run / n/a. The groups are the pytest marks (`cpu`,
`plumed`, `gpu`, `crash`); "run everything in group X" is one command:

```bash
tests/run_matrix.sh {cpu|plumed|gpu|crash|all}
```

The runs are hardware-dependent: `cpu` runs anywhere (Reference platform); `plumed` needs `plumed4dev` + `mpirun`
(PLUMED host only, GLIBC 2.43+); `gpu` needs a CUDA GPU + CUDA Graphs (GPU host); `crash` injects process kills (any node, but most crash
tests also carry `gpu`). This table is updated by hand after each accepted run — the evidence pointer is the
authoritative record, not this table. Last full-group runs (2026-10-28, after the backends/torch kernel trim,
`tests/_out/matrix_2026-10-28_trim_*.log`; no newer full-group run is recorded): `cpu` 144 passed (`<dev-host>`);
`plumed` 49 passed (`<dev-host>`); `gpu or crash` minus plumed: 44 passed on the RTX 5090 host.

| Row | cpu | plumed (oracle) | gpu | crash |
|---|---|---|---|---|
| distance / angle / torsion / combine | ✅ 2026-10-15 `tests/spec`, `tests/ensemble` (`experiments/2026-10-15_phase1`) | ✅ 2026-10-15 `tests/plumed_driver` (`experiments/2026-10-15_phase0_pathA`) | ✅ 2026-10-15 `tests/torch_backend` (`experiments/2026-10-15_phase1`) | ✅ 2026-10-16 `tests/restart`, `tests/sidecar` (`experiments/2026-10-16_phase2/3`) |
| coordination / contacts (+ contact-map) | ✅ 2026-10-18 `tests/torch_backend/test_pairs.py` (`experiments/2026-10-18_phase4_initial`) | not run at driver level (validated against a native CustomBondForce / CustomCVForce instead, `experiments/2026-10-18_phase4_initial`; parser subset covered in `tests/spec`) | smoke 2026-10-19 (one 2000-step GPU run; CUDA Graphs / scaling open, STATUS "not covered") | not run (pair CVs) |
| rmsd / pathmsd | ✅ 2026-10-19 `tests/torch_backend/test_rmsd.py` (`experiments/2026-10-19_rmsd_path`) | ✅ 2026-10-19 `tests/plumed_driver/test_rmsd_plumed.py` (CUDA double) | ✅ 2026-10-19 (same, CUDA double) | not run |
| gyrate / position | ✅ 2026-10-25 `tests/torch_backend/test_gyrate_position_ss.py` | ✅ 2026-10-28 A1 `tests/plumed_driver/test_gyrate_position_ss_plumed.py` (values ≤ 4.2e-14 after oracle fixes) | smoke 2026-10-28 A2: ala2 PME, periodic protein (bonded chains) and non-periodic protein match the unfrozen float64 module (CUDA double rel dF ≤ 7.8e-12, mixed ≤ 2.9e-7, graphs on = off) | not run |
| alpharmsd / antibetarmsd | ✅ 2026-10-25 (same batch as above) | ✅ 2026-10-28 A1 (after fixing the oracle PDB and the antibeta CA atoms 6/21: values ≤ 8.3e-17, bias forces 9.3e-13; default switch identical) | smoke 2026-10-28 A2 (same as above; a bond-less periodic system deviates by design: CUDA wraps per molecule, contract §1.3) | not run |
| static biases / path A | ✅ 2026-10-15 (`tests/ensemble`, `tests/restart`) | ✅ 2026-10-15 | ✅ 2026-10-15 (CUDA Graphs) | ✅ 2026-10-15 `tests/restart` (bitwise resume) |
| MetaD (path B, WT-MetaD, multi-walker) | ✅ 2026-10-19 `tests/metad/test_metad_nonperiodic.py` (Reference, non-periodic tables N1–N4) | ✅ 2026-10-16…19 `tests/metad` (V1–V6, WALKERS_MPI replay re-run 2026-10-19) | ✅ 2026-10-16 `tests/metad/test_metad_runner.py`, `test_metad_multiwalker.py` | ✅ md / sidecar / walker crash + resume bitwise (backpressure D4 2026-10-18) |
| OPES_EXPANDED (umbrella line) | ✅ 2026-11-18 `tests/opes_expanded/test_opes_expanded_runner.py` (Reference: zero table during observation, table vs analytic O(h^4), strict == lag-1, outside-grid stop) | ✅ 2026-11-18 EX-V1 `tests/opes_expanded/test_opes_expanded_replay.py` (`plumed driver` ECV_UMBRELLAS_LINE + OPES_EXPANDED) | smoke 2026-11-18 ala2 CUDA via api.Job; MOLINK leg ✅ 2026-11-18 `tests/molink/test_molink_new_tables.py` (CUDA: crash-resume bitwise, final table vs TorchForce leg) + ala2 api.Job molink smoke | ✅ MD crash + resume bitwise, inside and after the observation phase |
| VES_LINEAR_EXPANSION | ✅ 2026-11-18 `tests/ves/test_ves_runner.py` (Reference: table vs analytic O(h^4), strict == lag-1, outside-interval run) | ✅ 2026-11-18 VE-V1 `tests/ves/test_ves_replay.py` (`plumed driver` VES + OPT_AVERAGED_SGD) | smoke 2026-11-18 ala2 CUDA via api.Job; MOLINK leg ✅ 2026-11-18 `tests/molink/test_molink_new_tables.py` (CUDA: crash-resume bitwise, final table vs TorchForce leg) + ala2 api.Job molink smoke | ✅ MD crash + resume bitwise (`test_ves_runner.py`) |
| OPES_METAD_EXPLORE | ✅ 2026-11-18 `tests/opes_explore/test_opes_explore_runner.py` (Reference: table vs direct sum, strict == lag-1, crash-resume, outside-grid) | ✅ 2026-11-18 OE-V1 `tests/opes_explore/test_opes_explore_replay.py` (`plumed driver` OPES_METAD_EXPLORE) | smoke 2026-11-18 ala2 CUDA via api.Job; MOLINK leg ✅ 2026-11-18 `tests/molink/test_molink_new_tables.py` (CUDA: crash-resume bitwise, final table vs TorchForce leg) + ala2 api.Job molink smoke | ✅ MD crash + resume bitwise (`test_opes_explore_runner.py`) |
| PBMetaD | ✅ 2026-11-18 `tests/pbmetad/test_pbmetad_runner.py` (Reference: combiner PB-V2, strict == lag-1, outside-grid stop) | ✅ 2026-11-18 PB-V1 `tests/pbmetad/test_pbmetad_replay.py` (`plumed driver` PBMETAD) | smoke 2026-11-18 ala2 CUDA via api.Job; MOLINK leg ✅ 2026-11-18 `tests/molink/test_molink_pbmetad.py` (module 0.8.7: combiner parity, ties, 800 kT, crash-resume bitwise, create errors) + ala2 api.Job molink smoke | ✅ MD crash + resume bitwise (`test_pbmetad_runner.py`) |
| CVGraph: nested combine (S6), one MOLINKForce per job (S1) | ✅ 2026-11-20 plan report on DHFR configs (CPU) | ✅ 2026-11-20 `tests/plumed_driver/test_combine_nested_plumed.py` (3-level nested COMBINE vs `plumed driver`) | ✅ 2026-11-20 `tests/molink/test_molink_cvgraph.py` (RTX 5090, module 0.8.8: MOLINK vs TorchForce, FD, 0.8.8 == 0.8.7 without nesting, path B, create errors, S1 merged vs two Forces, identity rules) + complex DHFR workload smoke | ✅ S1 merged runner crash-resume bitwise (DoubleWell2D) |
| OPES_METAD | ✅ 2026-10-20 `tests/opes/test_opes_runner.py` (Reference + PLUMED replay) | ✅ 2026-10-20 O-V1 / O-V4 | smoke 2026-10-20 ala2 GPU (O-V4 acceptance) | ✅ runner crash tests (`tests/opes/test_opes_runner.py`) |
| eABF / CZAR | ✅ 2026-10-20 `tests/eabf` (estimators + Reference runner) | n/a (local PLUMED has no DRR) | smoke 2026-10-20 ala2 GPU (A-V5) | ✅ runner crash tests (`tests/eabf/test_eabf_runner.py`) |
| restrained string | ✅ 2026-10-21…22 `tests/string` (S-V1, S-V4, S-V3) | n/a | ✅ 2026-10-22 S-V5 | ✅ S-V4 walker / Sidecar crash resume bitwise |
| v1 api entry (`api.Job`) | ✅ 2026-10-27 `tests/api` (CPU acceptance) | n/a | 2026-10-28: `wtmetad.py --walkers 3` smoke ✅; `umbrella.py --windows 0` ✅ (after passing `topology`) | not run at api level (walker / Sidecar crash recovery is covered for the runner layer in `tests/protocol`, `tests/metad`, `tests/string`) |
| repo rules (static checks: no `torch.compile`, no hashing for identity, no `/tmp` outputs, TorchForce freeze / graph safety, no torch in sidecar / transport, no PUB/SUB, no placeholder backends) | ✅ 2026-12-07 `tests/lint/test_repo_rules.py` (7 passed) | n/a | n/a | n/a |

Known gaps on purpose (STATUS "not covered"): pair CVs on GPU / CUDA Graphs beyond the smoke; gyrate / position /
secondary-structure CVs on GPU beyond the A2 smoke; path B with cross-molecule CVs beyond one
smoke; NPT on path B; large systems.
