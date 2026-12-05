# openmm-ES status (snapshot 2026-11-29)

Design baseline: `OpenMM_ES_Plan_v0.3.md`; physics and timing: `docs/physics_contract.md` and `docs/protocol.md`.
Latest handover: `docs/HANDOVER_2026-11-27.md` (updated 2026-11-28; boundary patches C1–C3 + 0.8.21/0.8.22 + molink b6 merged live 2026-11-27 21:17, G2 310.5 → 226.3 µs/step fresh / ~357 → ~228 µs/step at 50 ns on 5090; hang ruled out; 18 × 50 ns three-arm production completed and analyzed); all handovers are indexed (newest first) in "Handover index" below.
Long-term CV map: `spilopelia_GPU_CV_Atlas_2026-11-10.md`; MOLINK implementation order: `docs/design_molink_leg.md`;
open tasks: `TODOLIST.md` (1120 / 1122 / 1126) and `CODE_GAPS_2026-11-20.md`.
This snapshot supersedes present-tense statements in older dated records, older handovers and the "Snapshot history"
section (the per-version snapshots 0.8.5 → 0.8.15 and the 11-14 work order were moved there on 2026-11-23, unchanged).

## Current snapshot (2026-11-29)

- **Native module:** source and `build/molink/` = `ost_geom_bias` **0.8.22** (0.8.21 GPU 2D spline fitting + 0.8.22 GPU OPES table construction + C++ `ost_opes_host.so` + C1–C3 binary transport/checkpoints with MOLINK `b6-20261127T102558`, merged 2026-11-27 21:17; 0.8.20 backup `experiments/2026-11-27_gpu_spline/live_before_merge/build_molink_0.8.20_backup/`; 0.8.19 backup `experiments/2026-11-26_drmsd/build_molink_0.8.19_backup/`; 0.8.19 = build_v9, swapped 2026-11-25, user "可以";
  0.8.18 backup `experiments/2026-11-24_layer_streams/build_molink_0.8.18_backup/`; 0.8.17 backup `experiments/2026-11-24_layer_streams/build_molink_0.8.17_backup/`; 0.8.16 backup `experiments/2026-11-24_layer_streams/build_molink_0.8.16_backup/`; 0.8.15 backup
  `experiments/2026-11-23_c2_torsion_perf/build_molink_0.8.15_backup/`; 0.8.13 backup
  `experiments/2026-11-22_geombias_split/build_molink_0.8.13_backup/`). What each of 0.8.8–0.8.15 changed is
  in "Snapshot history" below and in the project `CLAUDE.md`.
- **Runtime:** `transport/`, `sidecar_client`, `state_store`, `sidecar/process` forward to `molink.runtime` (R5 / R1; R2
  implemented 11-20, `docs/plan_r5_runtime_switch.md`); run with `PYTHONPATH=src:/home/ruigengji/molink`.
- **Application = PTP1B (TODOLIST 1120):** paper check (Yeh 2023 JCIM; SI not read), system 1SUG / 2CM2 (2–284,
  48.6k atoms), CV ladder C1–C5 and two-state boxes (`docs/design_ptp1b_cv.md`); base code B1 `trig`, B2 `cvpath`,
  B3 `om_sampling.bench`, B4 `om_sampling.analysis.opes_dg` done (`docs/design_ptp1b_base.md`). Model without α7
  (the user can rebuild α7 with MODELLER).
- **G2 same-session speed, module 0.8.22 vs openmm-plumed (2026-11-29, fulda RTX 5090, user "你补一波"):** cfg_nfs G2_closed_s1, 200,000 steps from a fresh start, 2 rounds: ours 4,434 / 4,449 steps/s (≈ 225 µs/step), PLUMED best (1 thread) 2,127 / 2,085, 8 threads 1,769 ⇒ **2.11×** (rounds 2.08 / 2.13; 11-26 with 0.8.20 was 1.50×). Fresh-start state only; no PLUMED number at the 50 ns bias state. `experiments/2026-11-29_g2_plumed_speed/RESULTS.md`.
- **1120-04 benchmark (fulda RTX 5090, module 0.8.15, ms/step):** OpenMM 0.209; MOLINK C1–C5 0.226 / 0.248 / 0.260 /
  0.272 / 0.315; PLUMED best 0.404 / 0.515 / 0.725 / 0.768 / unsupported (hydration); TorchForce 0.648 → 1.409. Full
  adaptive job (C3 + OPES): MOLINK ≈ 0.29, PLUMED 0.714, TorchForce ≈ 1.53. `experiments/2026-11-22_bench_ptp1b_v2/`.
  1120-07 sharing ablation: only the high-overlap W-share case gains (CV cost −11%); PTP1B layers share 1.6%, no gain
  (`experiments/2026-11-22_ablation/`).
- **1120-05 pilot round 1 (analysed 2026-11-23; PBS yayoi02/03 RTX 3090, group A OPES(dwpd, rwpd), 3 seeds × 2 starts
  × 50 ns):** 4 finished, open_s2 / open_s3 stopped by CVOutsideGridError (dwpd > 2.5 nm, no upper wall). 0 round trips;
  ΔG undefined. Unbiased σ runs stopped at 19:41, cause unknown. `experiments/2026-11-22_ptp1b_pilot/RESULTS.md`.
- **1120-05 pilot round 2 (user "可以跑", Q1–Q6 as suggested; PBS yayoi05 / 06 RTX 3090, yayoi31 / 32 RTX 4080 SUPER,
  started 11-23 05:00):** read-only log check 11-23 14:56:
  - group A (OPES dwpd, rwpd + dwpd upper wall): 5 of 6 reached 25,000,000 steps (50 ns) with 0 resyncs; A_closed_s2 at
    step 20,840,000 and its log was still growing (14:55:50).
  - group B (with `s_PDFG` cvpath): **all 6 stopped with `OpenMMException: Particle coordinate is NaN`** at steps
    1.11 M – 6.15 M (2.2–12.3 ns). Read-only check (11-23): root cause not found; B differs from A only by the
    cvpath `spdfg` bias (first long MD with cvpath forces); hypotheses and the replay check in RESULTS.md. Per-step replays of all 6 (4080 SUPER, 12,000 steps each, not bitwise): no NaN; force
    spikes up to 73,330 kJ/mol/nm on Phe182 N only when z is large and s jumps between path ends
    (`experiments/2026-11-23_ptp1b_nan/RESULTS.md`); FD check (183): forces match to 1e-3 near the path; far from the path (z ~ 6.5) FD only
    starts converging at h = 1e-5 nm (bias extremely stiff), H2 not excluded. Closed here per the user's direction.
  - `opes_dg` of group A (2026-11-26, 181): only open_s3 visits both boxes after the 20 % discard (2 open frames), ΔG +35.1 kJ/mol, not usable (paper −10.9). `experiments/2026-11-23_ptp1b_pilot2/` (PLAN.md, RESULTS.md, `opes/*.log`).
- **1120-08 multi-bias / multi-walker (2026-11-23; design_multibias §5 suggestions, built after the user's "你负责 继续干
  openmm-ES 部分的代码 工作"):** multi-walker OPES_METAD (`on_round`, code from 11-22 evening) accepted: vs PLUMED
  WALKERS_MPI 4 passed, 2-walker ala2 runner (strict bitwise, crash / relaunch bitwise, async once) 4 passed.
  New method `composite` (OPES / MetaD components, `PathBMulti` on both legs, `api` wiring, `opes_dg` sum of
  components): strict == independent reference bitwise, crash + resume bitwise (Reference and MOLINK CUDA), each
  component vs PLUMED identical, MOLINK vs TorchForce within bound, Job on both backends. Contract §5.1f, §6;
  `experiments/2026-11-23_opes_multiwalker/RESULTS.md`. PTP1B composite smoke (181, 2080 Ti, user "你冒烟"):
  OPES(dwpd, rwpd) pace 500 + OPES(spdfg) pace 1000 + wall, 50,000 steps clean, ~1,250 steps/s at the end
  (`experiments/2026-11-23_ptp1b_composite_smoke/`). Not yet: frozen components, multi-walker composite.
- **Module 0.8.16 candidate (2026-11-23, user "你可以做加速线路"; `experiments/2026-11-23_c2_torsion_perf/`):**
  geomBiasKernel: energy terms / chain products per thread (thread 0 only accumulates), per-point force lists, torsion
  angle and gradient in two warps, sincos for trig rows. Bitwise = 0.8.15 on 10 PTP1B variants (walls, nested
  combine); C2's 20 CVs geomBias 39.4 -> 24.4 us/step on 2080 Ti (whole step unchanged there: overlapped);
  tests/molink 208 passed (181). Swapped into `build/molink/` 2026-11-24 11:33 (user "是的"); 0.8.15 backup in that experiment dir.
  5090 (fulda, run by molink-72 with their ptp1b_c2.py, 17:52): ost per-step add-on 19.1 -> 12.1 us (-37%), KERNELCRAFT
  fused 9.3; parity PASS (molink `experiments/2026-11-23_md2_torsion/RESULTS.md` §2c).
- **Module 0.8.17 (swapped into build/molink 2026-11-24 20:17, user "可以"; 2026-11-24, C3–C5 line, user "是的 走 c3-5 开始处理"; `experiments/2026-11-24_layer_streams/`):**
  msd / hydration / Steinhardt chains on module-owned streams (fork / join events), kernels unchanged. fulda 5090:
  bitwise = 0.8.16 on 10 variants; wall/step C3 214.8 -> 206.7, C5 270.4 -> 250.7 us (-7.3%); + hydKernel float prefilter /
  tile skips (build_v2, bitwise): C5 270.0 -> 233.7 us (-13.4%), hydKernel 28.2 -> 11.9 us; + pairForce one-entry rows per thread (build_v3, bitwise):
  C5 223.4 us (-17.3% vs 0.8.16), C3 208.2 (v2 206.5); full tests/molink regression of build_v3: 208 passed (fulda, 12:54).
  + msdKernel reduce / scan level skips and compile-time reduce width (build_v5 = **current source**, 17:51; bitwise =
  0.8.16 on 10 variants on 181 and 5090): msdKernel C1 16.3 -> 12.3, C5 17.8 -> 15.1 us; wall C1 193.3 -> 191.8, C5
  unchanged (hydration chain as long as msd); msd's thread-0 QCP (~15k cycles) is the bitwise floor. build_v5
  regressed 19:48-20:07 on fulda: 208 passed. MOLINK async execution (molink build async-20261124T174236, bench key
  molink_async; C5 forces bitwise on / off): 5090 sync -> async C3 206.7 -> 192.7, C5 223.2 -> 216.7 us (cause of the small C5
  gain not looked at -> found: nonbonded / PME and MOLINK compete, MOLINK becomes the critical path; stream priority
  (module v6 + molink option) no effect, nonbonded's 680 blocks are resident first). **Source = 0.8.18 candidate v8**
  (branch stream priority + force clear right after the fork; bitwise on 181; tests/molink 208 passed on fulda 22:20; swapped into build/molink 2026-11-24 22:55, user "可以").
  With molink build async-20261124T204854 (no side-stream memset) + v8, async: C5 201.7, C3 188.6 us (5090; 0.8.16 sync
  270.0 / 214.7); the C5 critical path is now geomBias (40 us under nonbonded contention). `run.molink_async`
  (api, default off, not in the identity; tests/molink/test_molink_async.py 3 passed on 181 with the async build).
  **Source = 0.8.19 candidate v9** (geomBias thread-0 work spread, bitwise on 181; C5 async 201.8 -> 198.5 us; tests/molink
  209 passed / 2 skipped on fulda 2026-11-25 03:23; swapped into build/molink 2026-11-25, user "可以"). Composite frozen components
  (sidecar.frozen_after_step) and multi-walker composite (design_multibias §3a, user "可以") done 11-25 (contract §5.1f,
  §6 "Composite"); 1120-08 has evidence for every completion item.
  PTP1B full Job (C3 + OPES, fulda 5090, 0.8.19, 2026-11-25): MD loop 263.0 us/step sync -> 243.0 async (+8.3%
  throughput), Job.run() 55k steps 17.6 -> 16.4 s (`experiments/2026-11-25_ptp1b_job_async/`).
  Composite job (2 OPES tables + wall): 307.2 -> 272.8 us/step. PLUMED (best, 1 thread): C3 + OPES 708 us/step
  (MOLINK async 2.92x faster), composite 473 us/step (1.73x).
  Segment boundary (11-25 pm): the Sidecar's full OPES table rebuild grew with the kernels (37-86 ms at the 50 ns
  pilot's 2,390 kernels, on the MD's critical path in strict mode) -> cached per-block node sums, 2.8-4.9 ms per update
  (rounding-level change, rebuild == cache bitwise); 2D spline coefficients 8 threads from 20k nodes (bitwise).
  Segment boundary (2026-11-25 pm, user "修一修"): OPES table now block-cached and rebuilt incrementally (pilot end state,
  2,390 kernels: 37-86 ms -> 2.8-4.9 ms per update; rounding-level change, cached == rebuilt bitwise); 2-D spline
  coefficients 8 threads by default from 20,000 nodes (bitwise). tests: opes / opes_explore / analysis / molink tables 81 passed.
  Pilot resumed at 50 ns (2,390 kernels, fulda 5090, strict): 2688 -> ~3282 steps/s (+22%), MD wait per update 43.7 -> 8.7 ms.
  Also unanswered: sync cudaMemset in ensure_device ->
  cudaMemsetAsync on the given stream (molink async execution uses a non-blocking stream); C1 / C2 +1 us = within
  noise (single runs; user "这俩是误差"). Remaining MOLINK critical path at C5 ~100 us:
  hydration chain ~37, geomBias 24, pairForce 14.6, serial with computeNonbonded 53 (plugin-level overlap = molink).
- **1120-05 production plan (2026-11-25, `experiments/2026-11-25_ptp1b_production/PLAN.md`):** P2 short trial (composite OPES(dwpd, rwpd) + OPES(s_PDFG) + dwpd wall + cvpath z wall at 5.0; yayoi32 RTX 4080 SUPER, MOLINK async, 2,537 steps/s): 2 of 4 runs NaN (closed_s1 at 0.12 ns, closed_s2 at 1.55 ns with z = 0.14), the 2 open starts 20 ns with 0 round trips (`p2/RESULTS.md`). The z wall does not stop the NaN. P1 needs per-walker start structures (closed / open systems differ by 18 atoms). Next scheme waiting for the user. P1 prerequisite done 2026-11-25 (user "可以" = `docs/design_walker_systems.md` W1-W3): `system.walkers` per-walker loader parameters, CV-atom check before launch, `run.walker_gpus`; tests/api 28 passed; 181 smoke closed + open walkers sharing one OPES clean (`experiments/2026-11-25_ptp1b_production/p1/RESULTS.md`). P1 short trial waits for a node.
- **PTP1B three CV arms (2026-11-26, `experiments/2026-11-26_ptp1b_cv_arms/PLAN.md`):** G0 OPES(dwpd, rwpd), G1 OPES(dwpd, f), G2 OPES(drx, f) (drx = new drmsd CV, 112 WPD x P-loop CA pairs vs 1SUG; f = flip coordinate of D181 psi / F182 phi); state criterion = the two salt bridges (not biased). Formal run: 18 x 50 ns (3 arms x closed / open x 3 seeds) submitted on PBS yayoi15 (RTX 4090) 2026-11-26, PBS job 33940, running at 2,819 steps/s (~2.5 h per run, ~44 h total; node clock ~14 h behind). Same-card speed (5090, §9): ours 251 / 291 / 311 us/step vs PLUMED 467-474 (1.87x / 1.63x / 1.50x). Next work = TODOLIST 1126 (segment-boundary cost grows with the OPES table).
  1126-00 measured (2026-11-27, 5090, `experiments/2026-11-27_boundary_perf/RESULTS.md`): the overhead over OpenMM is
  ~all at the 500-step boundary (nsys: G0 46, G2 108 us/step; ordinary steps identical across arms, MOLINK overlapped on
  side streams). G2 per boundary 47 ms (70 ms at 50 ns): table commit 27 (host spline 11, setTableValues 6.7,
  updateParametersInContext 6.0), Sidecar wait 13 (30 at 50 ns), checkpoint 4 (12 at 50 ns), readout 2.5. Biggest cut:
  1126-02(b) GPU spline / node-only upload (~-44 us/step), needs a design doc.
  1126-02(b) done as candidate 0.8.21 (2026-11-27, user "走起"; `docs/design_gpu_spline.md`, `experiments/2026-11-27_gpu_spline/`):
  2D non-periodic tables fitted on the GPU, bitwise = 0.8.20 (coefficients, forces, 2,000-step trajectory, resume);
  5090 G0 / G1 / G2 252.6 / 289.5 / 310.5 -> 236.8 / 263.2 / 273.7 us/step. NOT merged: src/ and build/molink untouched
  while the yayoi15 production (reads them live from NFS) runs; merge + swap after it ends and the user says "可以".
- **Machines (user 2026-11-23 "别 183  跑  181"):** tests and GPU checks on 181, not 183.
- **molink sync (11-23, molink-72 reply, not verified here):** nothing blocks molink on openmm-ES. M-D stage 2
  (KERNELCRAFT operators) base D1–D6 done (molink `experiments/2026-11-22_md2_foundation/`), not scheduled: on the
  0.8.15 PTP1B numbers it estimates at most ~10 µs/step (~3%) gain; waiting for the user (stop vs. torsion + cos / sin
  demo). Claude first read the user's "可以" as "stop" — **wrong**: the user told molink directly on 11-23
  "molink 做"二面角 + cos / sin"示范" (relayed by molink-72, not seen here). molink builds KERNELCRAFT operators for the
  PTP1B C2 torsions + trig (contract §1, §1.6) and compares with OpenMM native and ost_geom_bias 0.8.15 on 180;
  nothing needed from openmm-ES now.
  Done 11-23 (molink-72 report, not verified here): KERNELCRAFT `cv_torsion_bias` (φ, c·cos / c·sin), on 180 / 2080 Ti
  for the 20 C2 CVs of PTP1B: same energies / forces as ost_geom_bias 0.8.15; per-step add-on KERNELCRAFT fused +30.1,
  ost_geom_bias +37.4, unfused +133, OpenMM native +543 µs (base 555); molink `experiments/2026-11-23_md2_torsion/`.
  Repeated on fulda RTX 5090 (16:56–16:57, molink-72 report, not verified here; base 208 µs/step, 10 × 2000 steps):
  KERNELCRAFT fused +8.2, ost_geom_bias 0.8.15 +19.1, unfused +102, OpenMM native +439 µs/step; four-way parity PASS,
  fused == ost_geom_bias energies / forces. Lead for acceleration: on this 20-torsion/trig set our module costs ~2.3x the
  fused KERNELCRAFT operator (cause not examined). The three R2 interface suggestions are only noted in molink `docs/RUNTIME_DESIGN.md`, not scheduled.
- **Commit drafts:** the newest in `.commit_drafts/` is `2026-11-18_1630_AC_molink_leg_new_methods.md`; nothing after
  that has a draft (waiting for the user to confirm).

### Representative performance evidence

All rows below are DHFR 23,558 atoms, CUDA mixed, RTX 5090. Keep integration-loop throughput, whole `Job.run()`
wall time and CV/bias overhead separate. Reported ranges/uncertainties live in the linked experiment reports.

| Workload | Recorded result | Scope / evidence |
|---|---|---|
| 2D phi/psi WT-MetaD | MOLINK 1098 vs openmm-plumed (8 threads) 579 ns/day; 1.90x loop throughput | 5 rotated rounds; our loop includes Sidecar, commits and background checkpoints; whole MOLINK Job median 840 ns/day. `experiments/2026-11-05_metad_profile/RESULTS.md` |
| 1D coordination WT-MetaD, ~1e5 pairs | MOLINK 1041 vs PLUMED (16 threads) 410 ns/day; 2.54x loop throughput | 3 rotated rounds; PLUMED stretches its switch, so definitions differ slightly. `experiments/2026-11-07_metad_coordination/RESULTS.md` |
| OPTIMAL RMSD, 159 CA / 1268 heavy atoms | Native overhead +0.040 / +0.077 ms/step; PLUMED +0.149–0.177 | Static bias overhead, not whole-run speedup. `experiments/2026-11-08_molink_rmsd/RESULTS.md` |
| PATHMSD, 159 CA x 5 / 20 refs; 1268 heavy x 5 | Native overhead +0.043 / +0.053 / +0.083 ms/step; 2.6–3.8x lower than the fastest tested PLUMED thread setting | Static bias, 10 paired rounds; s/z share frame calculations. `experiments/2026-11-11_molink_pathmsd/RESULTS.md` |
| Hydration, W=7023, L=256 | All-pairs overhead +0.1419 -> neighbour +0.0581 ms/step | 2.44x lower overhead; whole-step speedup ~1.42x. At L=25 neighbours are slightly slower, so default remains off. `experiments/2026-11-11_molink_neighbor_hydration/RESULTS.md` |

### Current work order (2026-11-23)

**Direction (用户 2026-11-23："我们接下来 不是 死磕这个玩意儿 。。。 我们接下来是 死磕加速 和方法 （ 别搞错方向了喂"):** the main line is acceleration and methods; pilot problems such as the group-B NaN are
closed once a conclusion is reached, not dug into.

1. 1120-05 pilot round 2: analyse group A with `opes_dg` once A_closed_s2 ends; group B NaN needs a diagnosis plan
   (user to decide). A formal pilot needs a plan table and GPU budget first.
2. 1120-08: core done 11-23 (see snapshot); remaining: frozen components, multi-walker composite, PTP1B composite smoke.
3. PTP1B system follow-ups: α7 model (user, MODELLER); dwpd / rwpd check on the equilibrated starts; why TorchForce's
   full job is slow (inferred: path B recomputes table CVs, unverified).
4. 1122-01 multiple time steps per CV: parked (user "todo 里挂着"), not urgent.
5. 1120-15 paper: software evidence and molecular-science evidence written up separately; the manuscript (`paper/`)
   was last synchronized on 11-20 (module 0.8.7, SERT OPES) and does not contain the PTP1B work yet.

These are priorities, not new authorisation to launch compute, rebuild dependencies or change runtime semantics.

## Handover index (newest first; each file's own "必读" section lists what to read)

| File | Content |
|---|---|
| `docs/HANDOVER_2026-11-27.md` | 11-27: 1126 boundary work (0.8.21 GPU spline, 0.8.22 OPES GPU table, C1-C3 binary tables/state with molink, OPES C++ loops), bitwise acceptance, 5090 timings, NaN in the f arms, a test hang under the patch stack |
| `docs/HANDOVER_2026-11-26.md` | 11-25 pm / 11-26: P1 / P2 short trials (no round trips), per-walker systems in api, three-CV-arm plan, new CV drmsd (module 0.8.20 swapped), same-card speed vs PLUMED, production on yayoi15, TODOLIST 1126 |
| `docs/HANDOVER_2026-11-25.md` | 11-24 eve / 11-25: 0.8.17-0.8.19 swapped, MOLINK async (run.molink_async), 1120-08 closed (frozen components, multi-walker composite, fulda acceptance), PTP1B job timing vs PLUMED, OPES table block cache, pilot-2 group A analysis, production plan draft |
| `docs/HANDOVER_2026-11-24.md` | 11-23 / 11-24: docs cleanup, NaN parked, 1120-08 (multi-walker OPES, composite), module 0.8.16 (swapped), 0.8.17 candidate v3 (streams, hydration, pairForce), molink async request, 13:00 regression |
| `docs/HANDOVER_2026-11-22_pm.md` | B1–B4, PTP1B system / CV ladder, 0.8.15 swapped in, 1120-04 benchmark incl. PLUMED, 1120-07 ablation, PTP1B OPES short trial, 1120-08 design pending |
| `docs/HANDOVER_2026-11-22.md` | R2, modules 0.8.9–0.8.13, boundary readout speed-up, hydration / q6 ncu |
| `docs/archive/handover/HANDOVER_2026-11-20.md` | MOLINK legs of the 11-18 methods, PBMetaD combiner 0.8.7, TODOLIST 1120 order, molink division of work, CVGraph first version |
| `docs/archive/handover/HANDOVER_2026-11-18.md` | `plumed_all` build, SERT same-card 1 ns comparison, MOLINK 50 ns, PBMetaD / OPES_EXPLORE / VES / OPES_EXPANDED first versions |
| `docs/archive/handover/HANDOVER_2026-11-14.md` | Steinhardt v6, LOCAL_Q4 / Q6 (0.8.4), 0.8.5, RMSD / PATHMSD vs PLUMED; 11-15 update: group chaining 0.8.6, `api.Job` neighbour keys |
| `docs/archive/handover/HANDOVER_2026-11-13_pm.md` | PATHMSD 0.8.0, A4 0.8.1, A6 q4 / q6 0.8.2–0.8.3, Context VRAM leak, DHFR restart not bitwise |
| `docs/archive/handover/HANDOVER_2026-11-13.md` | documents / paper line: paper framework, E1 / E2 routes |
| `docs/archive/handover/HANDOVER_2026-11-11.md` | Atlas route, A1 hydration 0.5.0, A2 groups / COMBINE 0.6.0–0.7.0 |
| `docs/archive/handover/HANDOVER_2026-11-08.md` | MOLINK rmsd 0.4.0, gyrate 0.4.1, RMSD plan |
| `docs/archive/handover/HANDOVER_2026-11-06.md` | 5090 MetaD vs TorchForce / openmm-plumed, performance fixes |
| `docs/archive/handover/HANDOVER_2026-11-05.md` | MOLINK as second force path, M1 / M2, 2D eABF FES |
| `docs/archive/handover/HANDOVER_2026-11-03_pm.md`, `docs/archive/handover/HANDOVER_2026-11-03.md` | Sidecar fixes, trajectory output, TorchForce fixed cost, MOLINK module |
| `docs/archive/handover/HANDOVER_2026-10-27.md` | V1 tool package |
| `docs/archive/handover/HANDOVER_2026-10-22.md` | string |
| `docs/archive/handover/HANDOVER_2026-10-20.md`, `docs/archive/handover/HANDOVER_2026-10-19.md` | non-periodic tables, RMSD / PATHMSD, OPES start (10-20 superseded by 10-22) |
| `docs/archive/handover/HANDOVER_2026-10-17.md` | code map, Phase 3 pitfalls |

## Snapshot history (moved here unchanged on 2026-11-23; present tense refers to the date of each bullet)

### Snapshot bullets as of 2026-11-23 morning

- **1120-05 pilot OPES (analysed 2026-11-23; PBS yayoi02/03 RTX 3090, group A OPES(dwpd, rwpd) only, σ / barrier as the
  short trial, 3 seeds × 2 starts × 50 ns):** 4 finished, open_s2 / open_s3 stopped by CVOutsideGridError (dwpd > 2.5 nm,
  no upper wall). 0 round trips in all 6; closed starts enter open once and never return; open starts never reach the
  closed box (dwpd ≥ 0.92). ΔG undefined (no closed frames after 20% discard). Unbiased σ runs stopped at 19:41, cause
  unknown. `experiments/2026-11-22_ptp1b_pilot/RESULTS.md`. Revised pilot plan (dwpd upper wall, measured σ, group B
  s_PDFG; user "可以" to writing it): `experiments/2026-11-23_ptp1b_pilot2/PLAN.md`; user "可以跑" (Q1–Q6 as suggested).
  Done 11-23: `opes_dg` reweights with static walls too (tests/analysis 7 passed); step 0 σ (dwpd 0.0295, rwpd 0.0038,
  s_PDFG 0.030 nm/–); A / B smoke on 183 clean; PBS scripts for yayoi05 / 06 / 31 / 32 handed to the user.
  `experiments/2026-11-23_ptp1b_pilot2/RESULTS.md`.
- **2026-11-22 evening handover: `docs/HANDOVER_2026-11-22_pm.md`.** PTP1B OPES short trial (MOLINK, 2 × 5 ns from the
  equilibrated starts) ran cleanly; no closed↔open round trip yet (open start's PDFG flipped to closed-like at ~4 ns);
  `experiments/2026-11-22_ptp1b_opes_trial/`. Next: user decisions on design_multibias M1–M6; 1120-05 pilot plan.
- **Module 0.8.15 candidate (2026-11-22, user "可以"; `experiments/2026-11-22_geombias_split/`):** geomBiasKernel one block of
  64 threads (CV geometry, row functions, CVPATH frames, forces per atom in parallel; sums in the 0.8.14 order): bitwise
  = 0.8.14 on 8 PTP1B variants, tests/molink 20 files pass; geomBias at PTP1B C5 140 → 35 µs, step 386 → 282 µs (5090).
  Swapped into build/molink the same afternoon (user "可以"; 0.8.13 backup in that experiment dir).
- **1120-04 / 1120-07 first numbers (2026-11-22, fulda 5090, PTP1B closed start, 0.8.14 candidate):** ms/step OpenMM
  0.209; MOLINK C1 0.226 → C5 0.422; PLUMED best C1 0.407 → C4 0.764 (C5 unsupported: hydration); TorchForce 0.648 →
  1.411; parity all within (PLUMED pair CVs newly expressed, contract §1.1). Sharing ablation: only W-share (63% shared
  pairs) gains (CV cost −11%); PTP1B layers share 1.6%, no gain; MOLINK's cost on these layers is the single-thread
  geomBiasKernel (72 / 140 µs). `experiments/2026-11-22_bench_ptp1b/`, `experiments/2026-11-22_ablation/`.
- **PTP1B system + CV manifest (2026-11-22; user "往下走就行了" = design_ptp1b_cv P1-P6 as suggested):** paper checked
  (Yeh 2023 JCIM, DOI 10.1021/acs.jcim.3c00286), 1SUG / 2CM2 built (2-284, 48.6k atoms, amber99sbildn / TIP3P;
  `experiments/2026-11-22_ptp1b_system/`), CV ladder C1-C5 (`experiments/2026-11-22_ptp1b_cv/`), rwpd = loop self-aligned
  RMSD (reproduces the paper's boxes on the crystals), per-layer parity MOLINK / PLUMED within bounds on fulda.
- **PTP1B base code B4 = OPES reweighting ΔG (2026-11-22; user "好了继续" after the B1–B5 question, taken as "as suggested"):**
  `python -m om_sampling.analysis.opes_dg` (final-bias reweighting, two CV-box states, blocks, n_eff, per-run averaging,
  ΔG vs sim time / GPU-hours); `tests/analysis` 6 passed (181 CPU); `experiments/2026-11-22_opes_dg/RESULTS.md`.
  B3 bench `python -m om_sampling.bench` (parity then rotated timing; smoke 181 Reference + fulda CUDA, a 1% kappa
  error is stopped; `experiments/2026-11-22_bench/RESULTS.md`). B1 kind `trig`, B2 kind `cvpath` (TorchForce + MOLINK
  module **0.8.14 candidate** `experiments/2026-11-22_ptp1b_base/build_v2`, NOT swapped into build/molink; PLUMED CUSTOM /
  FUNCPATHGENERAL parity, tests/molink all pass on fulda, no-new-row configs bitwise = 0.8.13; contract §1.6;
  `experiments/2026-11-22_ptp1b_base/RESULTS.md`).
- **Module 0.8.13 (2026-11-22, swapped into `build/molink/` 09:45, user "可以 换"; default-path `tests/molink` 185 passed; build `experiments/2026-11-22_geombias/build_v2`; 0.8.10 = `experiments/2026-11-22_q6_csr/build_v5`):**
  geomBiasKernel pow fast path for exponents 0 / 1 / 2 (40 -> 16 us) and a staged Steinhardt CSR fill (42 -> 31 us); bitwise
  equal to 0.8.12; RTX 5090 complex workload median 500 -> 463 us/step. Since this morning (0.8.8 + dense readout,
  ~1440 us/step average) the complex workload is ~490 us/step average (463 median + 28 readout).

- **Module 0.8.12 (2026-11-22, built `experiments/2026-11-22_hyd_path/build_v5`, not swapped; `build/molink/` = 0.8.10):**
  pathKernel one warp per path CV (bitwise); optimal-rotation quaternion by QCP with Jacobi fallback for near-degenerate
  lowest pairs and the w' != w rotation term (user J1; rounding-level vs 0.8.10: energies 2e-16, forces 6e-16 relative;
  eigenvector within 1.6e-13 of eigh in a CPU check); hydration split tried and dropped (user H1). RTX 5090 complex
  workload: msdKernel 42.8 -> 15.8, pathKernel 12.6 -> 3.1 us, median 533 -> 500 us/step.

- **Boundary readout (2026-11-22, `docs/design_readout.md` O1, user RO1-RO3 "可以"):** large Steinhardt blocks evaluate
  only pairs with taper t < 1 in the value-only (no_grad) readout; same value to float64 summation order (<= 2.7e-16 rel).
  DHFR complex workload (RTX 5090): one readout 225 -> 18 ms, amortized 361 -> 28 us/step; tests and PLUMED Steinhardt /
  LOCAL_Q comparisons (183) pass. Only Steinhardt changed (hydration / coordination readouts measured < 0.5 ms).
  `experiments/2026-11-22_readout/RESULTS.md`.

- **Module 0.8.10 (2026-11-22, swapped into `build/molink/` 04:31, user "可以"; default-path `tests/molink` 185 passed; build `experiments/2026-11-22_q6_csr/build_v5`):** Steinhardt force / centre
  kernels: 2 centres per warp + fused Y_lm loop; bitwise equal to 0.8.8; complex workload 634 -> 535 us/step (RTX 5090),
  stForceKernel 170 -> 96 us, stCentreKernel 69 -> 43 us.
- **Module 0.8.9 (2026-11-22, in `build/molink/` 04:04-04:31, user "可以"; default-path `tests/molink` 185 passed on fulda):** Steinhardt list mode walks a per-centre CSR built
  each step from the neighbor list instead of scanning the 0.8.3 centre x neighbour bit mask (ncu 11-20: latency-bound).
  Bitwise equal to 0.8.8 (DHFR q6 over 7023 water O, 4 frames, energies and forces); Steinhardt tests 12/16/11 passed;
  complex workload (31 CVs, neighbor lists, RTX 5090) 1082 -> 634 us/step median, q6 745 -> ~299 us. Build
  `experiments/2026-11-22_q6_csr/build_v2` (contains 0.8.8's S2/S6 too); 0.8.7 backup in `experiments/2026-11-22_q6_csr/build_molink_0.8.7_backup/`.
  Also 11-20 evening: R2 (runner / worker on `molink.runtime`) implemented, see `docs/plan_r5_runtime_switch.md`.

- **1120 planning record (2026-11-20):** [Project TODO list](../TODOLIST.md) records the PTP1B candidate application,
  complex-CV scaling benchmarks, CVGraph/shared-feature execution and six extension directions, with rationale,
  implementation routes and acceptance criteria. These are pending tasks; this record adds no implementation or simulation result.

- **Paper synchronization (2026-11-20):** `paper/manuscript.md` and SI now incorporate native module 0.8.7,
  the four new methods on both backends, Job neighbor-list keys, corrected group reconstruction/direct references,
  and the SERT OPES record (one 1 ns timing run/configuration, shared-table bias parity, H/L 50 ns trajectories).
  Figure 4 is embedded; references = 25, main figures = 4, SI figures = 1, SI tables = 16.
  SERT free-energy differences and the new methods' long analytical sampling remain unresolved/unperformed as
  stated in the manuscript. Historical timing versions are retained. `paper/Spilopelia_manuscript_and_si.md`
  is the derived reading copy; three canonical Word files are regenerated with `paper/export_docx.py`.
  This synchronization uses archived records and offline plotting only.

- **Native module (2026-11-18):** source and `build/molink/` = `ost_geom_bias` **0.8.7** (PBMetaD combiner, swapped
  16:25; default-path `tests/molink` 171 passed with the np- build; 0.8.6 = PLUMED group chaining (11-15) backed up in
  `experiments/2026-11-18_pbmetad_molink/build_molink_0.8.6_backup/`). The four new path-B methods run on both legs.
  Earlier: source and `build/molink/` = `ost_geom_bias` 0.8.5 (Steinhardt forces once per pair + LOCAL list; swapped
  2026-11-14 19:36, default-path `tests/molink` 127 passed, 21 skipped (fulda); 0.8.4 backup in
  `experiments/2026-11-14_local_q/build_molink_0.8.4_backup/`). Before: 0.8.4 (A6 step 2 local_q4 / local_q6; swapped 18:42,
  default-path 127 passed, 18 skipped; 0.8.3 backup in `experiments/2026-11-14_local_q/build_molink_0.8.3_backup/`).
  Before: 0.8.3 (A6 Steinhardt q4 / q6 + neighbour-list mode;
  swapped 2026-11-13 23:52, default-path `tests/molink` 117 passed, 17 skipped (fulda); 0.8.1 backup in
  `experiments/2026-11-13_steinhardt/build_molink_0.8.1_backup/`). Before: 0.8.1 (A4; swapped 14:57, 101 passed, 8 skipped).
- **Implemented native families:** distance / angle / torsion / position, group COM / CENTER, COMBINE,
  coordination / contacts, ALPHARMSD / ANTIBETARMSD (DRMSD / OPTIMAL / SIMPLE; the latter two added in 0.8.1 with
  correctness + RTX 5090 timing), RMSD OPTIMAL / SIMPLE (including distinct weights),
  gyrate, hydration, PATHMSD s / z, q4 / q6 and local_q4 / local_q6 (the explicitly defined weighted aggregates).
  Static bias, MetaD / OPES tables and eABF 1D / 2D use the common runtime.
  Availability of a CV in an assembler does not certify every CV × method × walker combination.
- **Neighbour integration:** MOLINK build `np-20261110T155946` exposes the OpenMM neighbour-pair interface;
  hydration is the verified consumer. It preserves all-pairs values/forces bitwise on tested cases.
  `hydration_neighbor_list` defaults to false in the low-level PathAMolink / PathBMolink constructors;
  `api.Job` exposes `run.hydration_neighbor_list` and `run.steinhardt_neighbor_list` since 11-15,
  defaults both off, records them in `run.json`, and rejects them on the TorchForce backend. The old TorchForce screening proposal remains on hold.
- **Latest recorded tests:** 0.8.5 + the neighbour-capable build: `tests/molink` **148 passed**;
  0.8.5 + the old default build: **127 passed, 21 skipped** (neighbour tests). Torch backend **77 passed** and
  PLUMED Steinhardt references **5 passed** are separate records. The broader runtime regression **166 passed** on
  11-07 is an earlier result, not a full-runtime test count for 0.8.5. The earlier targeted `stl0` failure and later
  complete-suite pass remain to be reconciled; see the 11-14 handover and local_q report.
- **Execution:** shared pair/MSD/group primitives, fixed-order force gather, and PATHMSD s/z frame reuse are
  implemented. Order-parameter forces use pair-once 64-bit fixed-point accumulation in 0.8.5. Native CUDA Graph replay
  and a general CV-graph compiler remain unimplemented experiments/designs.
- **Application/paper history:** on 11-13 the user authorised the framework with the application unselected.
  SERT OPES was subsequently run on 11-16/17 and is included in the 11-20 manuscript synchronization above.
  The following dated paragraphs record the earlier writing stage. This supersedes the earlier interpretation of the 11-10 message.
  Start from `paper/manuscript.md` and `paper/author_notes.md`; the user retains final authorship decisions.
  No application-specific result or simulation is assumed by the framework.
  On 11-15, the user authorised further writing: the expanded draft includes 0.8.5 evidence, Figures 1–3,
  Figure S1, and `paper/supporting_information.md`. Section 3.6 / Figure 4 await application selection.
  The user then fixed the manuscript set at **three Markdown files and three DOCX files**: main text and SI are
  editable Markdown sources; `paper/manuscript_and_si.md` is their derived combined reading copy. The two canonical
  separate Word exports retain their existing names; `Spilopelia_Manuscript_and_SI.docx` provides the combined Word.
  `python paper/export_docx.py` reuses the ABFE_IBS general converter;
  `--check` verifies exact sources, combined text, Word content and embedded current figures against the export record.
  The paper distinguishes state recovery from trajectory identity (DHFR/PME restart is not bitwise in the recorded
  diagnostic) and excludes the two unmatched whole-protein PLUMED group cases from matched performance comparisons.

### Work order as written 2026-11-14 / 15

1. Develop the manuscript framework in `paper/`, choose the application, and consolidate release/paper
   evidence: module/base-build versions, commands, timing definitions and relevant regression scope. The latest changes are still in the working tree;
   preserve existing commit drafts and the user's commit workflow.
2. Native CV extensions A4 (secondary OPTIMAL / SIMPLE, 0.8.1) and A6 (q4 / q6 0.8.2-0.8.3, local_q4 / local_q6 0.8.4,
   pair-once forces + LOCAL list 0.8.5) are done (correctness + RTX 5090 timing); `build/molink/` = 0.8.5.
3. A6 closed 2026-11-14 (user: "可以了 就这样。。。 暂时不用查性能 往下推"); performance hook in item 5.
4. Targeted closure: MOLINK vs plumed driver directly for gyrate / group points / secondary structure (**done 2026-11-15**,
   incl. the wide DHFR groups after the chaining fix; Steinhardt: forces pass, but the module's internal Q is only ~1e-12
   relative vs PLUMED (TorchForce leg 1e-14), energies 2-4x above the double floor, cause not found;
   `experiments/2026-11-15_molink_plumed_more/RESULTS.md`); independent RMSD/PATHMSD driver force checks (**done 2026-11-14**: MOLINK 0.8.5 vs plumed driver directly,
   E 9.1e-11 / F <= 6.6e-6 once both sides use the float32 positions the module sees; `experiments/2026-11-14_molink_plumed_rmsd/RESULTS.md`),
   api.Job neighbour-list keys (**implemented 2026-11-15**, user N1 = (a): `run.hydration_neighbor_list` / `steinhardt_neighbor_list`, MOLINK only,
   in run.json, not in the identity; `docs/design_api_neighbor_list.md`). **Regression 2026-11-15** (`experiments/2026-11-15_regression/RESULTS.md`):
   tests/molink 150 passed (np- build) / 128 passed + 22 skipped (default ldr), tests/torch_backend 78, tests/api 23, CPU plumed_driver 7, group/gyrate timings (**done 2026-11-14**; multi-group angle / torsion / COMBINE 2026-11-15: MOLINK +0.008-0.015 ms/step vs PLUMED-16 +0.15-0.17; RTX 5090: MOLINK +0.004-0.031 ms/step vs TorchForce +0.26, PLUMED-16 +0.14-0.19;
   PLUMED disagrees on the two whole-protein groups, cause not checked; `experiments/2026-11-14_molink_group_timing/RESULTS.md`), and the
   API neighbour-option gap as required by the chosen delivery scope. Use existing PLUMED builds only.
5. **Fixed 2026-11-15 (user "A")**: the §1 group PBC rule (atoms unwrapped relative to the group's first atom) silently
   broke molecules wider than half a box (DHFR whole-protein gyrate / 600-atom COM distance vs PLUMED). Groups and gyrate
   are now made whole by PLUMED's chaining on all legs (numpy, TorchForce `CVSet`, MOLINK 0.8.6 = `build_v9`); the three
   legs agree with openmm-plumed at the DHFR crd structure; new wide-chain tests. `build/molink/` still 0.8.5 (its
   groupKernel uses the old rule). `experiments/2026-11-14_molink_group_timing/RESULTS.md`.
5b. **Hook (dig here later; user 2026-11-14 "暂时不用查性能 往下推 … 给这个留一个挂钩 说这里可以挖")**: Steinhardt at large N is still
   costly (0.8.5, local_q6 over all 7023 water O: +1.45 ms/step on the 5090, 10x the base step; not profiled). Starting
   points: `experiments/2026-11-14_local_q/RESULTS.md` section "可挖".
6. Conditional optimisation: measure RMSD OPTIMAL and neighbour-conversion costs, then choose sharing/fusion or
   Graph work. Native Graph experiments must include changing parameters/tables, atom reordering and restart.
7. PIV / eRMSD / SPRINT / fields / ML stay on the long-term Atlas; model inference waits for the agreed interface.

These are documentation priorities, not new authorisation to launch compute, rebuild dependencies or change runtime semantics.

## Where we are (dated evidence ledger)

Correctness results are on 181 (2080 Ti). First performance numbers: 2026-10-28, RTX 5090 (Phase 0 row below).

| Phase (§10) | Status | Evidence |
|---|---|---|
| 0: versions, path A, `plumed driver`, native numerics | ✅ done | `experiments/2026-10-15_phase0_pathA/RESULTS.md` |
| 0: G0 (mandatory gate for path B) | ✅ passed | `experiments/2026-10-15_G0/RESULTS.md` |
| 0: performance ledger | **first end-to-end ledger 2026-10-28 on RTX 5090 (fulda), mixed**: ala2 / DHFR 23.6k / Src 56.6k; base 0.073 / 0.141 / 0.223 ms/step; native CustomCVForce +0.01–0.02 ms; **path A (graphs on) +0.32 ms/step on all three systems, nearly independent of CV work** (alpharmsd 154–271 segments +0.32–0.34, coordination 900 pairs +0.29); path B 2 CVs +0.62; graphs off ~+1.2; OPTIMAL RMSD over all CA +1.4. nsys (DHFR): of the +365 us/step under nsys, ~140 us is GPU work (182 extra tiny torch kernels/step + 13 full-array D2D copies) and ~225 us is GPU idle behind 3 cuCtxSynchronize/step that appear only with TorchForce (the openmm-torch CUDA plugin imports it). A trivial TorchForce costs +0.161 ms/step (plugin floor); our phi/psi graph adds the other ~0.16 ms (185 kernels per force call, 75 % in the autograd backward). Kernel trim in backends/torch (same values; full matrix 237 passed): phi/psi 185 -> 101 kernels, path A phi/psi +0.321 -> +0.246 ms/step, path B +0.619 -> +0.484 (DHFR) | `experiments/2026-10-28_perf_ledger/RESULTS.md` |
| performance repair S0 (design `docs/archive/design_performance_repair_2026-11-01.md`), 2026-11-01, 181 only, no timing | candidates (cvset POSITION batch / uncut pair; rmsd equal-weight squaring) pass value / graphs on-off / replay-new-input / mixed-vs-double / no scalar readback in a real TorchForce on DHFR; kernels per call RMSD 1099→212, PATHMSD-3 1120→234, POSITION 186→44, coord 70→55. 3 test failures were test bugs (fixed in `test_hotpaths.py`); `test_rmsd::test_rigid_motion`: known limitation, NOT fixed (contract §1.2) — after grad calls, a plain call outside no_grad on the equal-weight RMSD/PATHMSD branch returns requires_grad=True (graph executor optimization; repro scripts in the experiment dir); no force error found on the tested inputs and runtime paths; per user decision 2026-11-01 the test evaluates under no_grad and `test_alternating_grad_modes` was added (test_rmsd 7 passed). S0 correctness blocker closed; target-card timing not done; adoption of the candidates not approved. Non-target re-measure on RTX 5080 (yayoi37, DHFR, current code): base 0.182, trivial TorchForce +0.148, path A phi/psi +0.237, path B +0.461, RMSD +0.481, alpharmsd +0.304, coord +0.224, native +0.01–0.02 ms/step (location/counter-example only) | `experiments/2026-11-01_perf_S0/RESULTS.md` |
| hydration CV (`kind: hydration`, 2026-11-01; request from session abfe-ibs-66 for HSP90-25 OPES) | N = Σ_i [1 − Π_j (1 − S(r_ij))], compact quintic window (contract §1.4, `docs/cv_hydration.md`); unit tests pass (torch_backend 47); 3600 stored HSP90 frames vs hard count: corr 0.992, mean dev +0.12 (window 0.325/0.375); in the production 53k System on 181: graphs on = off, readout = numpy reference, path A +1.03 / path B +1.07 ms/step on 2080 Ti (base 0.647; unoptimized, 4.1e5 pairs). api OPES smoke left to the requester | `experiments/2026-11-01_hydration_cv/RESULTS.md` |
| 2D OPES hydration × Asn41 chi1 (2026-11-02; request from session abfe-ibs-8c) | chi1 enters as d(N, CG) (mixed periodic tables refused, N3 unchanged); stored frames: −75° 0.315 ± 0.011 nm vs −170° 0.379 ± 0.006, no overlap; api smoke on 181 (4000 + resume to 6000 steps) passes, ~2.6 ms/step on 2080 Ti; Sidecar update wait grows with kernels on the 211 × 111 grid (0.011 → 0.050 s at 11 kernels) | `experiments/2026-11-02_hydration_chi1_opes/RESULTS.md` |
| strict Sidecar wait (2026-11-02; user: "本来侧边车 理论上不应该耽误时间啊") | instrumented (`OM_ES_TIMING=1`, off by default) ala2 2D OPES, 211 × 111 table, strict, 60 updates, 181 (GPU shared with another window's job): per update ~130 ms exposed at ~43 kernels (prepare = OPES full-table rebuild 92, JSON encode 24, IPC + decode 5, MD commit 13; step(1) slack 1.2), growing linearly with kernels. **Fix:** OPES table evaluated only in each kernel's cutoff box (deterministic, kernel-order sums): 55 kernels 67.7 → 1.2 ms offline, table = old within 3.6e-15 kJ/mol, `tests/opes` 15 passed. Not fixed: JSON encode (24 ms in the run vs 7 ms offline, cause unknown), MD commit 13 ms; strict + D1 leaves only one step of slack, so the rest stays on the critical path. **Re-measured in a real run (same smoke, GPU free): at a median of 43.5 kernels wait 117.5 → 40.2 ms, prepare 91.7 → 9.0 ms (no longer grows with kernels); total wait 8.00 → 2.69 s over 60 updates.** Left: JSON encode 25, commit 13, prepare 9, decode 5.5 ms; every stage ~3x slower in the run than offline, cause unknown | `experiments/2026-11-02_perf_sidecar/RESULTS.md` |
| TorchForce fixed cost: source location (2026-11-02, read-only, no run) | openmm-torch v1.5.1 (= the installed conda-forge build, recipe git_rev v1.5.1, no patches; master unchanged for TorchForce): every force call does `cuCtxSynchronize` at `CudaTorchKernels.cpp:153, 176, 184` and an unconditional `energyTensor.item<double>()` at `:280` (= the 3 cuCtxSynchronize + 1 stream sync + 1 D2H per step in the 10-28 nsys); cause: OpenMM uses its own CUDA context (`cuCtxCreate_v2`), PyTorch the primary one, and the plugin orders them with full-device syncs. Patched build P (`.item()` only with includeEnergy, no sync after addForces; built in the experiment dir, loaded via OPENMM_PLUGIN_DIR, env untouched), 181 2080 Ti DHFR: trajectories I = U = P bitwise after 2000 steps; trivial TorchForce +0.279 (installed) / +0.281 (own unpatched build) → +0.268 ms/step, i.e. only ~5 % of the floor; the rest (syncs :153/:176, context switch, graph launch, copies) not split. **Handover to MOLINK not settled**: the user's "告诉对面问题。。。叫对面修他自己的 然后我们这边干别的" (2026-11-02) was read by Claude as "MOLINK takes the TorchForce floor"; MOLINK reads it as possibly "MOLINK fixes its own performance" and is asking the user. Same root cause as their two-context Kokkos bridge; their primary-context shim is untested with TorchForce; openmm-ES does not continue this line either way | `experiments/2026-11-02_torchforce_floor/RESULTS.md` |
| trajectory output `run.trajectory` (2026-11-02; request from abfe-ibs-64; user: "1 你先做了  1 优先级极高") | DCD frames at boundaries (reuse the readout State), `{every_steps (multiple of segment_steps), atoms (fixed list, default all), file}`; resume cuts back to the checkpoint like colvar; layout change → `<stem>_from<step>.dcd`. `tests/api` 22 passed (new `test_trajectory.py`: grid, MDTraj read, d1 vs colvar 3e-8 nm, resume and crash-resume byte-equal, layout change, box, validation); `tests/restart`+`tests/sidecar` 9 passed; GPU smoke ala2 2D OPES with resume: 7 frames, MDTraj phi/psi vs colvar ≤ 2.9e-6 rad. Not supported: per-frame atom sets (e.g. waters within 0.8 nm) | `experiments/2026-11-02_trajectory/RESULTS.md` |
| parity baseline for a second force backend (MOLINKForce; molink request item 4, user 2026-11-02 "对的  我们慢慢新增") | DHFR path A phi/psi umbrella (ledger case), 20 fixed frames, 2 global-parameter sets: numpy reference, float64 readout, TorchForce CUDA mixed and double energies/forces of the bias group; noise mixed vs double: E 2.3e-3 kJ/mol, F 0.045 kJ/mol/nm (rel ~5e-6). New files only, no src change. MOLINK leg itself not started: MOLINKForce global parameters done on their side (molink-ab 2026-11-02, their `experiments/2026-11-02_molink_globals/RESULTS.md`, not checked here); CV form decided on the molink side (relayed by molink-ab 2026-11-02, user's words there, not seen in this session: "cv 应该丢给 openmm-ES 因为 molink 是 各种乱七八糟 玩意儿的  基础底座"): CVs are written by openmm-ES as abi.h C-ABI modules (.so); globals through a runtime-filled read-only host buffer "globals" (their MERGE_KOKKOS_PLAN.md §3.8). Waiting for MOLINK's generic manifest-driven C-ABI loader (their current C-ABI backend is hard-wired to Tool S buffers; design not written yet); path B tables later. **Compute core written (2026-11-02, `experiments/2026-11-02_molink_abi_torsion/`)**: standalone CUDA torsion-umbrella .so (no torch/OpenMM deps, globals by value); parity on the baseline: energy 2.24e-3 / forces 0.044 vs TorchForce double (TorchForce's own mixed-vs-double 2.27e-3 / 0.045), 2 float ulps vs TorchForce mixed; abi.h layer written as well (user "abi.h 外层 写一些"; provisional buffer names / manifest keys until MOLINK's loader): ctypes smoke equal to the core bitwise, 10 error paths as expected, a captured graph keeps capture-time globals; in-OpenMM run not done. Plan §13 ("no own CUDA plugin for the simplest geometric CVs") vs the MOLINK leg — user 2026-11-02: "我们先做 试验。。。 当然 可以这么加。。。": add it as an experiment; §13 itself not rewritten | `experiments/2026-11-02_molink_parity_baseline/RESULTS.md` |
| phi/psi module aligned with MOLINK's generic loader `abi.module` (2026-11-03; user: "可以 对面停了"; interface molink `docs/ABI_MODULE_LOADER_DESIGN.md` §2.3/§2.4/§3) | new abi layer 0.2.0 in a new dir (the 11-02 .so that molink dlopens is untouched; core compiled from the 11-02 dir): atoms from `config.torsions`, range-checked at create against `n_atoms`, globals from the runtime's top-level list (2 n_cv), `molink_abi_module: 1` checked, `per_particle` must be empty, `cv_values` optional; create-failure reason exported as molink's optional `molink_module_create_error()` (convention fixed on the molink side 2026-11-03, user there: "加一个嘛"; abi.h has no channel for it) and as `ost_torsion_create_error()`; re-run with molink build ldr-20261103T162122: the loader's exception carries the module's reason. ctypes smoke (181, 2080 Ti): bitwise equal to the 11-02 core on all 40 calls, same parity numbers as 11-02, 17 error paths with the expected message, captured graph keeps capture-time globals. **First in-OpenMM run** (Python, molink's SWIG `molinkforce`, CUDA mixed and double, setParameter P0→P1): E/F vs TorchForce double 2.24e-3 kJ/mol / 0.0443 kJ/mol/nm (TorchForce's own mixed vs double 2.27e-3 / 0.045), bitwise equal to the ctypes run, zero force outside the CV atoms. Not done: per-step timing, graphs inside OpenMM, same-process TorchForce comparison, trajectories | `experiments/2026-11-03_molink_abi_align/RESULTS.md` |
| TorchForce vs MOLINKForce, same run, RTX 5090 (fulda), 2026-11-04 (user: "molink 版本 和 torch 版本 快多少") | openmm-ES's own script (`compare.py`, method of the 10-28 ledger), DHFR mixed, 10 shuffled rounds × 2000 steps: phi/psi umbrella overhead TorchForce path A +0.2457 [+0.2456, +0.2458] ms/step, MOLINKForce (module 0.2.0) +0.0038 [+0.0035, +0.0039] (~65×; whole step 0.387 → 0.145 ms, 446 → 1188 ns/day), native CustomCVForce +0.0159, empty TorchForce +0.1617; same bias checked (|dE| 2e-4 kJ/mol at the start). Reproduces molink's report within ~0.001 ms. **With openmm-plumed in the same runs** (portable build, PLUMED threads 1 / 8): PlumedForce +0.170 / +0.153 ms, i.e. PLUMED beats TorchForce path A on this simple CV and MOLINK beats PLUMED ~45–50×. One system, phi/psi only | `experiments/2026-11-04_molink_vs_torch_5090/RESULTS.md` |
| MOLINK path-B table commit slower than TorchForce (2026-11-05 evening; handover "待查"; user: "先看看  这个  网格 问题 我们先把 各种 性能问题 修一修") | not an algorithm problem: of 21.8 ms per commit (101x101 periodic, 160k coefficients, 181 host wall time) 10.6 ms was `[float(x) for x in coeffs]` and 4.6 ms SWIG's per-item list -> std::vector; spline coefficients 4.7, upload 0.55. Fix in `runtime/molink_force.py` (`_table_array`: pass a contiguous float64 ndarray, OpenMM's numpy typemap): 21.8 -> 5.8 ms (TorchForce 6.0), values read back bitwise equal; `tests/molink` 19 passed. Left: spline coefficients 4.5 ms; strict Sidecar JSON round trip of the table (offline 101x101 encode 5.8 + decode 3.5 ms) | `experiments/2026-11-05_molink_table_commit/RESULTS.md` |
| Sidecar tables as binary frames (2026-11-05 evening; user: "然后 可以试试") | RESULT.parameters / READY.target 1-D float tables travel as raw float64 ZeroMQ frames after the JSON frame (`transport/protocol.py`, protocol.md §1 Framing; decode gives the identical Python lists; single-frame JSON still decodes; esc.v2 unchanged); `PlumedGrid.table_values` uses `.tolist()`. Offline 211x111: encode + decode 18.8 -> 1.25 ms. `tests/protocol` 15 passed; sidecar/metad/opes/eabf/string/molink/api 146 passed. Real strict run (181, ala2 2D OPES 211x111, same script as 11-02): wait per update 40.2 -> 10.3 ms (encode 24.9 -> 4.2, decode 5.5 -> 0.7, prepare 9.0 -> 4.8), total wait 2.69 -> 1.55 s / 60 updates. Left: MD commit (`PathBMetaD.set_values`) 11.5 ms, not split | `experiments/2026-11-05_sidecar_binary_tables/RESULTS.md` |
| strict MD commit split (2026-11-05 evening; user: "修") | of ~10 ms per commit (ala2, 211x111 periodic table, PathBMetaD) 8.5 ms is `CustomCVForce.updateParametersInContext`, same size as OpenMM `SplineFitter::create2DSpline` alone (9.5 ms; ~0.4 us/node, linear in nodes) -> inferred to be OpenMM recomputing the spline, out of our reach on the TorchForce path; list conversions 1.3 ms (ndarray would save < 0.5 ms, not changed); log appends 0.01 ms. On MOLINK the same coefficients are computed by us (could be made faster; not done) | `experiments/2026-11-05_md_commit/RESULTS.md` |
| MOLINK 2D spline coefficients faster, bitwise = OpenMM (2026-11-05 evening; user: "修一修") | `ost_spline2d_mt` in `backends/molink/ost_spline_host.cpp`: OpenMM 8.5.2 create2DSpline's code (source from GitHub tag) with axis-only quantities prefactored once per axis, -O3 -ffp-contract=off; 390 comparisons (78 random tables incl. non-uniform axes and exact zeros x 5 thread counts) bitwise equal (uint64) to OpenMM; single thread ~2.1x faster (101x101 5.38 -> 2.59 ms, 211x111 12.3 -> 5.65 ms); threads help little, default 1 (`OM_ES_SPLINE_THREADS`). MOLINK table commit (DHFR 101x101) 5.78 -> 3.83 ms (TorchForce 5.82). `tests/molink` 19 passed | `experiments/2026-11-05_spline_mt/RESULTS.md` |
| strict WT-MetaD end-to-end profile (2026-11-05 evening; user: "准备  搞 medad 性能 先看看代码提前优化一波") | DHFR 2D phi/psi 101x101, strict, 181: per update (500 steps) readout ~2 + wait 4.9 + commit 5.7 ms (MOLINK; TorchForce similar) ~12-13 ms; checkpoint (every 20 segments) 1.85 s on NFS, 1.3 s of it two os.path.exists after removing old checkpoints -> `SegmentRunner._checkpoint` uses its own listdir (0.62 s / checkpoint in the rerun; restart+api 23 passed). Not changed: readout on CPU (1 ulp differs), Sidecar metad (0.35 ms offline). Open: async checkpoint writing (needs a decision). fulda script `run_fulda_e2e.sh` ready | `experiments/2026-11-05_metad_profile/RESULTS.md` |
| **MetaD on RTX 5090 (fulda), 2026-11-06** (user: "fulda 上跑完了。。。 你有什么要测试的跑一波") | DHFR 23.6k atoms, 2D WT-MetaD phi/psi 101x101, pace 500, strict + Sidecar, mixed, 100k steps, one run each. Steady state (no checkpoints): **MOLINK 0.159 ms/step = 1084 ns/day (base 1220, -12.6 %)**, TorchForce 0.640 = 270 ns/day (MOLINK 4.0x faster whole-step). Per-step force overhead path B: MOLINK +0.0074, TorchForce +0.4826, native +0.0163 ms. Table commit MOLINK 1.30 / TorchForce 2.17 ms. Checkpoint every 20 segments costs ~1 s each on NFS -> MOLINK 650 ns/day (-40 %): async checkpoint (docs/design_async_checkpoint.md) pays off | `experiments/2026-11-05_metad_profile/RESULTS.md`, `experiments/2026-11-04_molink_vs_torch_5090/RESULTS.md` |
| **CVGraph first version (2026-11-20; TODOLIST 1120-06, design `docs/design_cvgraph.md`, user CG1-CG5 "可以")** | Plan report (`om_sampling.cvgraph`, host-side request vs unique counts). S6 nested combine on both legs + module 0.8.8 (layered chain rule; non-nested configs bitwise = 0.8.7) + PLUMED input; checked against `plumed driver` (ala2, 3 levels). S1 one MOLINKForce per job (static terms in the table's module; `run.cv_sharing`; identity records `molink_merged_force` only when merged, resumes follow the identity, contradictions refused). `tests/molink/test_molink_cvgraph.py` 12 passed on fulda (5090, 0.8.8); complex DHFR workload smoke (31 CVs) merged layout + resume. S2 / S4 not done (small measured duplication, user to decide). ala2 PME api.Job runs are not reproducible even uninterrupted (step 0 after minimisation). `build/molink/` still 0.8.7 | `experiments/2026-11-20_cvgraph/RESULTS.md` |
| **MOLINK leg for PBMetaD: native combiner, module 0.8.7 (2026-11-18, 181 2080 Ti)** (design `docs/design_pbmetad_molink.md`, user PM1-PM4 "可以") | `pb_*` families in ost_geom_bias 0.8.7 (one packed runtime table, N <= 64, bmin-shifted log-sum-exp + softmax force in geomBiasKernel), `PathBPBMolink`, api.Job accepts molink + pbmetad. `tests/molink/test_molink_pbmetad.py` 17 passed: combiner vs PathBPBMetaD within 3x its mixed-vs-double noise (N=2 periodic / non-periodic, N=4 mixed, ties, 800 kT), strict crash-resume bitwise, 10 create errors; `tests/molink` + `tests/pbmetad` 182 passed; ala2 api.Job smoke incl. resume. **`build/molink/` = 0.8.7 since 16:25** (user "可以"; 0.8.6 backup in the experiment dir), default-path `tests/molink` 171 passed. No 5090 timing | `experiments/2026-11-18_pbmetad_molink/RESULTS.md` |
| **MOLINK leg for OPES_EXPLORE / VES / OPES_EXPANDED (2026-11-18, 181 2080 Ti)** (user: "没 大gpu 可以给你 用 你就简单对拍 一下就行了  之后有时间给你跑超长测试  主要是整体先施工好") | PathBMolink now hosts the three single-table kinds through PathBMetaD's shared spec code (`_init_table_spec` / `_clamp_limits`; VES keeps its no-stop rule); api.Job no longer refuses them; pbmetad still refused (no native combiner). `tests/molink/test_molink_new_tables.py` 4 passed: DoubleWell2D strict MD crash-resume bitwise per kind, final table vs TorchForce leg within 3x its mixed-vs-double noise (E <= 6.2e-6, F <= 5.0e-5); regression of the refactor 55 passed; ala2 api.Job smoke (molink, incl. resume) for all three. No 5090 timing, no V4 | `experiments/2026-11-18_molink_new_tables/RESULTS.md` |
| **OPES_EXPANDED (umbrella line) first version (2026-11-18)** (user: "是的" to "照 VES 的做法……审一遍、拟定决策，然后开工吗？"; design `docs/design_opes_expanded.md`, EX1-EX6 drafted by Claude + §7) | kind / method `opes_expanded` on PathBMetaD (TorchForce leg, MOLINK refused): ECV_UMBRELLAS_LINE embedded (ADD_P0, BARRIER, SPACING, full-period dedupe), observation phase with all-zero tables, DeltaF / rct updates. EX-V1 vs `plumed driver` (1D, periodic + P0 + BARRIER, 2D + P0, obs = 1): DeltaF / rct / V / dV/ds bitwise or <= 4e-15; 4 negative controls. EX-V2 nodes 3e-13, O(h^4); EX-V3 strict == lag-1 bitwise, crash-resume bitwise (inside / after observation), outside-grid stop; ala2 CUDA smoke | contract §5.1e, `experiments/2026-11-18_opes_expanded/RESULTS.md`, `tests/opes_expanded` |
| **VES_LINEAR_EXPANSION first version (2026-11-18)** (user: "你看看 如果设计不合理 拟定 给你handoff了"; design `docs/design_ves.md`, V1-V6 drafted by Claude + §7 review) | kind / method `ves` on PathBMetaD (TorchForce leg, MOLINK refused): Legendre / Fourier bases, OPT_AVERAGED_SGD, uniform / well-tempered target, 1-3 CVs, no stop outside the basis interval (as PLUMED). VE-V1 vs `plumed driver` (5 cases incl. 2D WT): coefficients / aux / gradient / Hessian / bias bitwise except Fourier+WT (<= 1.5e-13); 5 negative controls. VE-V2 nodes 6e-14, O(h^4) interior; VE-V3 strict == lag-1 bitwise, crash-resume bitwise, outside run completes; ala2 CUDA smoke | contract §5.1d, `experiments/2026-11-18_ves/RESULTS.md`, `tests/ves` |
| **OPES_METAD_EXPLORE first version (2026-11-18)** (design `docs/design_opes_explore.md`, OE1-OE5; implemented by another session, finished here: user "OPES_METAD_EXPLORE 做了一半") | kind / method `opes_explore` on PathBMetaD (TorchForce leg; MOLINK refused explicitly), fixed SIGMA (user sigma x sqrt(gamma)), unweighted kernels, KDE norm = counter, prefactor gamma - 1. OE-V1 vs `plumed driver` OPES_METAD_EXPLORE <= 8.9e-15, OE-V2/V3 bitwise; `tests/opes_explore` 14 passed on 181 with plumed4dev; ala2 CUDA smoke via api.Job | contract §5.1c, `experiments/2026-11-18_opes_explore/RESULTS.md`, `tests/opes_explore` |
| **PBMetaD first version (2026-11-18)** (user: "开始继续大补代码。。。。 我给你写好了设计写了一半"; design `docs/design_pbmetad.md`, PB1-PB5) | kind `pbmetad`, Sidecar method `pbmetad`, `PathBPBMetaD` (N 1-D tables + PLUMED's bmin-shifted log-sum-exp in a CustomCVForce), TorchForce leg only, one walker. PB-V1 vs `plumed driver` PBMETAD: heights / V_pb / dV/ds within 1e-15..5e-13 (5 cases incl. 4 mixed-periodicity CVs). Found: PLUMED PBMETAD does not stretch its kernel (PBMetaD.cpp:306-307), unlike METAD; ported accordingly. PB-V2 combiner E 7e-15 / F 1.4e-8 (Reference); PB-V3 strict == local lag-1 bitwise, crash-resume bitwise, outside-grid stop; ala2 CUDA smoke via api.Job | `experiments/2026-11-18_pbmetad/RESULTS.md`, contract §5.1b, `tests/pbmetad` |
| **SERT 2D OPES, same card, 1 ns per leg (2026-11-16/17, RTX 5090)** (user: "借来一个 跑 opes", "公平起见 … 一人都要 1ns", "加一个 正常 md 运行速度") | OuterUS's SERT + amitriptyline bound state (111,510 atoms, NPT), OPES_METAD on Leu434 d(N,CG) x ligand hydration (33,781 water O x 21 ligand atoms), start H. Median block ms/step: plain MD 0.515 (335 ns/day); **MOLINK + neighbour list 0.679 (254 ns/day, +0.164)**; TorchForce 1.278 (135, +0.763); openmm-plumed 16 threads (new all-modules build) 96.2 (1.8 ns/day, 142x MOLINK). One run each, speed only (1 ns OPES not converged); PLUMED chunks overlapping another window's jobs dropped | `experiments/2026-11-16_sert_opes/RESULTS.md`, `experiments/2026-11-16_plumed_all/RESULTS.md` |
| **MetaD vs openmm-plumed on RTX 5090 (2026-11-06)** (user: "看看 fulda 上对比我们的和openmm-plumed 性能差别") | real WT-MetaD inside PLUMED with the same parameters (202 hills / 100k steps): PLUMED MetaD 555 (1 thread) / 577 (8 threads) ns/day, per-step overhead +0.164-0.170 ms; MOLINK MetaD 1084 ns/day (~1.9x PLUMED; bias overhead ~0.018 vs ~0.165 ms/step); TorchForce MetaD 270. Our rows from the 01:44 run (the 02:12 ones overlapped a 181 regression on NFS, discarded) | `experiments/2026-11-05_metad_profile/RESULTS.md` |
| **MOLINK M3: alpharmsd / antibetarmsd, type drmsd (2026-11-07 evening)** (user: "继续往下做") | `ost_geom_bias` 0.3.0 cv_kind 8: one block per segment (alpha chaining / antibeta strand translation, strands cutoff segments skipped as PLUMED), sums and force gather shared with the pair CVs, no atomics; optimal / simple refused by name. 181: parity vs TorchForce double (DHFR, 55 + 561 + 561 segments) E 1.8e-4 / F 3.7e-4 within bounds, readout 3e-14, bitwise repeats; tests/molink 34 passed. **RTX 5090, DHFR, per-step overhead: ALPHARMSD MOLINK +0.049 ms (TorchForce +0.311, PLUMED 16 threads +0.224, 1 thread +0.952); ANTIBETARMSD 11,628 segments +0.139 (TorchForce +1.949, PLUMED 16 threads +0.446)**. build/molink/ rebuilt with it at 18:42 (user "可以"; tests/molink 34 passed on it) | `experiments/2026-11-07_molink_coordination/RESULTS.md` |
| **MOLINK M3 R1: rmsd (2026-11-08)** (user: "可以" for the plan, docs/design_molink_leg.md §3.1; "对的" to start R1) | `ost_geom_bias` 0.4.0 cv_kind 9 = PLUMED RMSD optimal / simple: one block per RMSD CV (block scan for the chaining, fixed-tree reductions), 4x4 cyclic Jacobi in double by one thread (QCP rejected: no eigenvectors for the forces / the w' != w perturbation; GPU-Q-J = the same Jacobi, its one-thread-per-pair layout kept for R3), no atomics. 181: parity vs TorchForce double (DHFR, 475 heavy atoms; w' != w; simple) E 2.9e-6 / F 1.3e-5 within 3x its mixed-vs-double noise; chaining across cell faces; Jacobi edge cases (180 deg, identical, collinear, planar) vs numpy SVD <= 1.4e-17; bitwise repeats and resume; tests/molink 47 passed on build_v1. **build/molink/ replaced by 0.4.0 at 19:40 (user "好"; tests/molink 47 passed on it, 0.3.0 backup in the experiment dir); **RTX 5090 (2026-11-08, 10 rounds): OPTIMAL RMSD 159 CA MOLINK +0.040 ms/step (TorchForce +0.474, PLUMED 1-16 threads +0.149-0.169); 1268 heavy atoms MOLINK +0.077 (TorchForce +0.954, PLUMED +0.167-0.177)**; pathmsd (R2) and SS optimal / simple (R3) not done. **gyrate (module 0.4.1, same evening; user "gyrate 做")**: a kind-9 MSD entry (reference 0, SIMPLE, weights 1 or masses, new msd_whole 2 = unwrap against the first atom, the project's group rule); DHFR parity E 1.1e-6 / F 3.1e-7, split mass-weighted cluster within bounds; tests/molink 49 passed + the obsolete gyrate-refusal test rewritten (6 passed); build/molink/ swapped to 0.4.1 at 22:04 (user "跑"; tests/molink 50 passed on it), no 5090 timing | `experiments/2026-11-08_molink_rmsd/RESULTS.md` |
| **WT-MetaD on a heavy CV, RTX 5090 (2026-11-07)** (user: "好的我们继续吧" -> "跑") | DHFR, 1D WT-MetaD on coordination 1e5 pairs, strict + Sidecar, checkpoint every 20 segments async, 100k steps, 3 rotated rounds. Loop: **MOLINK 0.1660 ms/step = 1041 ns/day (base 1220)**, PLUMED MetaD 16 threads 0.421 = 410, TorchForce 0.532 = 325, PLUMED 1 thread 1.477 = 117 -> MOLINK 2.5x PLUMED-16, 8.9x PLUMED-1, 3.2x TorchForce; bias overhead 0.024 vs 0.279 ms/step (PLUMED-16). PLUMED's COORDINATION stretches its switch (slightly different CV) | `experiments/2026-11-07_metad_coordination/RESULTS.md` |
| **MOLINK M3: coordination / contacts (2026-11-07)** (user: "可以试试") | `ost_geom_bias` 0.3.0: cv_kind 7 pair sums (contract §1.1), 4 kernels + memset, no atomics (bitwise reproducible); also fixed an M1-era 19.6 KB per-thread stack that cost ~1.2 GB VRAM per MOLINK Context (181: 1396 -> 160 MiB/Context, OpenMM alone 158). Correctness on 181: parity vs TorchForce double within 3x its mixed-vs-double noise, 20/20 bitwise repeats, path B table parity, SegmentRunner resume bitwise; tests/molink 31 passed. **RTX 5090, DHFR, per-step overhead (v3): coordination 1e5 pairs MOLINK +0.019 ms (native CustomCVForce +0.021, TorchForce path A +0.384, PLUMED 16 threads +0.280, 1 thread +1.51); 4e5 pairs +0.063 (native +0.054, TorchForce +0.839, PLUMED 16 threads +0.764)**. build/molink/ rebuilt to 0.3.0 at 17:49 (user "换"; tests/molink 31 passed on it, 160 MiB/Context; 0.2.0 backup in the experiment dir) | `experiments/2026-11-07_molink_coordination/RESULTS.md` |
| **MetaD end-to-end repeated x5 on RTX 5090 (2026-11-07)** (user: "继续做性能测试" -> "跑") | DHFR phi/psi strict + Sidecar, checkpoint_every 20 async, 100k steps; 5 rotated rounds. Loop (md_timing, incl. Sidecar waits, commits, background checkpoints): **MOLINK 0.1573 [0.1569, 0.1577] ms/step = 1098 ns/day**, PLUMED MetaD 8 threads 0.2986 = 579, TorchForce 0.6305 = 274, base 1220 -> MOLINK 1.90x PLUMED, spread < 0.6 %. Whole job.run (0.2 ns): MOLINK median 840 ns/day; fixed cost ~4.5 s normally, 3 of 10 runs +8-13 s before the loop starts (r1 and r2, not only the first run; cause not located; per-stage timing over 16 more runs (`prestart_timing.py`, 20k steps) did not reproduce it, still unknown) | `experiments/2026-11-05_metad_profile/RESULTS.md` (last section), `runs/20261107_rep/summary.json` |
| **Background checkpoint writing (2026-11-06)** (user: C1 "默认开允许管", C2 compact state.json, C3 nobody else running) | `SegmentRunner(async_checkpoint)`, `run.async_checkpoint`; default on, also for several walkers (user 2026-11-06 "后台写就行"; the regression found that a killed walker's newest background write may be lost, which could break the common resume point: fixed by joining the previous write before CHECKPOINT(c); a failed multi-walker run may now resume one checkpoint earlier). New tests V1-V4 incl. kill -9 mid-write: 4 passed; regression 165 + fix rerun 42 passed. V5 on 5090 (DHFR MetaD, checkpoint every 20 segments, 100k steps): MOLINK sync 31-33 s -> async 22.9 s (no-checkpoint reference 22.3 s); TorchForce 77.9 -> 70.1 s. **Full regression on the final code (2026-11-07, 181: restart api sidecar metad protocol opes eabf string molink): 166 passed, 0 failed, 13 min** (`tests/_out/2026-11-07_full_regress.log`) | `docs/design_async_checkpoint.md`, `experiments/2026-11-05_metad_profile/RESULTS.md` |
| 1: Torch CV/Bias library + path A runtime | ✅ done | `experiments/2026-10-15_phase1/RESULTS.md`, contract §1–§3 |
| 2: Sidecar + ZeroMQ | ✅ done (opus review: 1 P0 + 4 P1 fixed) | `experiments/2026-10-16_phase2/RESULTS.md`, contract §4, protocol |
| 3: WT-MetaD (path B) + multiple walkers | ✅ done (correctness): single- and multiple-walker strict/async WT-MetaD (opus reviews: single walker 1 P0 + 1 P1, multiple walkers 4 P1, all fixed with tests); backpressure (D4, 2026-10-18) done, tested on 180; the two PLUMED replay tests re-run on 181 on 2026-10-19 and pass (`experiments/2026-10-19_nonperiodic_tables/RESULTS.md`, Regression) | `experiments/2026-10-16_phase3/RESULTS.md`, `experiments/2026-10-17_phase3_backpressure/RESULTS.md`, contract §5–§6, protocol (esc.v2, §5, §7) |
| 4 | started: fixed-pair coordination/contacts/contact-map components, input subset and small examples (CPU correctness); **path B non-periodic tables (2026-10-19, user decisions N1–N4): MetaD on non-periodic CVs incl. PLUMED INTERVAL, outside-grid stop, verified vs PLUMED, Reference and CUDA**; RMSD/PATHMSD CVs (2026-10-19); **OPES_METAD (2026-10-20, P1–P4: fixed σ, one walker, path B table; O-V1–O-V4 + GPU smoke)**; **gyrate / position / alpharmsd / antibetarmsd (2026-10-25, `docs/cv_gyrate_position_secondary.md`: numpy/TorchScript/frozen/FD done on yayoi; `plumed driver` comparison prepared, needs 181)**; ML-CV and GPU/performance acceptance remain open | `experiments/2026-10-18_phase4_initial/RESULTS.md`, `docs/phase4_initial.md`, `experiments/2026-10-19_nonperiodic_tables/RESULTS.md`, `docs/design_nonperiodic_tables.md`, `experiments/2026-10-19_rmsd_path/RESULTS.md`, `experiments/2026-10-20_opes/RESULTS.md`, `experiments/2026-10-20_opes_fes/RESULTS.md`, `experiments/2026-10-25_cv_gyrate_position_secondary/RESULTS.md`, contract §5.1 |
| 4.5 / 5 | not started | — |
| PLUMED comparison (user 2026-10-30; conflicts with plan §12/§13 "no openmm-plumed", plan not changed yet) | openmm-plumed master (v2.0, a `CustomCPPForceImpl`, no GPU kernel) built from source against openmm_dev 8.5.2 + plumed4dev into the experiment dir, not installed (env untouched); ala2 smoke on 181: PLUMED RESTRAINT == native CustomCVForce (|dE| ≤ 5.3e-5 kJ/mol, rel dF ≤ 2e-5); one-shot 2080 Ti timing +0.59 ms/step (smoke only). **DHFR on 2080 Ti (5 rounds, PLUMED 1 thread, path A graphs on):** PLUMED floor ~+1.0 ms/step vs path A ~+0.5; coordination 1e5 pairs PLUMED +6.5 vs path A +0.77, ALPHARMSD +5.0 vs +0.57; **OPTIMAL RMSD path A slower (+2.87 vs +1.08)**; native CustomCVForce fastest wherever expressible. PLUMED COORDINATION stretches the switch by default (explains its value gap exactly). PLUMED 8 threads: floor ~+0.8, coord 1e5 +2.48, ALPHARMSD +1.79, RMSD +0.87 (path A still ~3x faster on coord/alpha, 3.3x slower on RMSD). **yayoi29 (RTX 3090 + 5950X, portable PLUMED build, 2026-10-31) reverses this: PLUMED floor ~0.20 ms < path A ~0.33; with ≥8 PLUMED threads path A is slower on every CV (at 4 threads path A still wins on 1e5-pair coordination, 0.59 vs 0.72; corrected 2026-11-01); path A wins only vs 1-thread PLUMED on ALPHARMSD and 1e5-pair coordination.** Cause of the 181 vs yayoi29 PLUMED gap (5x) not isolated. **RTX 5090 (fulda, 2026-11-07, 10 rounds, PLUMED 1/4/8/16 threads):** PLUMED floor +0.14–0.17 < path A floor +0.24 ms; path A wins only vs few PLUMED threads (1 thread: ALPHARMSD 0.31 vs 0.97, coord 1e5 0.38 vs 1.57; 8 threads: coord 1e5 0.38 vs 0.49); at 16 threads path A is slower on every CV; OPTIMAL RMSD path A 0.47 vs PLUMED 0.15–0.17 at all thread counts; native coord 1e5 pairs only +0.021 -> path A cost is the TorchForce floor, not CV work (MOLINK heavy CVs = M3, not measured). Static harmonic bias only, no MetaD | `experiments/2026-10-30_openmm_plumed/RESULTS.md` |

**Decisions (design doc §0.1.1).**
- **D1:** hill timing = PLUMED.
- **D2:** several walkers share one Sidecar; ZeroMQ replaces MPI.
- **D3:** the Sidecar state lives in the MD checkpoint, and the Sidecar work dir is on `/dev/shm`.
- `plumed benchmark` is not a performance baseline.
- Cross-node walkers (`tcp://`) are deferred until there is a machine for them (181/183 later).
- **D4 (2026-10-17):** backpressure = the MD blocks at its checkpoints, nothing is dropped; async one walker: Sidecar at most K = 1 checkpoints behind; async + Sidecar gone → stop at the next checkpoint (protocol §5).

## What the code can do (`src/om_sampling`)

**Declaring CVs and biases** (`spec/`, YAML or dicts):
- CVs: distance, angle, torsion, COM / geometric centres (also across molecules), COMBINE;
  coordination and weighted explicit contacts, with contact-map scalar components (`cv.contact_map`);
  RMSD (optimal / simple, weights, PLUMED PDB references) and PATHMSD s / z (`cv.path_cv`);
  gyrate (PLUMED GYRATION RADIUS, unit or mass weights) and position x/y/z (`cv.position_cv`, atom or group);
  alpharmsd / antibetarmsd (PLUMED semantics, residues against the OpenMM Topology, drmsd/optimal/simple,
  RATIONAL switch; `docs/cv_gyrate_position_secondary.md`, contract §1.3).
- Static biases: harmonic, upper / lower walls, umbrella window grids, time-dependent restraints (`update_schedule`).
- MetaD: `kind: metad` (PLUMED METAD + `GRID_*`; periodic or non-periodic CVs, optional 1D `interval` = PLUMED INTERVAL).
- eABF: `kind: eabf` + Sidecar method `eabf` (subsampled eABF + CZAR, one CV, one walker; `PathBEABF` adds the
  dummy pair; contract §5.2).
- OPES: `kind: opes_metad` + Sidecar method `opes` (PLUMED OPES_METAD, fixed SIGMA, one walker; the MD gets V on a user
  grid through the same `PathBMetaD` table; contract §5.1).
- `spec.parse_plumed` / `load_plumed`: strict single-line subset for basic geometric CVs, COMBINE and static biases;
  unsupported actions/keywords fail with line numbers. Supported syntax and pair cutoff definition: `docs/phase4_initial.md`.
  Since 2026-10-25 also GYRATION, POSITION, ALPHARMSD / ANTIBETARMSD and MOLINFO (ignored; `docs/cv_gyrate_position_secondary.md`).

**Path A** (`PathABias`): one TorchForce for all CVs and static biases. κ and at are global parameters; CUDA Graphs
work.

**Path B MetaD / OPES** (`PathBMetaD`): a CustomCVForce over one TorchForce per CV, with a table (periodic or
non-periodic, clamped) that the Sidecar fills (method `metad` or `opes`).

**Runners** (`runtime/openmm_torchforce.py`):
- `SegmentRunner`: segments on a fixed grid; CV readout; versioned commits; checkpoint/resume (bitwise).
- `SidecarRunner`: the same, with the targets coming from the Sidecar.
  - strict / async modes.
  - MetaD commits one step after the boundary (D1).
  - A resume or extension is bitwise equal to the uninterrupted run (strict).
- **Run identity (v1 tooling, 2026-10-27, decisions T7/T8/T10 of `docs/design_v1_tool.md`):** a fresh start writes
  `identity.json` (per-CV kind/atoms/pbc/parameters/units with resolved atoms and reference arrays, per-bias
  kind/cvs/parameters/schedule, segment grid, update_stride, walkers, runner kind, mode, platform + precision); every
  resume compares it field by field and refuses with a named diff on any semantic change (platform/precision change
  refuses unless `allow_platform_change=True`; outputs predating identity.json need `allow_legacy_resume=True`).
  Contract §3.

**Unified entry** (`runtime/api.py`, v1 tooling 2026-10-27, decisions T1–T6/T9): `api.Job.from_config(config,
system=…, outdir=…, platform=…, seed=…)` wires by bias kind (metad/opes → `PathBMetaD` + SidecarRunner, eabf →
`PathBEABF`, static → path A, none → readout-only), one LangevinMiddle integrator from `run:`, seeds derived per
walker (`seed + k`, `seed + 1000000 + k`), optional fresh-start minimization, fail-closed `run:` keys and unvalidated
bias combinations (e.g. metad + eabf) refused; `sidecar.walkers > 1` makes `job.run()` the multi-walker launcher.
System loaders: `system: {loader: amber|ala2|analytic}` or `system_loader: "module:function"` (ala2 data found via
openmmtools, overridable — no absolute paths). `<outdir>/run.json` records versions / platform / derived seeds /
code version (`__version__` + `OM_ES_CODE_VERSION`) at fresh start and on every resume. The four runtime examples
run through it (`analytic_models` stays a native-mirror smoke); `examples/user_system/` is the loader skeleton.

**Sidecar** (`sidecar/`, protocol `esc.v2`):
- A separate process with a method lane and an analysis lane.
- Methods: `schedule`, `metad`, `opes` (one walker), `eabf` (one walker), `probe` (tests only).
- Its state travels in `CHECKPOINT_DONE` into the MD's `state.json`.
- Its logs are written in `/dev/shm` and mirrored to `<outdir>/sidecar/`.

**Multiple walkers** (`sidecar/multi.py`, `runtime/multiwalker.py`):
- `sidecar: {walkers: N}`; the walkers are separate MD processes started by the launcher.
- strict = PLUMED WALKERS_MPI rounds (identical hills vs `plumed driver --multi`).
- A walker crash or a Sidecar crash, followed by a rerun of the same command, is bitwise equal to the uninterrupted
  run.

**Offline checks** (`diagnostics/`):
- `plumed_driver.py`: CV / bias / force comparison on frames; METAD replay of a CV series, one walker or WALKERS_MPI;
  OPES_METAD replay (`opes_replay`: KERNELS, components, final STATE).
- `native_mirror.py`: the native OpenMM version of a config (mixed-precision noise, T_native).

**Examples** (`examples/`, no user TorchScript), smoke-tested only:
- `harmonic_distance/run.py`, `sidecar_restart/run.py`: self-contained two-particle Reference examples with clean
  checkpoint extension; evidence in `experiments/2026-10-18_phase4_initial/RESULTS.md`.
- `analytic_models/run.py`: harmonic and double-well Cartesian models with exact x-marginal FES exports;
  reusable models in `src/om_sampling/models/`. No ensemble/rate acceptance claimed.
- `ala2_phi_psi/umbrella.py` + `configs/ala2_umbrella.yaml`: 2 windows.
- `wtmetad_single_walker/wtmetad.py` + `configs/ala2_wtmetad.yaml`:
  - one walker: 20 000 → 20 250 → 30 000 steps;
  - `--walkers 3`: 5000 → 8000 steps.

**How to run:** `PYTHONPATH=src` (the package is not installed). Test commands and durations are in the project-root
`CLAUDE.md`.

## Detailed method records and historical follow-ups

Use the current work order above for priority. The following dated records preserve method-specific decisions and evidence.

Done since 2026-10-19, for reference (details in the RESULTS files):
- path B non-periodic tables (N1–N4) and V6 (WT-MetaD FES = exact within statistics, 2026-10-19);
- RMSD / PATHMSD CVs (2026-10-19; freeze strips `.detach()`, contract §1.2);
- OPES_METAD per `docs/design_opes.md` P1–P4 (2026-10-20): O-V1 vs `plumed driver` (7 parameter sets, merge
  decisions identical), O-V2 table vs direct sum (stated difference, contract §5.1), O-V3 runner (strict and resume
  bitwise), O-V4 FES on 183 (RMSE 0.028 kJ/mol, rms z 0.81; the table difference ≤ 0.016 kJ/mol at FES level),
  ala2 GPU smoke.

Open:
0. **V1 tooling package (design `docs/design_v1_tool.md`, 2026-10-25): implemented 2026-10-27, CPU parts
   (T1–T11 as recommended, user: "先把代码写 + 交付报告，之后我去审代码").** Unified entry `runtime/api.py`
   (`api.Job`, T1–T6), full resume identity check (`identity.json`, named diffs, T7/T8) + run provenance
   (`run.json`, T9), legacy-output gate (T10), pytest group markers + `tests/run_matrix.sh` + `docs/VALIDATION.md`
   (T11), the four runtime examples rewritten on the api + `examples/user_system/` (T5). CPU acceptance
   (`tests/api`: V-T1 tamper matrix incl. sidecar mode/walkers/update_stride and platform/legacy gates, V-T4
   provenance contents, V-T2 CPU share: system_loader multi-walker via the launcher, ala2 loader smoke, MetaD via
   api on the analytic double well) passed on yayoi 2026-10-27. **Open in this package: review by the user; on 181
   — A1/A2 (PLUMED driver + GPU of the 2026-10-25 CV batch), the ala2 smokes of V-T2/V-T3 (`--walkers 3`), and the
   plumed/gpu/crash groups via `tests/run_matrix.sh`; report `docs/archive/DELIVERY_2026-10-27_v1_tool.md`.**
   **2026-10-28 181 / fulda run (`experiments/2026-10-28_v1_validation/RESULTS.md`):** plumed group 45 passed,
   gpu+crash (on fulda, RTX 5090 — first sm_120 run) 44 passed + the 2 plumed-dependent ones re-run on 181 passed;
   3-walker ala2 WT-MetaD smoke passed. **Not passed:** A1-a the PLUMED input writer references bare `px`/`pg` in the
   bias line (no comparison ran); A1-b ALPHARMSD default run differs from ours by 1.7e-3 (defaults confirmed equal in
   the PLUMED source; cause unknown); A2 periodic synthetic protein on CUDA: bias force rel 3.8e-3 off (non-periodic
   and ala2 fine; antibetarmsd is not invariant to per-atom box wrapping — suspected, not confirmed); ala2 umbrella
   example does not pass `topology` to `Job.from_config`; two tests lack the `plumed` mark. **All fixed the same day on 181** (A1 now passes: values <= 1e-14, forces 9.3e-13; A2 root cause = CUDA wraps TorchForce input per OpenMM molecule and the synthetic protein had no bonds - bonded chains give rel dF 7.8e-12; umbrella smoke passes). Antibeta strand translation: tried aligning with PLUMED (only with STRANDS_CUTOFF > 0) - breaks inter-chain pairs on CUDA (A2 rel dF 3.4e-3); reverted to always-translate, user decision 2026-10-28 ("还是改回去是对的 但是要写明白原因啊"), reasons in contract §1.3.
1. **Restrained string + minimal orchestrator** (design §7.4, §7.6 P2): `docs/design_string.md`, S1–S6 decided
   2026-10-20; started 2026-10-21 ("可以往下做"). Step 1 done: numerical core + S-V1
   (`experiments/2026-10-21_string/RESULTS.md`; finding: linear-interpolation reparametrization leaves a first-order
   (∇U)⊥ in steep curved parts, confirmed; saddles / barrier second order). Steps 2–3 done: metric readout, `multi.py` per-walker
   targets / every-sample hook, method `string`; S-V4 (strict == in-process reference bitwise, walker and Sidecar crash
   resume bitwise) passes. **S-V2 run 2026-10-22 (181, 16 images × 150 iterations, user-confirmed parameters):** the
   string converges to the W_κ MEP (max normal offset 0.0047 nm vs 0.050 nm for the U-MEP; plateau from iteration ≈ 75,
   later than planned); profile = trapezoid of exact ∇W_κ within SE (barrier 22.90 ± 0.46 vs 23.17); the small path
   offsets looked significant with the block SE (rms z ≈ 2.9), but **T1 offline (2026-10-22)**: the mean force at the
   logged centres shows no bias (rms z 1.15 over 32 components) and the offsets fit the force noise propagated through
   the soft normal modes (interior χ² 11.2 / 14; the block SE is ≈ 2× too small)
   (`experiments/2026-10-21_string/RESULTS.md` S-V2 and T1). Handover: `docs/archive/handover/HANDOVER_2026-10-22.md`.
   **Todo (user plan 2026-10-22, in this order; keep the current algorithm until the S-V2 offset is explained):**
   - **T1. Locate the S-V2 offset: separate sampling from the string update.** Freeze 4 representative centres and
     measure the mean force directly against the quadrature value; first bounded budget: 4 independent seeds per
     centre, 20 ps each. Next step by outcome (one factor at a time):
     - mean force at fixed centres also biased → check time step, equilibration, averaging window;
     - fixed centres consistent, only the moving string is off → check drift from sampling noise passing through the
       nonlinear reparametrization;
     - offset direction differs between seeds → first check finite sampling and not-yet-relaxed slow modes.
     The user's offline checks on the existing logs (centre hand-over consistent between iterations; metric − I/12 ≈
     1e-17; with a fixed normal projection and the ends excluded the interior offset still has rms z ≈ 2.5; the reference
     already uses the same N, h and linear reparametrization; ≈ a dozen effective independent samples on the plateau)
     are recorded here as given.
     **Offline version done 2026-10-22** (RESULTS T1): no mean-force bias; offsets consistent with sampling noise
     through the soft modes (third row). Independent-seed confirmation (frozen centres or string replicas) not run.
     Claude's notes (pending the user's decision): (a) the existing `string.jsonl` already allows a zero-cost version of
     this check: per iteration and image, measured κ(z − ⟨θ⟩) vs the exact ∇W_κ(z) by quadrature at that same z,
     averaged over the plateau (≈ 225 ps of samples per image); (b) size the frozen-centre runs from the measured SE:
     the offset δ ≈ 0.002–0.005 nm corresponds to a ⟨θ⟩ shift of only (H⊥/κ)·δ, and 4 × 20 ps may not resolve it.
   - **T2. S-V3 (`experiments/2026-10-21_string/SV3_PLAN.md`, to be revised): make the reference exact first, then run
     the wrong-metric negative control as a real MD run.** The code's r is the 3D distance while the reference uses the
     2D cylindrical radius: compute the reference by quadrature on the actual 3D model, including the restrained mean
     force and the restrained mean metric. Then compare actual runs with the correct and the wrong metric (needs a
     metric option in `StringMethod`, default unchanged). Judge mainly by path position (the two references differ by
     ≈ 0.064 nm, the barriers by only ≈ 0.1 kJ/mol). Target: metric-weighted mean force tangential to the path ([M06]).
     **Done 2026-10-22** (RESULTS "S-V3"): exact 3D reference, `fixed_metric` option + test; runs on 181 (readout metric
     300 iterations, wrong metric 150): each string converges to its own metric's MFEP (rms 0.0011 / 0.0027 nm) and is
     10–20× farther from the other (references 0.064 nm apart, barriers 0.1 kJ/mol apart). Open: offsets 0.0025–0.0036
     nm at images 12–13 judged only by the (too small) block SE; T1-style propagated SE not run for S-V3. The two runs
     share seeds (`sv3_case.setup`), so they are not independent replicas; independent replicas (T1 too) need a seed
     option.
     Claude's note: keep the stiff z confinement (kz 60000) as well; with kz 60 the particle reaches the axis
     (ρ → 0) with non-negligible probability at r ≈ 0.3 nm, where φ is undefined and ⟨1/ρ²⟩ diverges.
   - **T3. S-V5 GPU engineering check (independent of T1/T2):** 4 ala2 images, short runs; forces and metric with CUDA
     Graphs on/off, per-image centre dispatch, periodic unwrap, checkpoint + resume in a new process; then a 16-image
     deployment. These checks prove neither path convergence nor a performance gain.
     **First smoke 2026-10-22** (`experiments/2026-10-22_string_ala2/RESULTS.md`): 4 images on CUDA run end to end,
     centre dispatch correct, metric readout CUDA = CPU = finite differences; h must come from the minimized structure
     (the raw crd is fully extended, M 2× smaller). **All four checks done 2026-10-22**: forces graphs on = off
     bitwise; branch-cut crossing handled; resume in a new process bitwise equal (with DeterministicForces; the
     start-up minimizer is not reproducible on CUDA); 16 images on one 2080 Ti run (6 GB, GPU 49 % busy).
2. **ABF family (design §7.3; user 2026-10-20: yes):** start with ②-a subsampled eABF / CZAR on path B with an
   extended variable (the λ pair construction from smoke 3). Proposal `docs/design_abf.md` (2026-10-20); the user
   decided A1–A6 as proposed; **implemented 2026-10-20 (correctness): A-V1 estimators, A-V2 forces, A-V3 runner
   bitwise, A-V5 ala2 GPU smoke** (`experiments/2026-10-20_eabf/RESULTS.md`, contract §5.2). A-V4 done (183, 32 × 48 ns,
   `experiments/2026-10-20_eabf_fes/RESULTS.md`): CZAR FES = exact within statistics (RMSE 0.020 kJ/mol, rms z 0.50,
   resolution 0.11 kJ/mol); naive ABF deviates up to 4.8 kJ/mol, shown to be the finite-κ smoothing (= A_λ within SE).
   **2D done 2026-11-03 (correctness)**: `docs/design_abf_2d.md` (B1–B6 as proposed; user "跑起来", "好的 继续开工"): two CVs, PLUMED N-D grids, bias table = least-squares (Poisson) potential of the ABF bias field (only its conservative part acts on λ, B2); B-V1–B-V5 pass, the 1D run bitwise unchanged (`experiments/2026-11-03_eabf_2d/RESULTS.md`, contract §5.2). **B-V6 run 2026-11-04 (181, 32 × 8 ns, MullerBrown2D, grid 0.05 nm): CZAR does NOT match the exact F** (gradient RMSE 37.9 kJ/mol/nm, rms z 30; FES RMSE 1.45 kJ/mol, rms z 12). Diagnosed in part: the grid is too coarse for this surface (narrowest well width 0.025 nm = half a bin); PLUMED's CZAR stencil alone, unbiased and with infinite sampling, is off by RMSE 13.9 kJ/mol/nm at this width; subtracting that limit bin by bin leaves RMSE 2.67, rms z 9.9 (bins where the ABF bias is active, so the limit is only approximate). Remaining part not attributed; 2D CZAR **not validated** (`experiments/2026-11-04_eabf_2d_fes/RESULTS.md`). Next step (user's call): smoother test surface / extend / finer grid. **v2 (2026-11-04, 181, 38 × 8 ns, smooth curved double well, wells 1.8–3 bins wide; `experiments/2026-11-04_eabf_2d_fes_v2/RESULTS.md`): CZAR gradient vs exact rms z 1.29 (1.13 vs the stencil's own limit), i.e. consistent near the SE level; FES RMSE 0.065 kJ/mol on the low-U core and 0.29 over the region (max 1.1 at high U), rms z 2.4–2.6 — not within SE; not the stencil discretisation and not the sparse bins; cause first not found; **re-integrated with one common mask (bins with >= 5 samples in every replica, N chosen after trying 1 and 5): FES RMSE 0.089 kJ/mol, rms z 1.13 over all 410 nodes, within statistical error. The deviation came from per-replica integration masks and bins with 1-4 samples, not from the estimator.** Fixed in the offline helper `czar_fes_2d` (2026-11-04, user "是的"): a list of replicas is integrated over one common mask, min_count must be given; barrier +1 kJ/mol control rms z 5.2 vs 1.13. **2D eABF validated at gradient and FES level** (with that FES procedure). B-V5 GPU smoke also passes on fulda (RTX 5090, sm_120; 2026-11-04). Lesson: 38 replicas starting at once from NFS starved NFS (a 50 KB read took 4.9 s); stagger starts, write run output to local disk, no NFS polling during runs. Found: the local PLUMED has no DRR action (boost_serialization off), so design
   §7.3's PLUMED oracle is not available as built.
   **ML-CV (user 2026-10-20):** will come from another project and be connected later; no training here.
   Replica exchange (not in design §7) was proposed and not taken up.
3. **Small follow-ups, each the user's call:**
   - OPES: the bias estimate −V/(1−1/γ) deviates up to 1.0 kJ/mol at U ≈ 20–30 in O-V4 (saturation / ε / finite σ;
     not attributed); MetaD V6 has the analogous 0.56 kJ/mol (finite σ suspected). A BARRIER/σ series would attribute it.
   - OPES next scope (P2 deferred): several walkers, adaptive σ, EXPLORE.
   - Non-periodic tables: edge-cell accuracy (extend the MD table a few nodes beyond the grid).
4. **Phase 0 performance ledger** on a 4090/5090 (the 5090 node `fulda` is used only when the user says so, global
   rules §3; sm_120 untested, smoke first).
   - Measure: T_base / T_native / T_torchA / T_torchB, ms/step with graphs, nsys; sync points per step, D2H/H2D bytes
     per step, CV forward vs backward cost; RMSD Jacobi kernel count; pair CVs on CUDA Graphs.
   - The method is in §12. The card is the user's call.
5. **openmm-ml (ML potentials) + our biases** (user 2026-10-20: add to the todo; not started, untested). openmm_dev
   already has openmmml 1.6, mace-torch 0.3.16, NNPOps (read-only check). openmm-ml wraps the model as a TorchForce
   in the System (`openmmml/models/macepotential.py:52, :228`); our biases are Forces added to a given System, so
   `MLPotential(...).createSystem / createMixedSystem` + `PathABias` / `PathBMetaD` should work without code changes
   [inference]. To check first (smoke, plan before anything long):
   - an ML TorchForce and our TorchForces (CUDA Graphs) in one Context;
   - determinism: the strict bitwise resume relies on deterministic forces; an ML model on CUDA may not be, then the
     resume guarantee becomes statistical;
   - model weights available on 181 (e.g. MACE-OFF) — not checked; nothing is downloaded or installed by Claude;
   - the performance argument changes: with an ML potential the MD step dominates, the CV/bias share is small; the
     gain is no per-step CPU round trip and every bias method on ML potentials.
6. **Optional long GPU jobs** (each needs a reported plan first):
   - ala2 2D umbrella, 144 windows × 1 ns, with WHAM/MBAR (pymbar 4.2.0 is installed);
   - a longer ala2 WT-MetaD / OPES run, with its FES compared against the umbrella FES.
7. **Commits** (the user commits; drafts in `.commit_drafts/`, in this order): Phases 0–2, Phase 3, backpressure
   (`2026-10-18_0152`), non-periodic tables + V6 (`2026-10-19_1844`), RMSD (`2026-10-19_2051`; `tests/metad` re-run
   2026-10-20, 45 passed). No draft yet for OPES (user 2026-10-20: commits later).
8. **Deferred (user 2026-10-16):** walkers on several nodes (`tcp://`).
9. **TorchForce hydration screening remains on hold.** `docs/archive/design_neighbor_hydration.md` is the 11-02 proposal;
   it has not been implemented. The separately authorised MOLINK neighbour integration is complete for hydration
   (11-11, 0.7.0 onward), as recorded in the current snapshot; this does not reopen the old TorchForce proposal.
10. **MOLINK implementation:** M1, M2, pair/DRMSD, RMSD/gyrate, A1 hydration, A2 groups and A3 PATHMSD are complete
    within their recorded validation scope. Source is 0.8.0. See `docs/design_molink_leg.md` and the current snapshot
    rather than treating old M1/M2-era “timing not done” notes as current status.
11. **Atlas:** current adoption/status is in its §0 and §7. A4 done in source 0.8.1 (below). **A6 module 0.8.5 (2026-11-14, `build_v8`, correctness only)**: Steinhardt forces pair by pair (each pair once, 64-bit fixed-point integer atomics: order-free, bitwise reproducible, list == all) and LOCAL pairs on molink's list "stl<CV>"; vs 0.8.4 energies bitwise, forces <= 5.2e-8 relative; full `tests/molink` 148 passed (fulda); RTX 5090 all-pairs overhead 6-29 % lower than 0.8.4 (q6 2000 water O +0.149 -> +0.123, local_q6 2000 +0.264 -> +0.220, local_q6 all 7023 +1.96 -> +1.45 ms/step); the LOCAL list is slower at 500 / 2000 centres and 3 % faster at 7023, default stays all pairs; **`build/molink/` = 0.8.5** (2026-11-14 19:36). **A6 step 2 local_q4 / local_q6 (2026-11-14, correctness)**: design_steinhardt §6, user S2 = (c) (Q_loc = sum s'_ij Re<q~_i, q~_j> / sum s'_ij |q~_i||q~_j|); TorchForce leg + module 0.8.4 (`experiments/2026-11-13_steinhardt/build_v7`, cv_kind 13 with st_local); CPU 15, PLUMED parity 2 (<= 4e-11 forces), MOLINK 11 new tests; full `tests/molink` 145 passed, `tests/torch_backend` 77 passed (fulda); **`build/molink/` = 0.8.4** (2026-11-14 18:42, user "可以"; default path 127 passed, 18 skipped; 0.8.3 backup in `experiments/2026-11-14_local_q/build_molink_0.8.3_backup/`); RTX 5090 (DHFR, local_q6 over 500 / 2000 water O): MOLINK +0.075 / +0.264 ms/step vs TorchForce +1.75 / +36.9; `experiments/2026-11-14_local_q/RESULTS.md`. **A6 q4 / q6 (2026-11-13, correctness mostly done)**: **Update 2026-11-13 late (performance fix closed):** source 0.8.3 = `experiments/2026-11-13_steinhardt/build_v6/` (optional neighbour-list mode `steinhardt_neighbor_list`, list == all pairs bitwise; float prefilter; per-warp compaction with left-to-right per-centre / per-row sums; l-templated Y_lm, no local memory); fulda full `tests/molink` 134 passed; RTX 5090 all pairs q6 500 / 2000 water O and q4wp +0.045 / +0.149 / +0.080 ms/step (was +0.169 / +1.203 / +0.621); list mode is not faster on these cases, default stays all pairs; **`build/molink/` = 0.8.3** (2026-11-13 23:52, user "可以"; 0.8.1 backup `experiments/2026-11-13_steinhardt/build_molink_0.8.1_backup/`; default path on fulda 117 passed, 17 skipped = the two neighbour-list files). Earlier: contract §1.5, `docs/design_steinhardt.md` (user S1 = (b): coordination-weighted mean); TorchForce leg + module 0.8.2 (cv_kind 13); CPU 15, PLUMED parity 3 (<= 1.6e-10), MOLINK 16 tests pass; full `tests/molink` 124 passed, 1 intermittent failure (eABF 2D resume, 3/3 alone; cause not investigated); `build/molink/` still 0.8.1; RTX 5090 (all pairs, DHFR): q6 over 500 / 2000 water O MOLINK +0.169 / +1.203 ms/step vs TorchForce +1.409 / +32.71, q4 2000 water O x 1268 heavy atoms +0.621 vs +14.92; LOCAL_Q not done; `experiments/2026-11-13_steinhardt/RESULTS.md`. **A4 secondary OPTIMAL / SIMPLE done 2026-11-13 (correctness; user chose "A4 写代码")**: module 0.8.1 (`ss_type`; separate `ssRmsdKernel`, the DRMSD kernel unchanged); DHFR parity for drmsd / optimal / simple / mixed within 3x TorchForce's own mixed-vs-double noise, determinism; `tests/molink` 109 passed on 181; **`build/molink/` = 0.8.1** (2026-11-13 14:57, user "落盘"; default path 101 passed, 8 skipped); RTX 5090 (user "跑起来"): alpha optimal / simple MOLINK +0.076 / +0.036 ms/step vs TorchForce +0.485 / +0.294, PLUMED-16 +0.225 / +0.192; beta optimal (11,628 segments) +0.298 vs +1.491, PLUMED-16 +0.447; DRMSD controls unchanged from 11-07; `experiments/2026-11-13_molink_ss_rmsd/RESULTS.md`.
    Execution/update/Graph and release evidence are tracked separately; 194 entries remain candidates.

## Known caveats (details in the RESULTS files and the contract)

**Correctness facts.**
- **Cross-molecule CVs need the minimum image.** CUDA wraps whole molecules back into the box; the library applies the
  minimum image by default.
- **Restart only through `createCheckpoint` / `loadCheckpoint`.** A repeated `setPositions` with identical
  coordinates changes a DeterministicForces trajectory.
- **The native `CustomCVForce` is no double-precision reference.** In double precision it differs from PLUMED by up
  to 3.4e-7, so double comparisons go against PLUMED.
- **The ensemble test has little power against a missing r² Jacobian** (5.0σ at most).

**MetaD limits.**
- Periodic CVs need the grid [−π, π]; non-periodic CVs: the table argument is clamped to the grid (or interval), a
  readout outside the grid stops the run (`CVOutsideGridError`); no mixing of periodic and non-periodic CVs in one bias.
- Non-periodic tables: in the two cells at each grid edge the MD force is less accurate than PLUMED's (natural spline
  end, dV/ds error up to ~5 % of max |dV/ds| in V4); keep walls away from the edges (contract §5).
- One MetaD (or OPES) bias, 1–3 CVs.
- OPES: the MD force is the table spline of V; in unexplored regions it differs from PLUMED's force by up to the force
  scale (and PLUMED's force there is not −dV/ds either); in sampled regions ≤ 3 % of max |dV/ds| on the tested grid
  (contract §5.1).
- `pace` = `segment_steps × update_stride`.
- The MD force is OpenMM's table spline, not PLUMED's grid spline (difference quantified in contract §5).
- `state.json` grows with the hills and holds two tables (373 KB for a 101² grid and 60 hills); this will be expensive
  for 3D grids.

**Sidecar limits.**
- Backpressure (D4): async one walker waits at a checkpoint when the Sidecar is > K (default 1) checkpoints behind; a Sidecar gone for good stops an async run at the next checkpoint (rerun to resume). Analysis samples are never dropped.
- No local fallback.
- In strict mode the analysis lane gates checkpoints.
- A killed Sidecar leaves its `/dev/shm` work dir; a clean end removes it.

**Several walkers.**
- A walker crash stops the whole job; resume by rerunning the same command.
- async multi-walker runs are not bitwise reproducible after a crash or relaunch (every hill once, but the order may
  differ).
- Tested with up to 3 walkers on one node.

**NFS.** The MD checkpoint is written to NFS. Since esc.v2 the Sidecar no longer writes to NFS on a sync path (before
that: 1.4 s per small write on the loaded NFS).

**Reference/CPU platform.** TorchForce costs about 300 µs/step there: fine for analytic-model tests, not a
performance number.

**Resume on large PME systems (found 2026-11-13).** On DHFR (PME, mixed, with or without DeterministicForces) a
SegmentRunner run resumed from its checkpoint is not bitwise equal to the uninterrupted run, for the TorchForce leg as
well as MOLINK: rows agree up to the resume step and differ from the next row on (final |dpos| ~3e-6 with
DeterministicForces). Cause not investigated. The bitwise-resume evidence so far is ala2 / free particles
(`experiments/2026-11-13_molink_ss_rmsd/RESULTS.md`, `diag_resume.log`).

**OpenMM CUDA leaks a failed Context (found 2026-11-13).** A Context whose creation throws on the CUDA platform
keeps its CUDA context (~158 MiB each, plain OpenMM 8.5.2 too); dozens of create-error tests exhausted the GPU for later
tests. Create-error tests now build on the Reference platform (`experiments/2026-11-13_steinhardt/diag_leak*.log`).
Anything that retries failed Context creation on CUDA in one process will leak the same way.

**Not covered yet:**
- Native secondary OPTIMAL / SIMPLE, PARABETARMSD, POSITION SCALED_COMPONENTS, and additional GYRATION TYPE variants.
- Native CUDA Graph replay/update ablations; broader sparse-neighbour scaling and additional consumers beyond hydration.
- Separate target-card timings for native gyrate and groups; larger CV batches and broader native-system scaling.
- path B with CVs spanning molecules: one 2000-step GPU smoke only (2026-10-19);
- non-periodic MetaD with 2–3 CVs in a full run (grid level only);
- FES validation outside the recorded method/ensemble scope. Two-dimensional eABF/CZAR has a smooth analytic
  validation (`experiments/2026-11-04_eabf_2d_fes_v2/RESULTS.md`); its common-mask min_count=5 was selected post hoc.
  Async and multi-walker FES claims need their own evidence.
- NPT on path B;
- Native performance generalisation beyond the current DHFR workloads.
