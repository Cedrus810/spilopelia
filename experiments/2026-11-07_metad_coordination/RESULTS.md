# 重 CV 上的 WT-MetaD 端到端：coordination 1e5 对（fulda，RTX 5090，2026-11-07）

用户 2026-11-07："好的我们继续吧" → 计划表 → "跑"。出处：`docs/HANDOVER_2026-11-06.md` 下一步第 3 条（重 CV 上的 MetaD 对比），
`docs/design_molink_leg.md` M3（每个 CV 和 TorchForce、openmm-plumed 同卡计时）。

## 测的是什么

- 体系 / CV（`coord_case.py`）：DHFR 23,558 原子，coordination = 蛋白重原子 [0:316] × [316:632]（99,856 对），r0 0.6 nm，nn 6，无 cutoff
  （= `../2026-11-07_molink_coordination/` 的 coord316）。1D WT-MetaD：σ 10，高度 1.2 kJ/mol，pace 500，biasfactor 6，300 K，
  网格 [s0 − 400, s0 + 400] 800 格，s0 = 起始结构上的 s = 1168.7。
- 我们（`metad_coord_run.py`）：`api.Job`，strict + Sidecar `metad`，force_backend molink（模块 0.3.0）/ torch，CUDA mixed，段 = pace = 500，
  checkpoint 每 20 段、后台写（生产默认），100,000 步。
- PLUMED（`plumed_coord_e2e.py`，抄 `../2026-11-05_metad_profile/plumed_e2e.py`）：openmm-plumed 可移植构建，`COORDINATION ... R_0=0.6 NN=6` +
  同参数 `METAD`；base 与 PLUMED MetaD 两个 Context 同进程交替，各 10 × 10,000 步。**PLUMED 的 COORDINATION 默认拉伸开关函数，CV 和我们的
  略有不同**（10-30 已查明），所以只比性能，不比 hill 历史。
- `run_batch.sh`：3 轮，每轮 MOLINK / TorchForce / PLUMED 16 线程各一次、顺序轮换（M T P / T P M / P M T），最后一次 PLUMED 1 线程。
  18:01–18:12，开始时 fulda load 0.00、GPU 空；181 上同时没有任务。13 次全部 exit 0，跑完 fulda 无残留进程。冒烟：`smoke_181/`。
- 汇总 `analyze.py` → `run_fulda/summary.json`。量的定义同 `../2026-11-05_metad_profile/RESULTS.md` 末节：
  **循环** = 我们的 md_timing 第一个到最后一个段边界的墙钟 / 步数（含 Sidecar 等待、换表、后台 checkpoint）；PLUMED = step(500) 循环中位数
  （不含 checkpoint）。两者是同一种量。**整次** = run_s / 步数，只有我们有。

## 结果

| 循环 | ms/步，中位 [3 次最小, 最大] | ns/day（2 fs） | 比 base 多 |
|---|---|---|---|
| base（无 bias，PLUMED 进程里交替测） | 0.1417 [0.1416, 0.1417] | 1220 | — |
| **MOLINK MetaD** | **0.1660** [0.1660, 0.1677] | **1041** | **+0.024** |
| PLUMED MetaD 16 线程 | 0.4211 [0.4103, 0.4321] | 410 | +0.279 |
| TorchForce MetaD | 0.5315 [0.5312, 0.5318] | 325 | +0.390 |
| PLUMED MetaD 1 线程（1 次） | 1.4769 | 117 | +1.335 |

- **MOLINK 比 16 线程 PLUMED 快 2.5 倍（整步），比 1 线程 PLUMED 快 8.9 倍，比 TorchForce 快 3.2 倍**；bias 带来的每步开销 MOLINK 0.024 vs
  PLUMED 16 线程 0.279（约 12 倍）。MOLINK 的循环里含每 10,000 步一次的后台 checkpoint，PLUMED 的没有。
- 和 φ/ψ（`../2026-11-05_metad_profile/RESULTS.md`，MOLINK 1098、PLUMED 8 线程 579 ns/day）比：CV 从 2 个二面角换成 1e5 对，MOLINK 循环
  0.157 → 0.166 ms/步（−5 %），PLUMED 的开销则随 CV 变重明显上升。
- 整次运行（100,000 步 = 0.2 ns）：MOLINK run_s 37.6（批次第 1 个）、21.1、22.6 s，中位 0.226 ms/步 = 765 ns/day；TorchForce 59.7、58.6、58.6 s，
  295 ns/day。批次第 1 个偏慢又出现了一次（原因仍未定位，见 11-05 那份 RESULTS 末节）。
- 采样本身正常：我们每次 200 个 hill，PLUMED 每次 202 个 hill；CV 范围 863–1332，都在网格 [768.7, 1568.7] 内；Sidecar 等待每次 0.35–1.64 s（100,000 步合计）。

## 局限

一个体系、一个重 CV、1D；每种 3 次（PLUMED 1 线程 1 次）；PLUMED 的 CV 定义略有不同（开关函数拉伸）；没有 nsys。
