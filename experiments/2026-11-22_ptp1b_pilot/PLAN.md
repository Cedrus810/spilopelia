# 1120-05 试点计划（2026-11-22 晚，施工前，等用户定 Q1–Q5 并说"跑"）

依据：`TODOLIST.md` 1120-05（试点约 10–20 GPU-hours；closed / open 各至少 3 条种子；先比较 WPD 低维基线和加 PDFG 的候选；相同步数和相同 GPU-hours 分开报）；`docs/design_ptp1b_cv.md`（CV、两态盒子）；短试 `experiments/2026-11-22_ptp1b_opes_trial/RESULTS.md`；起点核对 `experiments/2026-11-22_ptp1b_system/RESULTS.md` 末节。

## 1. 已知事实（带出处）

| 项 | 值 | 出处 |
|---|---|---|
| 体系 | PTP1B 2–284，48.6k 原子，amber99sbildn / TIP3P，310 K，2 fs | `2026-11-22_ptp1b_system/` |
| 起点（平衡 1 ns 后） | closed：dwpd 0.856 nm、rwpd 0.0213 nm → closed；open：dwpd 1.291、rwpd 0.0551 → **between**（PDFG 是张开型） | `check_equil.json` |
| 吞吐（5090，单作业，MOLINK 0.8.15） | 完整 OPES 作业（C3 读数 + OPES）≈ 0.29 ms/步 → **≈ 24.8 ns/GPU-h**；PLUMED 同作业 0.714 ms/步 → ≈ 10 ns/GPU-h | `2026-11-22_bench_ptp1b_v2/RESULTS.md` |
| 短试 | OPES(dwpd, rwpd)，σ 0.03 / 0.005 nm、barrier 50 kJ/mol（Claude 选的），两起点各 5 ns：无两态往返；末 rct −1.8 / −4.3 kJ/mol，n_eff 434 / 404 | `2026-11-22_ptp1b_opes_trial/` |
| 参考值 | ΔG(closed→open) −2.6 ± 0.1 kcal/mol（模拟，Yeh 2023）；NMR −2.1 kcal/mol | `docs/design_ptp1b_cv.md` |

## 2. 两组 CV（偏置坐标）

| 组 | 偏置 | 读数（不加偏置，用于状态判定和诊断） |
|---|---|---|
| A：WPD 基线 | OPES_METAD(dwpd, rwpd)，二维 | C1 + C2（PDFG 六个二面角） |
| B：加 PDFG | OPES_METAD(dwpd, s_PDFG)，二维；s_PDFG = cvpath（现有 kind，不写新代码），只用 P180ψ / D181ψ / F182φ / G183ψ，closed → open 起点 10 帧 | 同上 |

单一 OPES，不用多 bias（1120-08 暂停）。

## 3. 预算与分配（总上限 20 GPU-hours，5090）

| 步骤 | 作业 | 每条 | GPU-h |
|---|---|---|---|
| 0 σ 测定 | 两起点各一条无偏 MD | 2 ns | 0.2 |
| 0 PLUMED 吞吐 | A、B 的实际配置用 openmm-plumed 各跑 10 万步计时 | — | 0.2 |
| 1 试点 | 2 组 × 2 起点 × 3 种子 = 12 条 OPES | 35 ns | 12 × 35 / 24.8 ≈ 17 |
| 合计 | | | **≈ 17.5（上限 20）** |

- 机器：fulda（5090），开跑前看 `nvidia-smi` 并通知 molink-ea。**一次一个作业，串行**（用户："并行永远比串行慢"）。墙钟 ≈ 17.5 h（依据：24.8 ns/GPU-h 实测，未计入每条作业启动约 1 分钟）。
- 输入输出放 fulda 本地盘 `/home/cyanus/openmm-ES_local/experiments/2026-11-22_ptp1b_pilot/`，跑完拷回（不含 .chk）。
- 可续跑：`api.Job` checkpoint 每 1 ns；脚本对已完成的作业跳过，重跑同一命令即续。

## 4. σ / barrier 怎么定

- σ：步骤 0 的无偏 2 ns 里，各起点、各偏置 CV 在本 basin 内的标准差，取两起点中较小的那个（OPES 用固定初始 σ，再按 n_eff 自动缩小）。短试用的 σ 0.03 / 0.005 nm 作废。
- barrier：**等用户定（Q3）**。论文只给了 ΔG（约 11 kJ/mol），没有给势垒；建议 40 kJ/mol（ΔG 的 3–4 倍，偏保守），短试用的 50 kJ/mol 也可以。

## 5. 指标与判据

- ΔG(closed → open)：`om_sampling.analysis.opes_dg`，用终态偏置重加权，丢掉前 20%，4 块求块误差，报 n_eff。每条作业给出 ΔG 随累计 GPU-hours 的曲线（每 5 ns 一点）。
- 每组合并 6 条：均值 ± 种子间标准误；closed 起点和 open 起点分开报（初态依赖）。
- 诊断：两态盒子的往返次数（closed → open → closed 算 1 次）、各态停留时间比例、PDFG 二面角分布。
- **进入正式阶段的条件**（试点结束时判断，不中途停）：某组 ≥ 4/6 条至少有 1 次往返，且 closed 起点与 open 起点的 ΔG 在合并误差的 2σ 内一致。两组都达不到 → 报告，不加预算，回头重看 CV / σ。
- 中途停：只在作业报错或 CV 出网格时停，并报告。

## 6. MOLINK vs PLUMED 的比较口径

- 同步数：同配置、同步数，比较 ΔG 分布与状态占比是否在误差内一致（检查实现是否一致）。
- 同 GPU-hours：同 GPU 预算下比较 ΔG 误差和 n_eff（MOLINK 按 24.8、PLUMED 按 ≈ 10 ns/GPU-h，或用步骤 0 实测的数）。
- 两种口径分开报。试点里 PLUMED 只测吞吐（步骤 0）；ΔG 的同预算比较放到正式阶段，届时用试点选定的那一组。

## 7. 要用户定的

| # | 问题 | 建议 |
|---|---|---|
| Q1 | open 态判据：open 起点平衡后 rwpd 0.0551 < 0.0590，按论文盒子不算 open（2CM2 晶体 0.0595，阈值几乎正卡在晶体值上） | open = dwpd > 1.0075 nm **且 PDFG 张开型**（D181ψ < 0 且 F182φ < 0）；论文盒子作为第二种判据一起报 |
| Q2 | B 组的 PDFG 坐标 | s_PDFG（四个二面角的 cvpath），见 §2 |
| Q3 | barrier | 40 kJ/mol |
| Q4 | 每条长度 / 总预算 | 35 ns × 12，≈ 17.5 GPU-h |
| Q5 | PLUMED 在试点里只测吞吐、ΔG 比较放正式阶段 | 是 |

## 未确认（Claude 推断）

- 35 ns 内能否出现两态往返不知道；5 ns 短试里没有往返。
- B 组读数和偏置的 CV 都要算，吞吐按 C3 完整作业的 0.29 ms/步估计，B 的实际数由步骤 0 测出前未核实。
