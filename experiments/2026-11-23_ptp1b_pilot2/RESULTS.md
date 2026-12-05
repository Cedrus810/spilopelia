# 1120-05 试点第二轮：施工记录（2026-11-23）

用户 2026-11-23 对 `PLAN.md` 说"可以跑"（Q1–Q6 按建议）。

## 施工

| 项 | 结果 |
|---|---|
| `opes_dg` 加静态偏置（Q3） | 权重 w = exp((V_OPES + U_static)/kT)，U = 配置里 harmonic / upper_wall / lower_wall 在 colvar 列上的能量；带 update_schedule 的拒绝。新测试 `test_static_wall_in_weights`：U 与 `bias/reference.energy` 一致；从 exp(−(F+V+U)/kT) 抽样，精确 ΔG 2.344，带 U 2.436 ± 0.090，不带 U 5.685 kJ/mol（反例）。`tests/analysis` 7 passed（181 CPU，5 分钟）。改前的文件留在 `opes_dg_before_wall.py.bak`（2026-11-23 用户同意清理后已删除） |
| 步骤 0 无偏 MD | 183（2080 Ti），两起点各 2 ns，closed 13 分钟、open 11 分钟，T 310–311 K（`unbiased/`，`run_unbiased.log`） |
| σ（`make_inputs.py sigma` → `sigma.json`，两起点取小） | dwpd 0.0295（closed 0.0295 / open 0.0486）；rwpd 0.0038（0.0038 / 0.0039）；s_PDFG 0.0298（closed 0.066 / open 0.030） |
| yaml（`make_inputs.py yaml`） | `opes/{A,B}_{closed,open}_s{1,2,3}.yaml`，`smoke/{A,B}.yaml`；网格间距 ≈ σ/4（A 218 × 79，B 218 × 1342） |
| 冒烟（183，2080 Ti，各 100,000 步） | A、B 都正常结束，0 重同步；墙参数生效（`wall_kappa_dwpd 5000, wall_at_dwpd 1.6`）。末段速度 A ≈ 1,300 步/s、B ≈ 870 步/s（最后 10,000 步的间隔）；B 慢约 35% |
| PBS 脚本（用户 11-23 给空节点 yayoi05 / 06（3090 × 2，32 核，128 GB）、yayoi31 / 32（4080 SUPER，32 核，64 GB）） | `pbs_yayoi05.zsh`：B closed s1–2 / B open s1–2；`pbs_yayoi06.zsh`：A closed s1–2 / A open s1–2；`pbs_yayoi31.zsh`：B closed s3 → A closed s3；`pbs_yayoi32.zsh`：B open s3 → A open s3。每卡串行，重跑即续跑；mem = 给的 − 10 GB。4080 SUPER（sm_89）上没跑过：`ost_geom_bias` 有 sm_89 cubin，MOLINK 插件只有 sm_75 cubin + PTX（3090 / 5090 上也是靠 PTX JIT 跑的） |

## 与 PLAN 不同的地方

- B 组 cvpath 的参数用二面角本身，不用 trig 嵌入（PLAN §2 写的是 trig）。原因：cvpath 自带周期差（contract §1.6），C4 层已用这种写法对过 PLUMED，不必再嵌入。
- 种子：closed 20261131–33，open 20261141–43（PLAN 没写）。

## 预计耗时（依据：第一轮 3090 实测 A 型作业 ~1,700 步/s；B/A 速度比按 183 冒烟的 870/1300 推算）

- A：50 ns ≈ 4.2 h/条；B：≈ 1,140 步/s（推算），≈ 6.1 h/条，未在 3090 上实测。
- yayoi05 ≈ 12 h、yayoi06 ≈ 8.4 h；yayoi31 / 32 若 4080 SUPER 与 3090 同速 ≈ 10 h（4080 SUPER 速度不知道）。

## 未确认（Claude 推断）

- s_PDFG 的 σ 取自 open 起点，s 在路径端点附近饱和（open 起点 s 均值 9.98，上限 10），所以 σ 偏小，约为 closed 起点的一半；OPES 沿 s 的探索可能因此偏慢。按 PLAN 的规则照用，没有改。
- B 组变慢推断来自 s 方向 1342 格的大表（每次沉积更新整张表），没有逐项测量。

## 运行结果（2026-11-23 14:56 只读核对 `opes/*.log` 和 PBS `.o` 文件；未分析）

| 组 | 结果 |
|---|---|
| A（OPES dwpd, rwpd + dwpd 上墙） | closed_s1 / s3、open_s1 / s2 / s3 跑满 25,000,000 步（50 ns），0 resyncs；closed_s2 在 20,840,000 步，日志 14:55:50 仍在写 |
| B（加 `s_PDFG` cvpath） | 6 条全部 `openmm.OpenMMException: Particle coordinate is NaN` 退出；最后一行步数 closed_s1 6.15 M、s2 3.12 M、s3 4.26 M，open_s1 3.02 M、s2 1.11 M、s3 4.43 M（2.2–12.3 ns）。原因没查 |

PBS `.o`：yayoi05 07:47 done（B 组那张卡上的 4 条全部提前退出），yayoi31 / 32 08:4x done（B s3 NaN 后跑完 A s3），yayoi06 未写 done。A 组的 `opes_dg` 分析还没做。

## B 组 NaN 只读排查（2026-11-23；没跑 MD / GPU；根因未定）

已确定：
- A / B 配置只差 B 多一个 cvpath CV `spdfg`（4 个二面角，10 帧），OPES 第二维从 rwpd 换成 spdfg（`diff opes/A_closed_s1.yaml opes/B_closed_s1.yaml`）。B 组是 cvpath 的力第一次在长 MD 里作用到原子上。
- 原生核 CVPATH 用 double 计算，求 exp 前先减去最小距离（`src/om_sampling/backends/molink/ost_geom_bias.cu:2347-2350`），所以"exp 下溢变 0/0"可以排除。
- B_closed_s1 的 colvar 最后一行在第 6,158,000 步，NaN 出在之后不到 500 步内；最后几行的 dwpd（≤ 1.55，墙在 1.6）、rwpd、二面角都在正常范围。

子 agent 的分析【未核实】：
- 用 numpy 重算 s / z，与 colvar 差 ≤ 2.3e-11（3 条）。
- 按采样点估的 cvpath 力最大 538–653 kJ/mol/rad。

推断：
- H1：远离路径时 s 在两端之间跳，ds/dθ 很大（最大约 185），碰上 OPES 斜率陡的地方，力就炸了。B_closed_s3 末行 s 从 8.01 跳到 1.00 后 NaN；但 B_closed_s1 没有跳变也照样 NaN。
- H2：cvpath 反向传播在长 MD 里有偶发 bug。

要定根因：从 `opes/B_closed_s1/checkpoint_6150000.chk` 续跑约 1 万步，每步记录 s、z、偏置、ds/dθ 和最大原子力，复现后在那一步对 cvpath 力做有限差分对拍。需要写一个逐步记录的脚本；同型号卡（3090）才能逐位复现。

## A 组状态与往返（2026-11-25 补做，只读分析；`analysis/transitions.py` → `analysis/transitions.json`）

判据和第一轮相同：closed 盒子为 dwpd < 0.8689 且 rwpd < 0.0269，open "paper" 为 dwpd > 1.0075 且 rwpd > 0.0590。往返 = 回到第一个进入的状态（C → O → C 或 O → C → O）。

| 作业 | dwpd 范围 nm | closed 占比 | open 占比 | 进入盒子的顺序（时间 ns） | 往返 |
|---|---|---|---|---|---|
| closed_s1 | 0.65–1.70 | 0.5% | 39.4% | C → O（10.6） | 0 |
| closed_s2 | 0.74–1.69 | 0.1% | 28.5% | C → O（2.2） | 0 |
| closed_s3 | 0.74–1.67 | 0.2% | 32.1% | C → O（3.9） | 0 |
| open_s1 | 0.69–1.66 | 0% | 14.7% | O | 0 |
| open_s2 | 0.73–1.69 | 0% | 21.9% | O | 0 |
| open_s3 | 0.72–1.69 | 1.6% | 6.3% | O → C → O → C（19.8 / 21.4 / 22.2） | **1** |

- 6 条共 300 ns，只有 1 次往返。用 pdfg 判据算是 0 次。
- dwpd 上墙生效：最大值 1.66–1.70 nm（第一轮到过 2.5 nm）。
- 每条的 dwpd 最小值都到了 0.65–0.74 nm，低于 closed 阈值 0.869，但 closed 盒子的占比只有 0–1.6%。

### 未确认（Claude 推断）

- dwpd 能降下来，但 rwpd 很少同时降到 0.0269 以下。慢的可能是 WPD loop 骨架构象（rwpd）本身，或者别的没被偏置的自由度，比如 PDFG。没检验。

## cvpath z 的分布与力尖峰的位置（2026-11-25 下午，正式方案 PLAN.md Q3；只读分析 `analysis/zpath.py` → `analysis/zpath.json`）

z 按 B 组配置的 cvpath 定义重算：4 个二面角，10 帧，λ = 11.27，单位 rad²。与 B 组 colvar 里的 zpdfg / spdfg 相比，最大差 2.3e-11。

| 数据 | z 的 p50 / p90 / p99 / 最大 | z > 4 的时间占比 |
|---|---|---|
| 无偏 MD closed（2 ns，200 帧） | 0.09 / 0.22 / 0.37 / 0.40 | 0 |
| 无偏 MD open（2 ns，200 帧） | 0.49 / 1.10 / 4.58 / 6.42 | — |
| A 组 6 条合并（偏置只在 dwpd、rwpd 上，cvpath 不受偏置；300 ns） | 0.64 / 3.12 / 9.47 / 12.86 | 每条 5.0–9.3% |
| B 组 6 条合并（OPES 在 dwpd、s 上；NaN 前共 44 ns） | 0.31 / 1.31 / 5.03 / 9.29 | 每条 0.2–11.9% |

- B 组 NaN 前最后 20 行（10,000 步）的 z：
  - closed_s1 升到 9.29；open_s1 在 3.8–6.4；open_s2 最后一行 7.41；
  - closed_s3 最后一行 4.21，open_s3 在 1.7–3.9，closed_s2 在 2.0–5.2。
  - NaN 出在最后一行之后 500 步内，那一刻的 z 不知道。
- B 组 6 条重放（每条 12,000 步，逐步记录）里 MOLINK 最大力按 z 分段：
  - 超过 2 万 kJ/mol/nm 的 8 步全部在 z ≥ 5（[5, 6) 1 步，[6, 7) 4 步，[7, 9) 3 步）；
  - 超过 5,000 的 530 步大多在 z < 2（z 的中位数 1.18），最大约 1.1 万。

**确定**：
- 极大的尖峰（> 2 万）只出现在 z ≥ 5。
- 5,000–1.1 万量级的力在路径附近也常有，z 墙管不到这些。
- 不受 cvpath 偏置时（A 组），体系有 5–9% 的时间在 z > 4，最远到 12.9；无偏 MD 的 open 态也到过 6.4。

### 未确认（Claude 推断）

- 上墙放在 z = 5，可以挡掉所有 > 2 万的尖峰，但会压到 open 态无偏分布的尾巴（p99 4.58，最大 6.42）。放在 6 对 open 态影响小，但会漏掉 [5, 6) 那 1 步。
- 这 10 帧的 PDFG 路径覆盖不了 A 组里 loop 实际走到的构象（z 常到 4 以上），s_PDFG 作为偏置坐标可能不合适。没检验。
- 尖峰是不是 NaN 的原因，仍未定（见 `../2026-11-23_ptp1b_nan/`）。

## A 组的 opes_dg（2026-11-26，181 CPU，`analysis/run_opes_dg.sh` → `analysis/opes_dg_A.json`）

- 设置：用最终偏置重加权。closed 盒子为 dwpd < 0.8689 且 rwpd < 0.0269，open 盒子为 dwpd > 1.0075 且 rwpd > 0.0590；ΔG = G_open − G_closed；丢掉前 20%（10 ns），分 4 块。
- 结果：丢掉前 20% 后，6 条里只有 open_s3 两个盒子都进过，而且 open 盒子里只有 2 帧（closed 805 帧）。它给出的 ΔG = +35.1 kJ/mol，没有误差估计。其余 5 条只进过 open 盒子，ΔG 算不出来。
- **这个数不能用**：只来自一条轨迹，一个盒子里只有 2 帧。论文的值是 −10.9 kJ/mol（−2.6 kcal/mol）。A 组的采样不足以给出 ΔG。
