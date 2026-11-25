# PTP1B 运行前的基础代码：设计稿（2026-11-22，施工前方案）

来由：用户 2026-11-20 "总而言之 你要把PTP1B 运行前 所有的 基础代码处理完"；2026-11-22 "1 然后就回到 3"（3 = 回到"PTP1B 前的基础代码"清单）。
清单来自 Claude 对 TODOLIST P0（1120-01～05）的盘点（`docs/HANDOVER_2026-11-20.md` §2b）：C1–C4 层的 CV 和单 walker OPES 两腿都已有，缺的是下面四项。
具体用哪些 CV、哪些原子（1120-03）、体系怎么建（1120-02）不在本稿范围。

## 必读

| 文件 | 为什么读 |
|---|---|
| `TODOLIST.md` 1120-03 / 04 / 05 | C2 的"多二面角及周期嵌入"、C4 的 path、性能基准协议、ΔG 约定 |
| `docs/physics_contract.md` §1（combine）、§1.2（PATHMSD）、§5.1（OPES） | 新 CV 要和现有约定一致；重加权用的 OPES 偏置定义 |
| `docs/design_cvgraph.md` | 新 CV 进 CVGraph 计划报告和 MOLINK 的 combine 链 |
| `src/om_sampling/diagnostics/plumed_driver.py` `plumed_input` | 基准框架的 PLUMED 腿复用它 |
| `src/om_sampling/sidecar/methods/opes.py` `bias_and_derivatives` | 重加权直接用方法自己的偏置函数 |

## 0. 用户原话

- 2026-11-20："R2 做了 然后 总而言之 你要把PTP1B 运行前 所有的 基础代码处理完"
- 2026-11-22："1 然后就回到 3"
- 2026-11-22（Claude 问"B1–B5 都按建议定吗？"、压缩会话之后）："好了继续"

## 1. 周期嵌入 CV（`kind: trig`）

**为什么**：C2 的 PDFG 多二面角要做"周期嵌入"（cos / sin），用于诊断读数、CV 空间 path 的坐标或组合；`combine` 只有 Σ c (x − x0)^n，没有三角函数（`spec/cv.py:114`）。

**定义**：`{name, kind: trig, args: [x], function: cos | sin, coefficient: c = 1, offset: x0 = 0, multiplier: n = 1}`，
s = c · f(n (x − x0))，非周期输出；x 是本作业里任一 CV（通常是 torsion）。导数 ds/dx = −c n sin(·)（cos）/ c n cos(·)（sin）。
可以被 combine / cvpath 引用（同 combine 的嵌套规则：拓扑序、自引用拒绝）。

**两条腿**：TorchForce（CVSet 里和 combine 同层求值）；MOLINK（geomBiasKernel 里一种新的组合行，前向 + 链式；模块升第三位版本）。
**PLUMED 对拍**：`CUSTOM ARG=x FUNC=c*cos(n*(x-x0)) PERIODIC=NO`（function 模块默认就有；先在要跑的机器上实际跑一下再定能不能对拍）。

**已实现（2026-11-22）**：模块 0.8.14 候选（`experiments/2026-11-22_ptp1b_base/build_v2`，`build/molink/` 未换）；施工时加的约束：周期参数要求 n 为整数。证据 `experiments/2026-11-22_ptp1b_base/RESULTS.md`，约定 contract §1.6。

## 2. CV 空间 path（`kind: cvpath`）

**为什么**：C4 的 path 除了笛卡尔 PATHMSD，CV 空间 path（用若干 CV 作坐标、参考帧是这些 CV 的值）更便宜，也能用 PDFG 角度 / WPD 距离 / 接触数这类已冻结的描述符。

**定义**（与 PLUMED `FUNCPATHGENERAL` 一致）：`{name, kind: cvpath, args: [x_1..x_m], frames: [[x_1..x_m] × K], lambda, component: s | z, coefficients: [w_1..w_m] = 1}`，
D_i = Σ_j w_j Δ(x_j, x_ij)²（周期参数用最小像差），s = Σ_i i e^{−λ D_i} / Σ_i e^{−λ D_i}（i 从 1 开始），z = −(1/λ) ln Σ_i e^{−λ D_i}；
数值上和 PATHMSD 一样减去 D_min 再取指数（同 contract §1.2 的写法）。s 和 z 是同一个 path 的两个分量，可只用一个。

**两条腿**：TorchForce（CVSet，组合层之后）；MOLINK（geomBiasKernel 里新行类型，帧数 ≤ 64、参数数 ≤ 8，create 时检查）。
**PLUMED 对拍**：`FUNCPATHGENERAL`（function 模块），先实测可用再定。

**已实现（2026-11-22）**：同 0.8.14 候选。**施工时改**：PLUMED 源码里系数是平方进去的，D_i = Σ_j (c_j Δ_ij)²（`FuncPathGeneral.cpp`），上面"Σ w_j Δ²"即 w_j = c_j²；按 PLUMED 实现以便直接对拍（plumed4dev 实跑通过）。

## 3. 性能基准框架（1120-04）

**做什么**：一个命令 `python -m om_sampling.bench CONFIG --outdir DIR` 对同一份配置（体系 + CV + **冻结的静态偏置**）依次测：
① 无偏 OpenMM（同 System，不加 CV 力）、② TorchForce 腿、③ MOLINK 腿、④ openmm-plumed（`experiments/2026-11-16_plumed_all/build_all`，PLUMED 输入由 `plumed_input` 生成）。

- 先在同一构型上对拍：CV 值、偏置能量、原子力（②③④对①的差 = 偏置力），超界就停，不测时间。
- 计时：每个后端预热 N_w 步，固定 N 步，按 ①②③④ 轮换顺序重复 R 轮（默认 R = 3），记录 ns/day、ms/步、启动 / 建 Context 时间；PLUMED 线程数按给定列表扫描取最好。
- 输出 `bench.json`（版本、构建、卡、精度、线程、每轮原始计时、中位数与离散度）；不生成结论文字。
- PLUMED 构建里没有的 action：该后端标"不支持"，其余照测（CLAUDE.md：不重编 PLUMED）。

**已实现（2026-11-22）**：`src/om_sampling/bench.py`；每个（轮，后端）一个进程；对拍界 = 3 ×（TorchForce 运行精度 vs double）+ 舍入底（MOLINK 1e3 eps、PLUMED 1e4 eps），CV 对 PLUMED 1e4 eps；`OM_ES_BENCH_PERTURB=<后端>:<倍数>` 是 T-V3 用的测试钩子。T-V3 冒烟：`experiments/2026-11-22_bench/RESULTS.md`（181 Reference + fulda CUDA；故意改错 1% κ 被拦下）。

## 4. OPES 重加权与 ΔG（1120-05）

**做什么**：`python -m om_sampling.analysis.opes_dg RUN_DIR [RUN_DIR ...] --state A:cv<lo,hi> --state B:...`：

- 读每个运行的 `colvar.dat` 和 `state.json` 里 Sidecar 的 OPES 状态（kernels），用 `OPESMethod.bias_and_derivatives` 算**最终偏置** V(s_t)，权重 w_t = e^{βV(s_t)}（OPES 常用的终态偏置重加权；βV 先减最大值防溢出）。
- 两态按用户给的 CV 区间定义（可多维、取交集）；ΔG = G_B − G_A = −kT ln(Σ_{t∈B} w_t / Σ_{t∈A} w_t)（TODOLIST 约定 ΔG = G_open − G_closed）。
- 丢弃前 f 比例（默认 0.2）；分块（默认 4 块）给块间标准误；多个独立运行（不同起点 / 种子）分别算再给平均与离散度，**不**把它们的帧混在一起。
- 随累计时间的曲线：把每条轨迹切成前缀（1/points … 1），各前缀内同样丢弃前 f、用同一个终态偏置算 ΔG，输出 ΔG vs 模拟时间 / GPU-hours 表。
  **施工时改（2026-11-22）**：`run.json` 只记每次 start / resume 的时刻，没有每步墙钟，无法"按 run.json 切前缀"。
  GPU-hours = `--ns-per-day` 给的速度；不给时，只有一次 start、无 resume 的运行用（`state.json` written − start 时刻）估速度（含启动），否则记 null。
- 有效样本数 n_eff = (Σw)² / Σw² 也输出。

**已实现（2026-11-22）**：`src/om_sampling/analysis/opes_dg.py`，测试 `tests/analysis/test_opes_dg.py`（T-V4），证据 `experiments/2026-11-22_opes_dg/RESULTS.md`。

## 5. 要用户定的

| # | 问题 | 建议 |
|---|---|---|
| B1 | 周期嵌入做成新 kind `trig`（单参数 c·cos/sin(n(x − x0))），还是做成通用表达式（类似 PLUMED CUSTOM） | `trig`：通用表达式在两条腿上都要写解析器和求导，PTP1B 只需要 cos / sin |
| B2 | CV 空间 path 的定义 | 按上文 §2（= PLUMED FUNCPATHGENERAL），帧数 ≤ 64、参数 ≤ 8 |
| B3 | 基准框架的偏置 | 冻结的静态偏置（每个 CV 一个弱谐振子，κ 和中心写在配置里），不带 Sidecar；自适应作业的整体成本另测（1120-04 第二步） |
| B4 | 重加权用哪个偏置 | OPES 终态偏置（最后一个检查点的 kernels）；时间相关偏置（每个版本的表）先不做 |
| B5 | 施工顺序 | B4（分析）→ B3（基准）→ B1 → B2：分析和基准不改物理语义，可以先用；两个新 CV 等 1120-03 的 CV 清单再定也来得及，但按"先写全部代码"一起做 |

## 6. 验证

| # | 检查 |
|---|---|
| T-V1 | trig：TorchForce vs numpy、有限差分、MOLINK vs TorchForce（double）、周期参数跨 ±π；能实跑时对 PLUMED CUSTOM |
| T-V2 | cvpath：同上；帧上 / 帧间 / 远离 path 的 s、z；周期参数；能实跑时对 PLUMED FUNCPATHGENERAL |
| T-V3 | bench：ala2 + 一个小 CV 集在 fulda 上跑通，对拍步骤能拦下故意改错的偏置 |
| T-V4 | opes_dg：解析双阱 OPES（`tests/opes` 的体系）上 ΔG 对解析值；两态互换符号相反；分块和 n_eff 的计算对 numpy 手算 |

## 未确认（Claude 推断）

- C2 / C4 最终会不会用到 trig / cvpath，要看 1120-03 的 CV 清单；先做是按用户"先把基础代码处理完"。
- PLUMED 的 `CUSTOM`、`FUNCPATHGENERAL` 在现有构建里在不在，没实跑过。
- 把用户 2026-11-22 "好了继续" 理解为 B1–B5 都按 §5 的建议施工（用户没有逐条说"可以"）；按 B5 的顺序从 B4 开始。
- 前缀曲线用**终态**偏置重加权，表示"在这个偏置下采样收敛得怎样"，不是当时能得到的估计；要后者需各时刻的偏置（可由 `sidecar/samples.jsonl` 重放方法得到），没做。
