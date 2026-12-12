# Spilopelia 施工计划（2026-12-07）

近期施工顺序见 [12-12 后续施工计划](CONSTRUCTION_PLAN_2026-12-12.md)，从 ND3 探索实验和 SERT 计时开始。

用户原话：2026-12-07 "好的 你整体整理成 施工计划"。

本文把现有几份规划合成一份可执行的施工顺序。每项写明：做什么、依赖、改哪里、验收、在哪台机器上做、要用户定什么。来源文档仍然有效，细节以它们为准：

| 来源 | 本文用它的哪部分 |
|---|---|
| [`ROADMAP_v2_2026-11-29.md`](ROADMAP_v2_2026-11-29.md) | 预印本 §1、v1.1 §2、v2.0 §3–§4、v3.0 §5、远期方向 §6（含用户稿与评审意见） |
| [`ACCELERATION_ROADMAP_2026-12-06.md`](ACCELERATION_ROADMAP_2026-12-06.md) | 各加速杠杆的上限：4 fs HMR 约 ×2；MTS 只对重 CV 值得做；轻 CV 余量 8% |
| [`SPILOPELIA_2.0_PLAN_2026-12-06.md`](SPILOPELIA_2.0_PLAN_2026-12-06.md) | 五支柱与 M0–M4（非本窗口所写；本文采用其中有证据支撑的部分，分歧处见 §7） |
| [`design_lowrank_opes.md`](design_lowrank_opes.md)、[`REPORT_highdim_bias_2026-12-07.md`](REPORT_highdim_bias_2026-12-07.md) | 高维偏置的方法、证据与验收 V1–V6 |
| [`../GPU原生增强采样_修订版.md`](../GPU原生增强采样_修订版.md) | 远期九个算法方向与统计严格性清单 |

**规模**：S 约几天，M 约一到两周，L 约数周。

## 0. 总览

```text
轨道 A（收口）   P0 预印本 + v1.1 ───────────────────────────────┐
轨道 B（引擎）   P1 HMR 4 fs → MTS（只服务重 CV）                 │
轨道 C（方法）   P2 低秩 OPES V1→V6                               ├→ P5 应用：PTP1B / SERT 固定预算重复实验
轨道 D（重 CV）  P3 SERT 水桥 → 冻结模型部署（IBS-OPES 为首个用户）│
轨道 E（运行时） P4 Context 克隆计时 → 偏置阶梯交换（CYCLE-REX）   │
                    └→ P6 ORACLE-WE（并 2.0 Pillar 3）→ ADCG        ┘
远期            P7 GRAPH-GIBBS × BRANCH、NOISECRAFT、PATH-MG、SPECTRAL、跨节点 tcp
```

- 轨道 A 与 B–E 可以并行。B、C、D 之间没有硬依赖。
- 机器约束（项目 CLAUDE.md）：GPU 测试在 181；性能数字在 fulda 5090 上测，要先看 `nvidia-smi` 并告知 molink 窗口；同一张卡上的作业串行；长作业走 PBS，并按全局规则给计划表。
- 换入 `build/molink/` 前告知用户（会影响正在跑的作业）。

## 1. P0 收口：预印本与 v1.1（轨道 A）

**2026-12-07 用户："收口不用你管  我们直接往下走"。** P0 由用户负责，Claude 不排期、不跟踪；下表只留作参考。

| # | 任务 | 依赖 | 验收 | 规模 |
|---|---|---|---|---|
| P0-1 | 预印本三项：2.11× 实验对应的构建版本；作者、归档与冻结清单；导出与终稿核对（ROADMAP §1） | — | ROADMAP §1 的完成标志；`paper/ARXIV_CHECKLIST.md` 里未勾的项（§3.6 一致性、相关工作、参考文献、是否带 SI） | M |
| P0-2 | V1.1-1 R5 运行层验收：对固定依赖版本，验证两后端的 `api.Job`、产物和崩溃续跑 | — | 两后端回归全过，再决定清理哪些转发 | M |
| P0-3 | V1.1-3 同频 composite 合并成一个 MOLINKForce（`design_composite_one_force.md`，B1–B2 待定） | 用户定 B1–B2 | 同步 / 异步 / 旧布局续跑，加完整作业吞吐（5090） | M |
| P0-4 | V1.1-4 边界读数减负 | — | 保持 float64 读数合同；代表性作业重测后再决定是否做原子子集传输 | S |
| P0-5 | A2：SERT 原生全对水合计时，把 141× 拆成算法收益和 GPU 收益 | — | 同卡（5090）计时落盘 | S |

V1.1-2（GPU 建表扩到 1D / 3D / 周期表 / OPES_EXPLORE）按需做。如果 P2 低秩 OPES 进了生产，高维部分就不必再扩表。

## 2. P1 引擎：4 fs HMR 与 MTS（轨道 B）

| # | 任务 | 依赖 | 改哪里 | 验收 | 规模 |
|---|---|---|---|---|---|
| P1-1 | **已完成 12-07**（`docs/design_hmr.md`，`runtime/hmr.py`，`run.hydrogen_mass_amu`，`tests/api/test_hmr.py` 3 passed）。HMR 设计稿：质量搬移（`createSystem(hydrogenMass)`，或对已有 `system.xml` 按成键关系搬移，跳过刚性水，照 `forcefield.py:1341` 的规则）；节奏参数改用 ps 写法，由运行层按步长换算；步长和质量方案进运行身份（按字段，不用 hash） | 用户定 D-H1、D-H2 | `runtime/api.py`、系统加载层 | 设计稿过审 | S |
| P1-2 | HMR 实现与解析验证：同构型能量和力逐位相同；双阱 / Müller–Brown 上同物理时长下 2 fs 与 4 fs 的分布一致 | P1-1 | 同上 | 181 CPU / GPU | S |
| P1-3 | **PTP1B 已测 12-08**（1.72× / 1.83×，无 NaN；`experiments/2026-12-08_hmr_ptp1b/`），SERT 未测。PTP1B、SERT 的 4 fs 短跑：带墙（κ 5000）、从成熟 OPES 偏置态续跑，不出现 NaN；测 ns/day | P1-2 | — | 181 冒烟；5090 计时 | S |
| P1-4 | MTS 设计稿（ROADMAP v2.0-A）：只服务重 CV；写清 fast / slow force group、外步边界上的读数、换表与生效点 | P1-2 | `runtime/api.py` | 设计稿过审 | S |
| P1-5 | MTS 实现与验收：先用 k = 1 对 `LangevinMiddleIntegrator` 比**分布和步时**（`MTSLangevinIntegrator` 是 CustomIntegrator 的子类，`mtsintegrator.py:110`，k = 1 时可能更慢），再测 k = 2 / 4；先固定偏置，再开 OPES；检查异步 MOLINK 在 CustomIntegrator 下能否工作 | P1-4、P3-1（重 CV 负载） | 同上 | 解析体系 + SERT 短跑；只有收益和统计检验都成立的 k 才进推荐配置 | M |

## 3. P2 高维偏置：局域坐标架低秩 OPES（轨道 C）

按 `design_lowrank_opes.md` 执行，先由用户定 D1–D7（建议见设计稿 §6）。

| # | 任务 | 依赖 | 验收 | 机器 | 规模 |
|---|---|---|---|---|---|
| P2-1 | 补 toy 证据：一是"慢额外维度 / 强耦合"势能，二是周期 CV 写成 cos/sin，三是长时间多种子（2000 ps × ≥ 5 个种子）。都与线上 OPES 同预算比较 | — | 每组 10 个种子；ΔG 的 RMS 不比 OPES 差到统计上显著；报告往返与每段墙钟 | 181 CPU | S |
| P2-2 | **已完成 12-07**（见设计稿实施记录；另做了路径 B 的 MD 侧 `PathBLowRank`，api 端到端可跑）。V1–V2：Sidecar 方法 `lowrank_opes`（规格层新 kind、流式 EM、局域坐标架、完整状态） | D1–D7；P2-1 结论不否定方案 | 回放与崩溃续跑逐位一致；对 `run_lowrank.py` `CPLocal` 在舍入级 | 181 | M |
| P2-3 | V3：路径 A，用 TorchForce 实现参考偏置 | P2-2 | V、力对 NumPy 在舍入级；有限差分 | 181 | S |
| P2-4 | V4：MOLINK `lowrankOpesKernel`（候选 0.8.23） | P2-3 | 对路径 A 在舍入级；同卡重跑逐位相同；tests/molink 回归 | 181；5090 计时 | M |
| P2-5 | V6：ala2 冒烟（2 个二面角写成 cos/sin，d = 4）；测 5090 上 PTP1B 的每步开销 | P2-4 | 无 NaN、可续跑；计时如实报告 | 181；5090 | S |

V5（toy 科学门）由 P2-1 加上 P2-3 之后的同协议复测组成。PTP1B 生产用哪 5–6 个 CV 由用户定，排在 P5。

## 4. P3 重 CV 与冻结模型部署（轨道 D）

| # | 任务 | 依赖 | 验收 | 规模 |
|---|---|---|---|---|
| P3-1 | SERT 水桥 CV（ROADMAP v2.0-B）：位点 A–同一水分子–位点 B 的平滑桥接量；氧距离权重；写清 PBC 和截断处的平滑 | — | 独立 CPU 参考的值和力；有限差分覆盖跨 PBC、邻居进出、零桥接；先离线看分辨率，再做固定偏置和短 OPES | M |
| P3-2 | 固定帧回放基准（ROADMAP §4）：用 `om_sampling.bench` 加固定帧集合和工作负载清单 | — | 新 CV、新模型都能重放值、能量、力，版本可追溯 | S |
| P3-3 | 冻结模型部署（ROADMAP v2.0-C）：原生特征前端加设备内小 MLP，梯度回传到原子力；写好模型合同（特征顺序、单位、归一化、形状、dtype），模型和特征定义进身份 | P3-2 | 同权重同特征下对 TorchForce 或独立自动微分参考；过真实 Job 的换表与续跑 | L |
| P3-4 | **首个用户：IBS-OPES 的 30 维 SERT 共享偏置。** 30 个特征加 30→64→64→1 的 MLP，目前走 TorchForce，2080 Ti 上 17.8 ms/步，而不带偏置的 AIBS 是 9.3 ms/步；模块前向加反向的墙钟 13.4 ms，其中 GPU 只占 3.7 ms（IBS-OPES `experiments/2026-11-30_sert_fulldim_explore/RESULTS.md`）。用 P3-3 的原生路径替换 | P3-3；IBS-OPES 窗口配合（该项目对 openmm-ES 只读） | 能量和力与其 TorchForce 版本在舍入级；同卡计时 | M |

P3-4 的接口需求要先告知用户，由用户转给 IBS-OPES 窗口；本仓库不改 IBS-OPES 的文件。

## 5. P4 采样运行时基础（轨道 E）

| # | 任务 | 依赖 | 验收 | 规模 |
|---|---|---|---|---|
| P4-1 | Context 状态克隆计时：PTP1B 上 getState / setState 的位置、速度、盒子，加 ZeroMQ 转发，在 5090 上实测。2.0 PLAN 写的"< 5 ms"是估算；现有的 4.7 ms 是周期 checkpoint，不是克隆 | — | 实测数字落盘 | S |
| P4-2 | 偏置阶梯交换（CYCLE-REX 的本项目形态）：多 walker Sidecar 收集约化偏置能量矩阵 [K, H]，做置换 Gibbs 交换，可选非可逆 PT（Syed 2022）。阶梯只差在偏置上，所以每个副本只多算 H 个偏置能量。原文估计一到两周 | 用户定是否开工；设计稿 | 解析体系上交换后每一层的平稳分布正确（KS / KL）；往返时间；续跑 | M |

## 6. P6 群体方法（P4 之后）

| # | 任务 | 依赖 | 验收要点 | 规模 |
|---|---|---|---|---|
| P6-1 | **toy 12-08**：committor 分箱必要但不够，MSM 估计器仍差约 4 倍（`experiments/2026-12-08_oracle_we/`）。ORACLE-WE：常驻 worker 的 WE（并入 2.0 PLAN Pillar 3），分裂合并由 committor 的不确定性驱动，committor 用删失似然训练；先查新（REVO、haMSM / RED、wepy、WESTPA 2.0） | P4-1；查新 | 解析势垒的速率与平衡布居对照长无偏 MD；权重守恒；崩溃续跑；AIMMD 已发表体系上比速率误差 | L |
| P6-2 | **toy 12-08**：2D 上跨垒约 9.5 倍，核必须建在低维慢子空间上（`experiments/2026-12-08_adcg/`）。ADCG：副本间行列式排斥加零 ΔU 交换。耦合力按 MTS 慢力组降频，不能用滞后的旧值 | P4-2、P1-5 | 平稳分布检验（c = 0 层严格 Boltzmann）；丙氨酸二肽、chignolin 对标 Vendi sampling 与 RECT | L |

## 7. P7 远期与暂缓

| 方向 | 状态 | 重新立项的条件 |
|---|---|---|
| GRAPH-GIBBS × BRANCH | 原文第一梯队；本计划放远期，因为先要 NCMC 协议引擎 | 用户点名后先做 NCMC 引擎设计；最小验证必须包含隐藏慢坐标的 toy（12-07 SMC 的教训） |
| NOISECRAFT、PATH-MG | 暂缓（NOISECRAFT 12-08 toy：混沌 LJ7 上路径迅速去相关，不满足立项条件） | 先测低频噪声块的接受率衰减；能控制、能重演噪声的积分器（插件） |
| SPECTRAL | 暂缓 | 第一梯队方法已能稳定产生跃迁 |
| 跨节点 `tcp://` 多 walker | 用户 2026-10-16 定"暂不做" | 用户解除 |
| 在线 TICA / 在 Sidecar 里学 CV（2.0 PLAN Pillar 4.2） | 待定 | 用户定它算不算"这里不做训练"（2026-10-20） |
| 非平衡开关加 SMC 克隆、非可逆旋度（作主方法） | 暂停（12-07 toy 无收益） | 有新的、能处理隐藏慢坐标的构造 |
| 整步 CUDA Graph、PME 分频、轻 CV 每步微优化 | 不做（ACCELERATION_ROADMAP §7） | — |

**与 2.0 PLAN 的分歧：**
1. M2 的验收门"R=8 离散 ≤ 1.0 kJ/mol"，本计划改为与 OPES 同预算做统计比较，因为 OPES 自己的 sd 就是 1.00。
2. "5090 单步 < 5 µs""克隆 < 5 ms"在实测前都只作估算（P2-5、P4-1 会测）。
3. M3 的"AWE / 在线 TICA 二选一"，本计划改为 P6-1 ORACLE-WE（含 AWE）在前，在线 TICA 等用户定边界。
4. PTP1B 5–6D 生产排在 P2 的 toy 门和用户定 CV 之后。

## 8. P5 应用（各轨道成熟后）

从 PTP1B 或 SERT 选一个独立分子问题（ROADMAP §5）。用已经过验收的组件（4 fs、低秩 OPES 或冻结模型、偏置阶梯）做固定预算的重复实验。科学验收看双向覆盖、独立起点之间的一致性和自由能不确定度。PTP1B 的已知瓶颈是 CV 选择：900 ns 三组里 open → closed 每组只有 1/3 到达。CV 由用户定。

## 9. 决定

2026-12-07 用户："直接往下走"。以下按建议定：

- HMR：4 fs 体系与已有 900 ns 单独成组；与 openmm-plumed 比较时双方都用 4 fs，步长收益单独列账；节奏参数第一版仍按步数写。
- 低秩 OPES D1–D7：Sidecar 先用 Python；MD 侧先路径 A 再 MOLINK；周期 CV 用 `trig` 写成 cos/sin；每个 CV 显式给 `scale`；MD 每步直接求基函数；冻结步数由配置给；第一版单 bias、d ≤ 8、单 walker 与多 walker。
- 偏置阶梯交换（P4-2）在 P2-2 之后开工；远期顺序为 ORACLE-WE → GRAPH-GIBBS × BRANCH。
- 头条性能口径等 P0-5 拆账后再写。

只能由用户定的：
- 跨节点 `tcp://` 是否解除（用户 2026-10-16 定的"暂不做"）。
- 在 Sidecar 里在线 TICA 算不算"这里不做训练"（用户 2026-10-20 的规则）。
- PTP1B 生产用哪几个 CV。

## 10. 建议的近期顺序

1. **并行起步**：P1-1 / P1-2（HMR 设计与解析验证），P2-1（低秩 OPES 补 toy，181 CPU）。P0 由用户负责。
2. 用户定 D-L1–7 之后：P2-2 → P2-3。
3. P1-3 的 4 fs 短跑，与 P0-5 的 SERT 拆账一起排到 5090 上，串行。
4. P3-1 水桥 CV 与 P3-2 回放基准，之后 P1-4 / P1-5 的 MTS（需要重 CV 负载）。
5. P2-4 / P2-5 的 MOLINK kernel 与 5090 计时；P3-3 冻结模型；P4-1 克隆计时。
6. 其余按 §5–§8 推进。

每完成一步，同步更新 `docs/STATUS.md` 和本文对应行的状态。
