# 论文定位与优化证据路线（2026-11-06）

状态：基于当前源码、历史实验和本轮文献核查的整理；没有新增性能实验，没有实施 Graph 或重 CV 改动。本文不替代设计基准、physics contract 或现有待决事项，也不授权占用计算节点。

## 1. 建议主线

**面向 OpenMM 的低开销、可恢复增强采样运行架构。** 每步 CV／偏置力执行与历史状态更新分离；在共同的 CV、参数生效时序和恢复约定下，选择 TorchForce 或 MOLINK 力后端。

候选英文题名：*Spilopelia: Low-overhead, restartable enhanced sampling in OpenMM*。

CUDA Graph 是执行机制与待验证的扩展方向。若“复杂 CV 的 Graph 复用 + 动态偏置更新”取得稳定的完整作业收益，可将其提升为文章的重要贡献。Graph 的存在、模块的可捕获性、运行层的更新正确性和实际加速分别提供证据。

贡献分工：MOLINK 提供底层模块装载、CUDA context／stream 集成等执行能力；openmm-ES 提供 CV／bias 模块、采样算法接入、Sidecar、提交与恢复语义。论文解释性能时同时交代两者的贡献；涉及底座实现的结论与 MOLINK 项目的论文范围协调。

## 2. 当前证据

| 主题 | 已有证据 | 当前边界 |
|---|---|---|
| TorchForce + CUDA Graph | `PathABias`、路径 B 的 CV Force 默认设置 `useCUDAGraphs=true`；S0 检查 graphs on/off、改变坐标后的 replay 和力 | 属于现有实现；不作为新增 Graph 方法。模块级 kernel 计数不替代作业计时 |
| MOLINK 基本 CV | distance／angle／torsion／position，静态 bias、表格 bias、eABF；能量／力对拍和部分 strict 恢复验证 | 当前几何模块在传入 stream 上执行 memset + 单线程 kernel，enqueue 内无 capture／Graph launch；复杂 CV 尚待实现 |
| MOLINK 参数与 Graph | 11-03 独立捕获实验中，改 host globals 后 replay 仍使用捕获时参数；普通 OpenMM 执行中 `setParameter` 下一次力评估生效 | 独立捕获实验揭示按值 kernel 参数的约束；新模块与完整 runner 的 Graph 更新语义需重新验证 |
| MetaD 性能 | RTX 5090、DHFR 23,558 原子、φ/ψ、strict：稳态 MOLINK 1084、openmm-plumed 8 线程 577、TorchForce 270 ns/day | 一体系、简单 CV；完整采样运行的跨后端交替重复不足。稳态不含启动、关闭、checkpoint |
| 完整 Job | 100,000 × 2 fs = 0.2 ns；MOLINK async checkpoint 的两次 `run_s` 为 33.5862、22.8681 s | 两次对应约 514.5、755.6 ns/day；较慢样本原因未定，不直接剔除。Job.from_config 的 setup 另计 |
| 正确性／恢复 | PLUMED 对照、解析 FES、联合 checkpoint、故障注入；最新修复后有相关回归通过记录 | 最终代码完整回归仍待补跑；MOLINK 多 walker、独立 OPES runner 等覆盖边界见各实验报告 |

现有 MetaD 报告末尾的“完整端到端约 1080 ns/day”是按差值推算，不能作为完整 `Job.run()` 吞吐引用；完整 Job 使用上表原始墙钟计算。该报告本轮保留原样，后续统一性能报告时更正。

证据入口：

- `src/om_sampling/runtime/openmm_torchforce.py`：`PathABias`、`_cv_torchforce`。
- `src/om_sampling/backends/molink/ost_geom_bias.cu`：`molink_module_enqueue`。
- `src/om_sampling/runtime/molink_force.py`：后端组装与支持范围。
- `experiments/2026-11-01_perf_S0/RESULTS.md`：TorchForce 捕获与新输入 replay。
- `experiments/2026-11-03_molink_abi_align/RESULTS.md`：独立 Graph 参数实验及普通 OpenMM 参数切换。
- `experiments/2026-11-05_metad_profile/RESULTS.md`：稳态、PLUMED 比较、完整 Job。
- `experiments/2026-11-05_metad_profile/runs/20261106T022558_v5/molink_ck20_async_022558/times.json`。
- `experiments/2026-11-05_metad_profile/runs/20261106T022558_v5/molink_ck20_async_023058/times.json`。
- `docs/HANDOVER_2026-11-06.md`：最终回归状态。

## 3. 将 GPU Graph 整理为可检验的技术问题

明确区分三层：CV／bias 的数学计算依赖、MOLINK 的任务／缓冲区依赖、CUDA Graph 的可执行 kernel／拷贝节点。当前工作不假定三层已经由统一编译器打通。

要验证的假设：**复杂 CV 的重复执行可复用 GPU 计算流程，同时历史偏置在规定边界更新后，下一次规定的力评估使用新状态。**

执行分两种时间尺度：

1. 每次力评估：读取当前坐标与有效参数，执行 CV、偏置和力计算。多 kernel 负载可评估 CUDA Graph replay；共享几何计算与 kernel 融合单独评估。
2. 采样更新边界：Sidecar 根据样本更新历史状态，按现有 D1／strict 时序提交表或参数；保持或显式更新／重建可执行图所需状态，再继续积分。

设计时逐项明确：

- 坐标、box、全局参数、表值分别通过什么缓冲区或 kernel 参数传入；各自的地址与生命周期。
- 按值参数更新如何进入下一次 Graph launch：更新节点参数、重捕获，或在设计允许时通过稳定地址读取数据。选择依据是正确性与实测成本。
- 表值改变且地址保持不变时能否复用同一 graph；表形状、地址或 kernel 拓扑改变时如何处理。先核实装载器是否保证地址稳定。
- PBC、原子重排、梯度、固定容量溢出与邻居筛选，继续遵守现有物理和运行约定。
- 恢复时重建进程内的 Graph 与设备缓冲区，恢复物理／采样状态。需要持久化的新增算法状态显式定义；不假定 CUDA Graph 对象可直接随 MD checkpoint 保存。

Graph replay 减少重复提交开销；kernel 融合减少 kernel 数与中间访存。两者分别计量。当前简单几何模块已只有一个计算 kernel，其 Graph 收益须测量；优先在复杂多 kernel CV 上建立代表性证据。

## 4. 优化顺序与边界

| 顺序 | 工作 | 选择理由／停止条件 |
|---|---|---|
| 0 | 完成最终代码回归，冻结报告口径与基线 | 核心恢复逻辑近期有改动，先建立可复用基线 |
| 1 | 一个重 CV：建议先水合数／coordination | 有真实 HSP90 使用场景和较大配对负载；分别统计桥接、CV、边界与 Sidecar 成本 |
| 2 | 在该 CV 上检查共享计算、融合和 Graph replay | 用同一实现的可比变体归因；收益须超过新增 capture／update／重建成本 |
| 3 | RMSD／PATHMSD，逐步增加原子数与参考帧数 | 验证另一种计算结构；避免仅对配对求和负载优化 |
| 4 | 已训练 ML-CV 的接入实例 | 当前仍走 TorchForce；本路线不新增训练任务，也不预设迁移到 MOLINK |

水合数紧支撑允许研究精确筛选；coordination 未截断的开关函数在远处仍有贡献，不能直接套用水合数的删对规则。邻居表／固定容量方案需要段内覆盖、溢出和恢复处理。现有 `docs/design_neighbor_hydration.md` 是旧 TorchForce 约束下的提案，且 STATUS 记录了暂挂决定；本轮建议不解除暂挂、不采纳其待决方案。进入 MOLINK 重 CV 实现前，单独确定范围。

性能采用沿用现有性能设计：代表性完整 Job 改善至少 10%，配对 95% 区间支持正收益；超过 3% 的回归需要解释。具备正确性／兼容价值的小收益可单独采用，但不写成主要加速贡献。

## 5. 最小证据矩阵

| 问题 | 对照 | 必须记录 |
|---|---|---|
| 图回放是否读取当前状态 | Graph on/off；新坐标、新 box、新参数、新表；更新前后 | CV、能量、力及生效的准确力评估时刻；需要时加入晚一步更新的负对照 |
| 收益来自哪里 | 同一后端／实现的 Graph on/off；融合前后（可构造时） | capture、instantiate、update、重建、kernel、同步和传输成本；不以 TorchForce vs MOLINK 直接充当 Graph 消融 |
| 规模变化时是否有效 | 固定体系下改变 pair 数／参考帧数，再改变体系规模 | 模块、step(N)、完整 Job 三层计时；内存与更新频率 |
| 自适应状态能否恢复 | 同后端不中断、边界更新附近崩溃恢复 | 参数／表版本、hills、colvar；逐位结论限于已验证的确定性配置 |
| 生产运行成本 | 匹配输出与 checkpoint 策略的重复完整运行 | 包含 setup 的总墙钟及 Job.run、稳态分别报告；保留冷启动和慢样本，预先固定分析规则 |
| 是否改善科研效率 | 同物理模型、CV、算法与估计量的独立重复 | FES／态人口与误差，达到预定误差的墙钟成本 |

不假定整段 MD、Sidecar 或 Python 编排已经纳入一张 CUDA Graph；先验证力模块范围，扩大捕获范围需有瓶颈证据与单独设计。

## 6. 论文的四张主图

1. 架构与更新时序：共同采样运行层、两种力后端、每步执行和历史状态更新的关系。
2. 正确性与恢复：数值／解析参考，参数与表的边界生效，故障恢复。
3. 性能与归因：CV 复杂度、Graph／融合消融、后端比较、完整作业成本与不确定度。
4. 真实应用：一个有参考与独立重复的分子自由能问题，报告准确性和实际计算成本。

已有简单 CV 结果是性能起点；重 CV 与 Graph 更新验证决定能否把执行机制提升为核心贡献。按 CPC 软件／计算架构论文组织，应用和方法结果形成后再评估 JCTC。

## 7. 文献定位

- [PySAGES, npj Computational Materials 2024](https://www.nature.com/articles/s41524-023-01189-z)：已有 GPU 增强采样、OpenMM 接入、自动微分 CV；需明确功能与执行机制差异，适用时做同机基线。
- [PLUMED-JAX, 2026 预印本](https://arxiv.org/abs/2611.00483)：已有 GPU CV／MetaD、共享偏置 walker 和应用；文章需交代其 JAX 模拟生态与本项目 OpenMM 工作流的关系。
- [NVIDIA CUDA Graphs 文档](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)：Graph 更新机制的技术依据；节点参数更新与拓扑变化需区分。

当前不主张“首次 GPU 增强采样”或“首次 CUDA Graph”。

**用户原话（2026-11-07）**："我和  PLUMED-JAX 本质上是同时期进行的项目 没有什么孰优孰劣 赶快 干完 把预印本写了"。同时贴了本项目仓库的第一个 commit：`ca83ec2`，"chore: project skeleton - pyproject, MIT license, .gitignore, README"，作者 Cedrus810，"3 weeks ago"（以用户贴的为准，Claude 没在仓库里核对，规则不允许在 NFS 上跑 git）。

**用户原话（2026-11-07，补充）**："我们和他们是同时的啊  你看嘛我们的项目3weeks ago 都commit了  👆   他是 oct31th的  本质同时期的"。仓库内可核对的日期（Claude 2026-11-07 只读核对，非 git）：设计稿 v0.2 → v0.3 在 2026-10-15，第一批实验目录 `experiments/2026-10-15_G0`、`2026-10-15_ala2_smoke`、`2026-10-15_phase0_pathA`。PLUMED-JAX 的日期：用户 2026-11-07 贴了 arXiv 页面，"Physics > Chemical Physics [Submitted on 31 Oct 2026] PLUMED-JAX: GPU-native enhanced sampling for atomistic simulations, Venkat Kapil"（Claude 没有自己打开页面）。

**用户原话（2026-11-07）**："我说了 他们是31日  btw 我们性能  比他们强"。现状（Claude）：项目里没有 PLUMED-JAX 的任何测量，也没有同体系、同卡、同一物理量的对照；论文里要写性能比较，需要先做这样的对照。

**用户原话（2026-11-07，论文主线与下一步）**："你要写明白 我们最开始 是torch 但是 我们觉得torch 不理想 接了原生大底。。。 总之我们 先把 文章主要内容做一做 （指的是 先把文章 其他内容打一打。。。 写文章我大概脑子有思路了"。即：叙事是先 TorchForce、发现不理想、再接原生后端（MOLINKForce）；现在先补文章需要的工作内容，正文由用户写。候选差异在于具体 OpenMM 执行集成、历史偏置更新与恢复约定，以及这些机制在代表性负载上的实测效果。

**用户原话（2026-11-10，看完 `spilopelia_GPU_CV_Atlas_2026-11-10.md` 之后）**："我 觉得 不是不可以 我们往大做一做"；"然后彻底就可以压死jax plumed"；"两边优势就差出来了"；"我们的 优势 叫做原生 abi cuda  的openmm插件 对面是lmp的 配套玩意儿"。
用户随后（2026-11-10）："然后 plumedjax 就是  LAMMPS 的 我看完了"。
现状（Claude，2026-11-10）：① PLUMED-JAX 接的是 LAMMPS：用户读过原文后确认；Claude 自己没读过。本文 §7 的"JAX 模拟生态"按此理解为"JAX + LAMMPS"，写论文时以原文为准。② 项目里没有 PLUMED-JAX 的任何测量，"性能压过"要有同体系、同卡、同一物理量（每步额外开销 / ns/day）的对照才能写；PLUMED-JAX 不在任何环境里，Claude 不装包。路线采用方式见 `docs/design_molink_leg.md` §3.2。

**用户原话（2026-11-10）**："3 论文 已经做完了"——回答 Claude 重新梳理的路线第 3 项"论文第 4 张图（真实应用）：缺，没定"。即第 4 张图的应用由用户那边已完成，不在 Claude 的待办里。
