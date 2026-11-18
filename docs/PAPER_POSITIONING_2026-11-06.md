# 论文定位、性能证据与收尾路线

创建：2026-11-06；整理：2026-11-13。文件名保留，已有引用继续有效。
本次按当前 0.8.0 源码、截至 11-11 的实验记录及原始计时／测试日志整理；没有新增模拟、测试、构建或性能结果。
实现路线见 `docs/design_molink_leg.md`，候选地图见 Atlas，物理／时序仍由 contract 管理。

## 1. 主线与工作归属

**面向 OpenMM 的原生 GPU CV／bias 执行与可恢复增强采样运行架构。** 叙事按用户确定的顺序：先建立 TorchForce 路径，测得调度／同步等成本，再接 MOLINK 原生执行，并复用 Sidecar、状态更新、身份检查和恢复约定。11-13 用户授权先搭论文框架，最终正文由用户统稿；本项目整理支撑正文的实现、验证和性能证据。英文入口 [manuscript](../paper/manuscript.md)，写作／主图／证据表见 [author notes](../paper/author_notes.md)。

贡献分工：MOLINK 提供模块装载及 OpenMM CUDA context／stream、邻居对等底层接口；openmm-ES 提供 CV／bias 模块、确定性 VJP／force gather、采样方法接入、提交和恢复语义。底座能力与具体 CV 算法的贡献分别说明。

候选题名：*Spilopelia: Low-overhead, restartable enhanced sampling in OpenMM*。
CUDA Graph 保留为有条件的执行优化；已有重 CV 结果可以支撑论文主线，Graph 消融不是本轮成果的成文前提。

## 2. 当前可用证据

所有性能数字以下述特定负载为准：RTX 5090、DHFR 23,558 原子、CUDA mixed。

| 负载 | 结果 | 度量／适用范围 |
|---|---|---|
| φ/ψ 2D WT-MetaD，5 轮轮换 | MOLINK 1098、openmm-plumed 8 线程 579、TorchForce 274 ns/day；MOLINK / PLUMED=1.90 | 积分循环；本实现包含 Sidecar、换表、每 10,000 步后台 checkpoint。PLUMED 循环没有 checkpoint；启动／关闭排除。来源 [MetaD](../experiments/2026-11-05_metad_profile/RESULTS.md) |
| 同一负载完整 Job | MOLINK 0.2 ns 的 `run_s` 中位 20.58 s，约 840 ns/day | Job.from_config 的 setup 另计；保留偶发的循环前 8–13 s 延迟，原因未定位。不可用 1098 代替完整 Job 吞吐 |
| coordination ~1e5 对 WT-MetaD，3 轮 | MOLINK 1041、PLUMED 16 线程 410、TorchForce 325 ns/day；循环约 2.54x | PLUMED 默认开关函数拉伸，与项目 CV 略有不同；作为注明定义差异的性能对照。来源 [重 CV MetaD](../experiments/2026-11-07_metad_coordination/RESULTS.md) |
| RMSD，159 CA / 1268 重原子 | MOLINK overhead +0.040 / +0.077 ms/step；PLUMED +0.149–0.177 | 静态 bias 下 CV／bias 增量，不能写成相同比例的整体模拟加速。来源 [RMSD](../experiments/2026-11-08_molink_rmsd/RESULTS.md) |
| PATHMSD，159 CA x 5 / 20 帧；1268 重原子 x 5 | MOLINK overhead +0.043 / +0.053 / +0.083；较所测最快 PLUMED 线程设置低约 3.8 / 3.4 / 2.6 倍 | 静态 bias；10 轮配对、bootstrap；s/z 共用帧；三腿起点 bias 能量差 ≤2.1e-7 kJ/mol。来源 [PATHMSD](../experiments/2026-11-11_molink_pathmsd/RESULTS.md) |
| hydration W=7023，L=256 | 全部对 overhead +0.1419 -> neighbour +0.0581 ms/step；整体 step 约快 1.42x | 已测 all/list 能量、力逐位相同；L=25 邻居模式略慢，默认关。来源 [邻居 hydration](../experiments/2026-11-11_molink_neighbor_hydration/RESULTS.md) |

性能归因已有 pair 归约／力汇总优化、hydration 的 nsys 及 0.6.1 算法修正、邻居 all/list/decl 对照。RMSD OPTIMAL 多出的约 33 µs 仍待单独拆分。全部计时保留硬件、模块／底座构建、线程和定义差异；跨日期、不同模块和不同卡的数字不直接拼成一次消融。

正确性／恢复证据：

- TorchForce、numpy、部分 PLUMED 四层对照及解析 FES；2D eABF/CZAR 的共同积分掩码 min_count=5 是事后选择，保留说明。
- 原生 RMSD／PATHMSD 的 PBC、不同权重、退化／边界输入、能量／力和同后端恢复；独立 driver 的 native 力对照仍待补齐。
- hydration 的精确乘积梯度和饱和零力、PLUMED 矩阵定义数值对拍；没有目标卡 PLUMED hydration 计时，用户已决定不为此重编。
- 0.8.0 + neighbour-capable build 的 `tests/molink` **105 passed**；旧默认底座 **97 passed, 8 skipped**。11-07 的跨 runtime 回归 **166 passed** 是较早版本的单独结果，不与 105 相加或充当当前全代码验收。
- 跨 Context 的整轨迹逐位比较需要匹配 `DeterministicForces`；ABI 的 float32 坐标／力精度与内部 double 算术分开说明。

## 3. 四张主图与应用选题

| 图 | 内容 | 当前收尾 |
|---|---|---|
| 1 | TorchForce 起点、实测瓶颈、MOLINK 原生执行、共同 Sidecar／提交／恢复架构 | 给出实际已实现数据流；原生模块贡献与底座贡献分别说明 |
| 2 | CV／bias 数值和力、解析参考、更新时序、恢复 | 选择代表性 family，补必要独立对照；记录测试版本和已覆盖配置 |
| 3 | 轻／重 CV 的性能、原生算法优化、邻居 all/list/decl、循环与完整 Job 成本 | 统一表和误差口径；Graph 若没有新结果，作为未来路线，不生成占位主图 |
| 4 | 分子应用，体系待选 | 用户 11-13 明确“没想好（没决定好”；按此状态保留章节结构，不预设结果，不启动应用模拟 |

Atlas 的 194 个候选是长期扩展范围。第一篇围绕已有多类 CV 与运行架构收口，后续功能按科学需求推进。

## 4. 收尾与扩展顺序

1. 固定本次要交付的源码／模块／底座版本和测试范围，先搭完整论文框架，再确定应用选题及其证据入口；最终正文和提交流程由用户决定。
2. 补所选发布范围的独立 RMSD／PATHMSD 数值／力对照及 runner 组合；使用已有 PLUMED 构建，缺模块时记录覆盖缺口，不重编。
3. 实现路线接续 A4 secondary OPTIMAL / SIMPLE；A6 Q4/Q6 的底座接口可用，先定义角向消费者的语义与验收。
4. E1 整理邻居模式的使用入口：目前仅底层 PathAMolink / PathBMolink 有开关，`api.Job` 的 `run:` 配置没有；默认关，小／大负载收益不同。是否暴露选项及其 identity／恢复要求先明确，再实施。
5. E2 只针对 profiler 支持的瓶颈选择共享计算、融合或原生 Graph；ML-CV 保持约定的远期接口路线，不新增训练或空 adapter。

11-13 当前授权已扩展为论文框架与文档写作；没有启动上述实现或计算。已有独立授权按项目记录执行。

## 5. Graph 与共享执行的验证边界

区分 CV 数学依赖、MOLINK 任务／缓冲区依赖和 CUDA 可执行 Graph。已有 COMBINE 链式回力、部分 frame/group 去重与固定地址 scratch；通用图编译器尚未实现。先评估当前模块的共享机会，不新增没有实际消费者的通用框架。

| 问题 | 对照／记录 |
|---|---|
| replay 是否读取当前输入 | 新坐标、box、参数、表值；邻居重建和原子重排；Graph on/off 的 CV/E/F 和精确生效时刻 |
| 按值参数是否冻结 | 11-03 独立模块实验已观察到旧 globals 留在捕获图；选择节点更新、稳定缓冲区或重捕获后再验证 |
| 表值与地址是否稳定 | 核实底座行为；内容变化与 shape／地址／拓扑变化分别处理，不假定捕获后自动更新 |
| 恢复 | 恢复物理／采样状态后重建 Graph 与设备资源；不序列化进程内 Graph 句柄冒充完整 checkpoint |
| 收益来自哪里 | 同一实现的 Graph on/off、融合前后分别比较；计入 capture、update、重建、完整 Job；TorchForce vs MOLINK 不直接作为 Graph 消融 |

保留现有 D1／strict 时序。先限于力模块，不假定整段 MD、Sidecar 或 Python 已在同一张图中。
性能采用沿用既有设计：代表性完整 Job 改善至少 10%、配对 95% 区间支持正收益；超过 3% 的回归需要解释。

## 6. 相关工作和比较对象

- [PySAGES, 2024](https://www.nature.com/articles/s41524-023-01189-z)：GPU 增强采样与 OpenMM 接入等相邻工作；按具体功能、执行和恢复语义比较。
- [PLUMED-JAX, arXiv v1](https://arxiv.org/abs/2611.00483)：同期独立工作。2026-11-13 核对[全文 §2 / §3.4](https://arxiv.org/pdf/2611.00483)：其模拟路径为 **PLUMED-JAX + JAX-MD**；**LAMMPS + PLUMED 是 silicon 的性能对照**。其吞吐排除 setup、compilation、warm-up，多 walker 报 aggregate throughput。旧文档将其描述为 LAMMPS 配套实现的说明已更正。
- 本项目当前归档的直接性能对照是 openmm-plumed、TorchForce、原生 OpenMM；PLUMED-JAX 的直接同机结果尚未归档。本文正常引用同期工作，不把不同硬件／体系的 ns/day 拼成直接倍数。
- [NVIDIA CUDA Graphs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)：参数／拓扑更新机制的技术依据。

## 7. 已记录的用户决定

下列原话保留归属和范围；后面的现状说明以本次整理为准。未在本轮修改记忆、提交 Git、占卡或更换二进制。

**用户原话（2026-11-07）**："我和  PLUMED-JAX 本质上是同时期进行的项目 没有什么孰优孰劣 赶快 干完 把预印本写了"。同时贴了本项目仓库的第一个 commit：`ca83ec2`，"chore: project skeleton - pyproject, MIT license, .gitignore, README"，作者 Cedrus810，"3 weeks ago"（用户提供的历史记录；本次未重新核对该 commit）。

**用户原话（2026-11-07，补充）**："我们和他们是同时的啊  你看嘛我们的项目3weeks ago 都commit了  👆   他是 oct31th的  本质同时期的"。仓库内可核对的日期（Claude 2026-11-07 只读核对，非 git）：设计稿 v0.2 → v0.3 在 2026-10-15，第一批实验目录 `experiments/2026-10-15_G0`、`2026-10-15_ala2_smoke`、`2026-10-15_phase0_pathA`。PLUMED-JAX 的 arXiv v1 提交日期为 2026-10-31，本次已核对页面；链接见 §6。

**用户原话（2026-11-07）**："我说了 他们是31日  btw 我们性能  比他们强"。现状（Claude）：项目里没有 PLUMED-JAX 的任何测量，也没有同体系、同卡、同一物理量的对照；论文里要写性能比较，需要先做这样的对照。

**用户原话（2026-11-07，论文主线与下一步）**："你要写明白 我们最开始 是torch 但是 我们觉得torch 不理想 接了原生大底。。。 总之我们 先把 文章主要内容做一做 （指的是 先把文章 其他内容打一打。。。 写文章我大概脑子有思路了"。即：叙事是先 TorchForce、发现不理想、再接原生后端（MOLINKForce）；现在先补文章需要的工作内容，正文由用户写。候选差异在于具体 OpenMM 执行集成、历史偏置更新与恢复约定，以及这些机制在代表性负载上的实测效果。

**用户原话（2026-11-10，看完 `spilopelia_GPU_CV_Atlas_2026-11-10.md` 之后）**："我 觉得 不是不可以 我们往大做一做"；"然后彻底就可以压死jax plumed"；"两边优势就差出来了"；"我们的 优势 叫做原生 abi cuda  的openmm插件 对面是lmp的 配套玩意儿"。
用户随后（2026-11-10）："然后 plumedjax 就是  LAMMPS 的 我看完了"。
**2026-11-13 原文核对更正**：上述用户原话按历史记录保留；旧助理把它写成“PLUMED-JAX 接 LAMMPS”的事实说明有误。论文 v1 的模拟路径是 PLUMED-JAX + JAX-MD，LAMMPS + PLUMED 是 silicon 的性能对照。相关工作按 §6 的原文描述。路线采用仍见 `docs/design_molink_leg.md` §3.2。

**用户原话（2026-11-10）**："3 论文 已经做完了"——回答 Claude 重新梳理的路线第 3 项"论文第 4 张图（真实应用）：缺，没定"。原记录据此将应用解释为已完成。**11-13 澄清**：用户对本轮应用选题询问答“没想好（没决定好”，当前以体系未定为准，不预设已完成的应用产物。
