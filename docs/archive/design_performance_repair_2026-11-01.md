# openmm-ES 性能问题挖掘与修复设计

日期：2026-11-01。状态：**设计提案，未开工；本轮只新增本文档，不修改代码、不启动模拟或性能作业。**

目标：在相同 CV/Bias 定义、数值精度、更新时序和恢复保证下，降低实际 `Job.run()` 的单位步成本，给出可复核的瓶颈归因、修复收益及适用范围。

## 1. 基准、已有工作与边界

总体架构仍以 [v0.3.1](../OpenMM_ES_Plan_v0.3.md) 为基准；数学与时序服从 [physics contract](physics_contract.md)，通信与恢复服从 [esc.v2](protocol.md)。本文是性能施工提案，不替代这些契约，不代表用户已批准其中的架构变更。

2026-10-30 用户已允许源码构建、项目内运行 openmm-plumed 对照；此项新决定见 [对照报告](../experiments/2026-10-30_openmm_plumed/RESULTS.md)，覆盖旧设计中“PLUMED 不进入性能对照”的范围限制。保留原设计文件，不在这次替用户重写历史决定。

生产环境 `openmm_dev` 固定，不安装、升级或替换包；不用 `torch.compile`，不提前实现 PythonTorchForce/JAX adapter。4090/5090 为目标性能验收硬件；2080 Ti 用于开发诊断，3090 结果用于定位与反例。新的远端作业需在后续获准执行时按可用资源安排，本次不占卡。

工作区有多批未提交修改。后续对照以**当前工作树的明确快照**为起点，不能把 git HEAD 当成当前“改前”；不覆盖已有实验、日志或 before 文件。以下结论来自本次读取的代码和已有报告，没有新测量。

## 2. 已有证据如何改变优先级

| 观察 | 证据与范围 | 本方案的处理 |
|---|---|---|
| 简单 CV 的成本主要不随体系规模增长 | [10-28 账本](../experiments/2026-10-28_perf_ledger/RESULTS.md)：5090 mixed，路径 A φ/ψ 原始额外成本约 0.32 ms/step；DHFR base 0.1414 ms/step，native φ/ψ 额外约 0.0162 | 先拆固定接口成本和图计算，不能只扩大体系就声称解决 |
| 一轮图精简已经完成 | 同一报告：φ/ψ 185→101 kernel，DHFR 路径 A 额外成本 0.3210→0.2458，路径 B 0.6191→0.4844 ms/step；报告记录 237 项回归通过 | 不再把这些改动列成待实现；当前基线需重新测定 |
| TorchForce 有可观的调用成本 | 同一报告：5090/DHFR 平凡 TorchForce 额外成本约 0.1609 ms/step；旧 nsys 中 TorchForce 配置出现每步 3 次 `cuCtxSynchronize` | 这是特定版本/负载的实测参照，不是不可突破的理论下限；同步调用点尚未由源码/调用栈定位 |
| PLUMED 优势判断依赖机器和 CPU 线程 | [10-30/31 对照](../experiments/2026-10-30_openmm_plumed/RESULTS.md)：3090/DHFR，PLUMED ≥8 线程时所有已测 CV 均快于当时的路径 A（4 线程时 coordination 1e5 对仍是路径 A 快，0.59 vs 0.72；2026-11-01 更正）；其 φ/ψ 额外成本约 0.20 ms，路径 A 约 0.33 | 保留失败对照，正式结果比较合理线程配置；不沿用 2080 Ti 上“除 RMSD 外全面更快”的判断 |
| RMSD 历史上是最大单项问题，但实现已变 | 对照中旧版本 RMSD 在 3090 额外约 2.64 ms/step；当前 [rmsd.py](../src/om_sampling/backends/torch/rmsd.py) 已有 repeated-squaring 等权分支，非等权仍用 Jacobi；[10-31 回归日志](../tests/_out/rmsd_squaring_2026-10-31.log) 为 13 passed、1 failed | 旧值证明问题曾存在，不能证明当前仍花同样时间；失败日志不能作为新求解器通过的依据，先闭环梯度状态问题 |
| 今天已有局部修复候选 | [当前 CVSet](../src/om_sampling/backends/torch/cvset.py) 有 POSITION 批量 gather、无 cutoff pair 的分支裁剪；[test_hotpaths.py](../tests/torch_backend/test_hotpaths.py)、[benchmark.py](../experiments/2026-11-01_perf_repair/benchmark.py) 已存在 | `benchmark.log`、`hotpaths_cpu.log`、`targeted.log` 本次读取均为 0 字节；没有完成验证的证据。先验收候选，不重复施工 |

账本的“端到端”是 `integrator.step(N)`，并未覆盖完整 enhanced-sampling runner。PLUMED 报告中的若干“倍数”按额外开销相除；本项目后续必须同时给总时间和额外开销，不能将后者直接称为模拟吞吐提升。

## 3. 静态审计的问题清单

“确认”指代码路径或历史测量已经存在；“待测”指其在当前版本的耗时及优化收益未确认。

| 编号 | 路径与问题 | 已确认部分 | 待验证的修复方向 |
|---|---|---|---|
| P1 | TorchForce 调用、拷贝与同步 | 历史 trace 和平凡 force 对照已有；具体同步来源未闭环 | 同一进程重测 base/native/trivial/真实 CV；按调用数、坐标规模拆分。优先在现有接口内减少重复调用 |
| P2 | RMSD / PATHMSD / SS optimal | 当前等权求解用 30 次矩阵平方，非等权用 10 sweep × 6 rotation；都保留 float64；参考帧/segment 有批量路径 | 分别量化求解、构矩阵、前向/反向成本，验证现有新分支；再考虑进一步减少小 kernel |
| P3 | CVSet 图中 gather/scatter、dtype 转换、拼装 | 已有 fast path；组中心、gyrate、combine、混合 CV 仍有 `.to(dtype)` 与输出拼装；同一 pair 可共享距离 | 对当前 frozen 图计数，缓存真正不可变的 dtype buffer、批量化相同操作；先看总收益上限 |
| P4 | 路径 B 每 CV 一个 TorchForce | `_cv_torchforce` / `PathBMetaD` 为每个轴构造独立 force，COMBINE 子依赖也分别构造 | 测 1/2/3 CV 的增量和共享子图重复成本；现有架构下共享初始化与单个 force 内子图，不能假定跨 force 自动共享 |
| P5 | 边界读数往返和重复计算 | `SegmentRunner._readout` 取全部 positions；`evaluate_cvs` 在 readout device 上以 float64 重算，最后 `.cpu().numpy()`；metric 又计算 Jacobian | 分拆下载、上传、前向、返回及 metric；判断选原子传输与同边界结果复用是否值得做 |
| P6 | 表更新与通信 | `set_values` 将全表转 Python float 列表，再 `updateParametersInContext`；ZMQ JSON 编解码；表随 RESULT 发送 | 测网格规模对 build/encode/decode/copy/commit 的影响；先减少重复构建与转换，之后再考虑新传输表示 |
| P7 | Sidecar 状态增长和长时间成本 | MetaD 保留 hills；OPES `grid_values` 为网格×kernel 求和，更新 Z 有全量/增量循环；checkpoint 要复制并序列化状态 | 用已有 CV 序列和历史状态离线重放，量化 update、checkpoint、恢复随历史增长的曲线 |
| P8 | NFS 与多 walker 的尾延迟 | MD 每行 flush；checkpoint 写临时文件、rename、枚举/清理旧文件；Sidecar 日志已在 shm 且后台镜像；strict 更新与联合 checkpoint 有 barrier | 测普通段/更新段/checkpoint 段的 p50/p95/p99，以及最慢 walker；不重复提出“把 Sidecar 搬到 shm” |
| P9 | 大 pair / segment 的扩展性 | pair 是完整固定集合，cutoff 目前减少贡献不减少 pair 距离计算；SS 同样先处理全部 segment 后 mask | 先做固定集合图优化和内存测量；邻居表另设准入门，不将 mask 等同稀疏算法 |

注意：`SidecarClient.wait` 的 0.5 s 是 socket poll 的最长等待参数，消息可提前唤醒；不能据此认定每次 RESULT 固定多等 0.5 s。需要用实测到达/处理时间定位。

## 4. 测量设计：三层账本

### 4.1 统一计量口径

分别交付以下三层结果，不互相替代：

1. **模块层**：frozen TorchScript 的 CV/Bias forward、坐标 VJP、CUDA Graph replay；固定帧、固定输入驻留位置，记录 kernel、scalar readback、临时显存。现有 benchmark 的 synthetic DHFR 大小缓冲只属于这一层。
2. **积分层**：相同真实 System/Integrator 下的 `step(N)`；base / native / trivial TorchForce / 路径 A / 路径 B / PlumedForce。外层同步只在计时块前后，不每步加人为同步。
3. **作业层**：统一 `Job.run()`，包括读数、Sidecar、提交、日志、checkpoint、关闭/最终镜像。分别报告冷启动、稳态、正常结束与故障恢复；稳态主结果必须跨多个 checkpoint 和镜像周期。

记 N 为完成的 MD 步数，B 为读数次数，U 为更新次数，C 为 checkpoint 次数。用下式帮助定位，而非把重叠的子阶段时间强行相加：

`T_job ≈ T_start + T_step + B·C_readout + U·C_commit + T_wait_exposed + T_checkpoint + T_logging_exposed + T_close`

Sidecar method 计算可与 MD 重叠，只有暴露在关键路径上的等待进入 `T_wait_exposed`。`step(1)` 的 D1 部分已在积分时间中，不可重复记账。用作业总墙钟和互斥的 MD 区间核对分解，剩余 residual 单独报告；重叠线程的 service time 另列。

性能统计：配对的总 ms/step、额外 ms/step、ns/day、总时间 speedup；边界/提交/checkpoint 的 p50/p95/p99、暴露等待占比；CPU time、GPU busy/idle、同步次数和拷贝字节；峰值 VRAM、RSS、pending/outbox 大小、状态文件大小和恢复时间。小样本不足以稳定估计 p99 时保留原始分布并标“未充分估计”。

### 4.2 最小矩阵及扩展条件

首轮以 DHFR 23,558 原子为主，mixed、现有积分器/PME 参数固定，CUDA Graphs on；只用少量 graphs off 做诊断。

| 层级 | 首轮选择 | 扩展条件 |
|---|---|---|
| 模块 | φ/ψ；POSITION 1/32 分量；coordination 900/10k/约100k 对；RMSD 159 CA；ALPHARMSD drmsd 154 segments | 单独保留 unequal align/displace、PATHMSD 多帧、SS optimal 的正确性/捕获探针；时间线指向它们时做规模扫描 |
| 积分 | base/native/trivial、路径 A φ/ψ与RMSD、路径 B φ/ψ；主要候选加自己的真实 CV case | 首轮找出主瓶颈后，Src 56,627 原子仅复验两项主收益及一个对照，不铺开全组合 |
| 作业 | 静态路径 A，strict WT-MetaD，strict OPES；固定 segment/update/checkpoint 网格 | 涉及读数/统计通路时加 eABF 和 string metric；涉及协议/资源时加 2/4 walker；async 单独统计 lag |
| 历史增长 | MetaD/OPES 已有样本序列的原始前缀及可恢复状态 | 按实际长度分位点测 service time、快照、恢复；不伪造 hills 或删历史换速度 |

首轮 runner 采用现有配置中的合法网格；读数 stride 另做 n=1/10/100/500 的成本敏感性分析。**不同 stride 改变采样/统计协议，属于不同负载，不能算修复 speedup**；真实 before/after 保持 n、update_stride、checkpoint_every 和总步数完全相同。

PLUMED 对照使用项目内已有 portable build，固定构建选项、CPU 核数/绑核、线程数与相关环境变量。至少保留单线程、合理多线程两组，所有选优试验计入调参成本；用合理多线程组作主对照，不能挑最慢者。coordination 使用与本项目定义匹配的输入（已有报告指出需要 `NOSTRETCH`），先同帧核对能量与力。它不自动覆盖本项目 quintic cutoff 或所有 SS/PBC 特例。

### 4.3 重复、归因与证据留存

- 每次正式候选对照：相同体系快照/种子、预热排除初始化与 graph capture；10 轮内随机轮换候选和基线，以轮配对 bootstrap 95% CI。初始可沿用 2000 steps/块；噪声和预热稳定性不合格时再定向调整。
- profiler 仅用于短窗口归因；正式吞吐在 profiler 关闭时测。记录 profiler 自身扰动，不把 nsys 下的 365 µs 与普通计时直接拼成精确分账。
- 首先重现当前版本的 base/native/trivial 差异；同设备确认，不能拿旧 5090 数值减新 3090 时间。
- 记录 hostname、实际 runtime hostId（若由 App 调度）、GPU/CPU、驱动、库版本、编译器/PLUMED 构建、线程、平台精度、graphs、CV 定义和原子数、系统/参考文件路径、运行命令、工作树改动与源文件快照。身份沿用显式字段/版本，不引入 hash。
- 工件写入新的 `experiments/<执行日期>_perf_<阶段>/`：manifest、逐轮原始数据、stage timings、配置、源快照、有限 profiling trace、RESULTS。现有 `2026-11-01_perf_repair/` 保留，不追加覆盖来补写历史结果。
- 对 baseline/candidate 各跑一遍明确的单进程计量条件；避免多个测量 Context 常驻导致显存/缓存偏差。确需同时驻留则记录并对称设置。

## 5. 修复设计与取舍

### R1：先验收已有候选，再压缩确定的重复图操作

入口：[CVSet](../src/om_sampling/backends/torch/cvset.py)、[BiasSet](../src/om_sampling/backends/torch/biasset.py)、[hotpaths 回归](../tests/torch_backend/test_hotpaths.py)。

先对当前 POSITION/pair 候选与其保存的 before 源码比较值、VJP、scalar readback、frozen 捕获及实际 TorchForce 调用。现有 microbenchmark 没有覆盖整个 SecondaryBlock 的 before/after，也没有覆盖真实 runner，不扩写它的证明范围。

后续仅针对 profiler 中高占比的 immutable buffer cast、重复 gather/scatter 和同类 CV 的拼装做局部优化。float32/float64 buffer 的预备要保持各自精度；不能整体下调 float64 RMSD 或边界读数来过性能门。混合 CV、COM、combine 保留通用路径。

验收：现有数值阈值不变；frozen 模块在变坐标/变盒后 replay 消费新输入；实际 PathABias/PathBMetaD 通过。kernel 数降低只是解释，真实积分/作业总时间才决定是否采用。

### R2：RMSD 求解器按数学分支验收

入口：[MSDBlock、segment_msd 与求解器](../src/om_sampling/backends/torch/rmsd.py)、[SecondaryBlock](../src/om_sampling/backends/torch/secondary.py)。

先测当前 repeated-squaring 分支，确认源码注释中的优化是否在 frozen TorchForce 下兑现。等 align/displace 权重允许在最优旋转处冻结旋转导数；非等权分支仍需旋转响应，不能直接套等权 shortcut。PATHMSD 的多参考帧与 SS 的多个 segment 分别计量。

已有回归失败需先处理：`rmsd_squaring_2026-10-31.log` 中 `test_rigid_motion` 在直接 `.numpy()` 时发现输出意外要求梯度。当前 `lowest_eigvec4` 的注释说明已为 TorchScript profiling executor 的状态问题增加独立 scripted solver 与 no_grad/clone；本次未找到与该处理对应的后续通过记录。因此先在当前源码复验“先用 requires_grad 输入调用，再用普通输入调用”的序列及 frozen/graph replay，确认梯度停止和输出状态都正确；不能只在测试末尾加 `.detach()` 掩盖问题。历史失败不等于已证明当前源码仍失败。

探针包含刚体运动、一般变形、接近零 RMSD、近简并特征值、退化几何、不同权重与 PBC whole-chain。等权分支测特征残差/正交性及能量力；非等权保留响应项的独立对照。病态输入若不在支持域，显式定义失败行为，不能返回有限但错误的力。

进一步候选按风险递增：构矩阵/旋转计算批量化与减少临时张量 → 更少 kernel 的求解实现 → 局部融合算子。不得只减少 squarings/sweeps、不检查残差就宣布加速；不得用会主机同步的 `torch.linalg.eigh` 替换来破坏捕获。保留当前求解器作对照，未通过的分支不启用。

### R3：边界读数与 metric 的成本收敛

入口：[PathABias / SegmentRunner](../src/om_sampling/runtime/openmm_torchforce.py)。

第一个候选是从已下载的 State 中只选择相关原子，再上传紧凑坐标，使用初始化时建立的 local index 映射；这只能减少 H2D 和局部计算，**不会消除 `getState` 的全坐标 D2H**。需要显式覆盖 COM/reference/SS/虚拟粒子与 eABF 的 aux，不能遗漏依赖。

第二个候选是同一边界将 CV 值与 metric 求导所用的输入/前向共享，最后仅返回 CV 和小的 d×d metric。若改在 GPU 计算质量加权收缩，必须单独验证归约精度。不能把 float64 CV readout 替换成 mixed 平台 `getCollectiveVariableValues` 后仍声称同一协议：这会改变 hill 中心和后续历史。

跨边界缓存必须由完成 step、positions/box 及参数变更正确失效；初期只做单次 `_readout` 调用内复用，不引入跨步缓存。

### R4：减少表、状态与日志的重复成本

入口：[set_values](../src/om_sampling/runtime/openmm_torchforce.py)、[metad](../src/om_sampling/sidecar/methods/metad.py)、[opes](../src/om_sampling/sidecar/methods/opes.py)、[state_store](../src/om_sampling/sidecar/state_store.py)。

先缓存网格几何/points、减少同一 full table 的无效重复转换、定位 Z 更新与 checkpoint 复制。OPES 求和顺序和 merge 判据敏感，任何向量化都先重放并比较每次 merge/height/Z；不同结果不能以“只是性能”解释。

保留规范 hills/kernel 状态、每条已接受统计、原子提交和联合 checkpoint。日志缓冲只有在 checkpoint/退出/崩溃恢复的可见性与截断契约明确后才能采用。当前已经有 open file、shm 日志和后台镜像，先测剩余开销，不照旧方案重复改。

二进制数组传输、增量表、增量 checkpoint 均是第二阶段候选：需要 schema/version、可靠重放、完整旧状态读取与溢出/丢包行为，不能直接改 esc.v2 的 JSON 表示就上线。异步只合并允许跳过的 RESULT 版本，不丢 hill、统计或控制消息。

### R5：固定接口成本的条件性路线

若 trivial floor 仍是主成本，继续打磨小 CV 图的收益有限。按下式排序：某部分占总时间 f，理想消除的最大总 speedup 为 `1/(1-f)`。预估总收益不足 5% 的项目默认延期，除非同时修正确性/捕获缺陷。

可选实验：对少数简单 CV 用现有 `setOutputsForces` 输出解析力，避免 autograd 的全梯度中间分配；它仍支付插件调用/拷贝，必须确认输出形状、单位、符号和 global parameter 导数契约。优先做一个有限支持域的 prototype，不能全库改写。

路径 B 多 CV 合并**不是现有接口上的小修**：一个 TorchForce 的标量能量不能直接充当多轴 CustomCVForce 输入，模块也不能接收任意热更新表。若此项成为瓶颈，单独提交 adapter 设计，解决表内插、热更新、版本切换、恢复和 D1 时序后再开工。

插件同步优化须先用调用栈/匹配版本源码确认冗余同步与 stream 依赖。只在项目内隔离构建、显式加载，不覆盖生产环境；同步不是可以直接删除的等待。此路线、新 CV 原生路由、自研 CUDA/Triton 内核均不作为首批默认实现，达到测量门后再单独评审。

### R6：稀疏 pair / segment 另设门

只有大 pair/segment 计算或显存已主导时才进入。严格有界 cutoff 之外仍有非零贡献的函数不能做 exact pruning；不得新增 cutoff 改 CV 定义后称等价优化。

邻居表若开发，需同时证明 skin、每步位移监测、盒子/粒子重排失效、固定容量溢出拒绝与重建、冻结图捕获及恢复一致性。只在段边界重建不足以保证段内不漏 pair。第一批继续用完整固定 pair 集作为 oracle。

## 6. 实施顺序、预算与验收门

以下预算是后续执行的建议上限，不是本次已释放的作业额度。每一阶段先出证据再释放下一阶段；只扩展出现明确瓶颈的分支。

| 阶段 | 工作与交付 | 预算上限 | 出门条件 |
|---|---|---|---|
| S0 基线冻结 | 当前源快照、已有候选盘点；补齐其数值/捕获验收；同机重测 base/native/trivial/A/B 与当前 RMSD；最短代表性 trace | 目标 GPU 30 min，开发诊断另记 | 每个数字能定位版本和配置；当前候选成功/失败明确；未复现不进入定向重写 |
| S1 完整成本 | 三层账本，边界/更新/checkpoint 分账；离线历史增长曲线 | GPU 30 min；CPU 离线先限 30 min | 列出前 3 成本、占比、可省上限；未解释 residual >总时间 5% 时只补测量，不据此归因 |
| S2 局部修复 | 按收益排序实施 R1/R2 中必要项及 R3/R4 的已证实瓶颈；每项独立 before/after，最多先做 2 项 | 每项 GPU 30 min | 正确性门通过；主负载总时间改善达到采用门，反例保留 |
| S3 目标硬件确认 | 4090/5090、DHFR 主结果；Src 复验；PLUMED 合理线程/native 对照；完整 runner 与相关恢复 | GPU 60 min | 收益范围、回归、资源增长、恢复语义报告完整；不存在的优势如实记否 |
| S4 架构分支 | 仅在固定 floor/扩展性仍主导时评审 R5/R6 | 不预留 | 单独设计、预期上限、维护代价和授权明确后才施工 |

**正确性门 C：** 按触及的组件运行现有 CPU、PLUMED、GPU、crash 分组及少量有意义的边界/反例。保留原阈值，覆盖 eager/script/frozen、graphs on/off、变输入 replay、PBC/盒子、能量和坐标力，必要时检查 global parameter 导数。以 [VALIDATION](VALIDATION.md) 为检查入口，不为文档修改跑数值测试。

**时序与恢复门 H：** D1 hill b 在 b+1 生效、segment/update 网格、版本号、队列背压与联合 checkpoint 不变。对同一新实现验证 strict 连续运行与 crash/resume 的既有 bitwise 保证；不要求浮点重排后的新旧实现长期轨迹 bitwise 相同。若改归约导致数值变化，额外做同输入逐步 replay，区分数值等价与轨迹分岔。async 只检查其定义的无丢失、lag 和恢复，不能要求与 strict 一致。

**性能采用门 P（建议）：** 主负载总作业时间降低至少 10%，且配对 95% CI 支持正收益；预注册的代表性对照总时间回归超过 3% 时解释并分流，不能默认启用。收益小于 10% 但具有明确捕获/正确性价值的修复，可独立采用，但不记为主要性能成果。CI 不足以判断时只对争议 case 增补到最多 20 轮，再判不确定，不无上限重跑。

**科学边界：** C/H/P 通过建立工程正确性、恢复及性能证据，不自动建立真实分子 FES/态人口收敛。若候选改变 precision、stride、force 更新频率或 async 语义，则退出等价性能修复范围，另立方法验证。保持语义的局部优化也不能靠长期轨迹恰好相近替代局部能量/力与 replay 验证。

## 7. 执行后的交付与回退

每个修复独立报告：触发负载、根因证据、改动范围、当前基线、同条件收益与 CI、反例/未通过项、资源代价、恢复检查及回退方式。测试通过、microbenchmark 加速、真实积分加速、完整作业加速分别列出。

局部数学 fast path 保留通用参考分支；新 adapter/传输表示默认不启用。若 backend 或状态表示影响续跑，增加显式执行版本字段与兼容检查，不能让旧 checkpoint 悄悄跨实现恢复。保留原工件，不用删除历史、放宽阈值或调低 checkpoint 频率来通过验收。

首批建议明确为：**先完成当前 POSITION/pair 与 RMSD 新分支的验收及重测 → 建立完整 runner 成本账本 → 依据总时间占比选择最多两项局部修复。** Path B 融合、插件替换、稀疏邻居表等待相应证据门，不先扩张施工范围。
