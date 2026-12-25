# Spilopelia 整体加速路线：三个比较基准、各杠杆的上限与顺序

制定于 2026-12-06，用于评估在现有 OpenMM + MOLINK 架构下各加速杠杆的理论上限与优先级。

本文只做分析与规划：没有改动代码、环境或任何现有文件，也没有新跑 GPU 作业。标【复算】的数字来自对已存 nsys profile 的重新拆分，脚本见附录 A。本文与 `ROADMAP_v2_2026-11-29.md` 不冲突：那边是交付顺序，这边回答"加速的空间在哪、各有多大"。

数字来源标记：【实测】项目已有记录；【复算】本次从已存 profile 拆出；【估算】按公式或构成推算，未测；【文献】已核对出处。

## 0. 结论

1. **主展示负载（PTP1B G2）上没有 50×。** openmm-plumed 475 µs/步，原生 225，纯 OpenMM 207。把 CV 和偏置的成本清零也只能到 2.3×，现在是 2.11×。剩下的全部空间是每步 18 µs，占 8%。
2. **50× 只能来自换比较基准。** 三个基准各有上限：对 CPU 端的 CV（重 CV，SERT 已有 141×）、对每纳秒墙钟（引擎，上限约 2.2×）、对"到答案的时间"（方法，空间最大）。
3. **每纳秒墙钟的大杠杆是减少步数，不是把力算得更快。** 复算两份 5090 profile：PTP1B 每步约 40% 的时间花在第一个力内核启动之前，力计算只占 OpenMM 内核时间的 44.5%（§2）。所以排第一的是氢质量重分配加 4 fs 步长【估算 ×2】，多时间步长（MTS）只能再给一成左右，且只对重 CV 值得做。
4. **对 PTP1B 这类问题，墙钟不是瓶颈。** 900 ns 的结果是往返 3 / 1 / 1（每 6 条）。参考论文里 Anton 2 跑了 2.6 ms，open→closed 是 0 次（数值未核）。墙钟快 50× 买不到答案，方法才行。

## 1. 现在的账

| 负载（RTX 5090，CUDA mixed） | 纯 OpenMM | 原生 | openmm-plumed | 比值 |
|---|---:|---:|---:|---:|
| PTP1B G2 二维 OPES，从头跑 200k 步 | 207 µs/步 | 225 µs/步 | 475 µs/步（1 线程） | 2.11× |
| PTP1B G2，50 ns 成熟偏置态 | 约 207 µs/步 | 约 228 µs/步 | 未测 | — |
| PTP1B C3 + OPES（55k 步作业） | — | 243.0 µs/步（异步） | 708 µs/步 | 2.92× |
| PTP1B composite（两张表 + 墙） | — | 272.8 µs/步 | 473 µs/步 | 1.73× |
| DHFR 二维 WT-MetaD | 1,220 ns/天 | 1,098 ns/天 | 579 ns/天 | 1.90× |
| SERT 二维 OPES（水合 CV） | 0.515 ms/步 | 0.679 ms/步 | 96.2 ms/步（16 线程） | 141× |

均为【实测】，出处见 `TECHNICAL_REPORT.md` §6。SERT 的 141× 是配置级对比：原生用邻居表筛选，openmm-plumed 用矩阵 action 重建水合。同体系上 TorchForce 是 0.648–1.409 ms/步（PTP1B C1–C5），原生比它快 2.9–4.5×。

G2 比纯 OpenMM 多出的开销的去向。从头跑是 225 对 207，多 18 µs/步；50 ns 成熟态约 228 对 207，多 21 µs/步。下表的分项在 50 ns 态测得，每 500 步一个边界：

| 项 | 每边界 | 摊到每步 |
|---|---:|---:|
| 等 Sidecar | 1.1 ms | 2.2 µs |
| 换表 | 0.36 ms | 0.7 µs |
| 读数 | 2.1 ms | 4.2 µs |
| checkpoint（每 10,000 步 4.7 ms） | — | 0.5 µs |
| 小计 | | 7.6 µs |
| 未拆分：每步关键路径上的原生内核，及其与 OpenMM 力内核的争用 | | 10–13 µs |

## 2. MD 地板的构成

### 2.1 数据

【复算】三份已存 profile，都是 RTX 5090：

| profile | 体系 | 内容 |
|---|---|---|
| `experiments/2026-11-10_molink_perf/<rtx5090-run>/base.sqlite` | DHFR，23,558 原子 | 纯 OpenMM，无偏置 |
| `experiments/2026-11-24_layer_streams/nsys_async/async0/v1_C1/prof.sqlite` | PTP1B，48,652 原子 | C1（最轻的一层）+ 异步 MOLINK |
| `experiments/2026-11-27_boundary_perf/out/nsys_G2/timeline.txt` | PTP1B | G2 普通步的时间线 |

步界取相邻两次 `integrateLangevinMiddlePart1` 的起点，跳过前 200（DHFR）或 300（PTP1B）步。普通步指该步没有邻居表重建。

| 每步，中位数，µs | PTP1B | DHFR |
|---|---:|---:|
| 普通步墙钟 | 191.1 | 129.4 |
| GPU 忙碌（所有流的区间并集） | 187.0（98%） | 121.4（94%） |
| 积分 + 约束（第一个力内核之前的第一段） | 54.1 | 44.6 |
| 邻居表排序（第一个力内核之前的第二段） | 29.1 | 23.5 |
| 邻居表重建 | 每 3.51 步一次，每次多 89 µs | 每 5.61 步一次，每次多 51 µs |
| 内核发射数 | 38 | 32 |

内核时间求和，只算 OpenMM 自己的内核：

| 类别 | PTP1B µs/步 | 占比 | DHFR µs/步 | 占比 |
|---|---:|---:|---:|---:|
| 邻居表（排序 + 重建） | 80.0 | 33.6% | 50.3 | 27.1% |
| 非键直接空间 | 52.6 | 22.1% | 31.0 | 16.7% |
| PME | 45.6 | 19.1% | 50.1 | 27.0% |
| 约束（SETTLE + SHAKE，位置和速度各一次） | 34.8 | 14.6% | 30.8 | 16.6% |
| 积分（三段 + 去质心动量 + 清缓冲 + 随机数） | 17.4 | 7.3% | 11.7 | 6.3% |
| 成键 | 7.7 | 3.2% | 11.4 | 6.2% |
| 力计算合计（非键 + PME + 成键） | 105.9 | 44.5% | 92.5 | 49.9% |
| 簿记合计（邻居表 + 约束 + 积分） | 132.2 | 55.5% | 92.8 | 50.1% |

PTP1B 无偏步按 207 µs 算的近似构成：第一个力内核之前约 83 µs（40%），邻居表重建摊销约 25 µs（12%），其余约 99 µs（48%）才是力计算。

### 2.2 这些数字说明什么

1. **力计算不到一半。** PTP1B 的 OpenMM 内核时间里 55.5% 是簿记。G2 时间线里，积分加约束一段是 10 个串行的小内核，合计 51.4 µs。
2. **积分加约束这段基本是每步固定成本。** 原子数翻倍（DHFR 到 PTP1B），它只从 44.6 涨到 54.1 µs。
3. **GPU 在普通步里 94–98% 的时间都有内核在跑。** 发射空档不到 2–6%，整步 CUDA Graph 没有收益。
4. **PME 藏在非键下面。** 两条流并行，PTP1B 的 PME（45.6）比非键（52.6）短，把 PME 放到慢频省不出墙钟。DHFR 反过来（50.1 对 31.0），能省的只有 PME 相位超出非键加成键的那部分，上限约 1.09×。
5. **簿记只有改 OpenMM 本体才动能减。** 本项目能动的是步数：步数减半，簿记和力一起减半。

局限：都是 5090 上的 nsys 追踪（有追踪开销）；PTP1B 那份带 C1 的原生力，但前两段里只有 OpenMM 的内核（内核时间 52.2 µs 对墙钟 54.1 µs）；纯无偏的 PTP1B 没有单独存过 profile。

## 3. 杠杆总表

| 编号 | 杠杆 | 比较基准 | 上限 | 现状 | 代价 |
|---|---|---|---|---|---|
| A1 | 把重 CV 轴当头条数字 | 对 CPU 端的 CV | 已有 141×（SERT） | 数据已在 | 低 |
| A2 | 补 SERT 原生全对模式计时 | 同上 | 把 141× 拆成"算法收益 × GPU 收益" | 未测 | 低 |
| B1 | 氢质量重分配 + 4 fs 步长 | 每纳秒墙钟 | ×2 | 未做 | 低到中 |
| B2 | MTS：CV 力分频 | 每纳秒墙钟 | SERT 类 1.22×（k=4），G2 1.06× | 1122-01 挂着 | 中 |
| B3 | MTS：PME 分频 | 每纳秒墙钟 | PTP1B 约 1.0×，DHFR 最多 1.09× | 未做 | 不建议单做 |
| B4 | 同频 composite 合并成一个 MOLINKForce（V1.1-3） | 每步 | composite 作业约 −22 µs/步 | 未做 | 中 |
| B5 | 边界读数减负（V1.1-4） | 每步 | G2 最多 −4 µs/步 | 未做 | 低 |
| B6 | 原生内核融合（KERNELCRAFT） | 每步 | 未拆分的约 10 µs/步的一部分 | molink 有线索 | 中 |
| B7 | 不建表，直接对 OPES kernel 求和 | 每步与通用性 | G2 约 −0.7 µs/步 | 未做 | 中 |
| C1 | 多 walker 跨节点 | 到答案的时间 | 往返次数约 W× | 未测，用户 10-16 定"暂不做" | 中 |
| C2 | OPES_EXPANDED | 同上 | 绕过"往返不够" | 第一版已有 | 中 |
| C3 | OPES_EXPLORE | 同上 | 探索阶段用 | 第一版已有 | 低 |
| C4 | 读数即观测 | 同上 | 取决于找到什么 | 未做 | 低到中 |
| C5 | 加权系综 / AWE | 同上 | 稀有事件的速率 | 未做 | 大 |

上限除注明外均为【估算】。

## 4. 各杠杆的要点与验收

### B1. 氢质量重分配 + 4 fs 步长

**为什么排第一。** §2 说明每步过半是簿记，簿记只随步数走。步长从 2 fs 到 4 fs，每纳秒的步数减半，墙钟、簿记、力、CV 全部减半。平衡态的构型分布与质量无关（统计力学的基本结论），所以 OPES 重加权得到的 ΔG 不受影响。动力学（扩散、跃迁速率）会变：有工作报告，长步长的氢质量重分配会拖慢蛋白–配体识别过程【文献 2】。方法本身见【文献 1】。

**现状。** OpenMM 8.5.2 的 `ForceField.createSystem` 有 `hydrogenMass` 参数，把成键重原子的质量转给氢（已读源码核对）。PTP1B 现在用 `openmm_xml` 加载建好的 `system.xml`（amber99sbildn + tip3p，8.0 nm 盒，48,652 原子）；`experiments/2026-11-22_ptp1b_system/` 下没有留构建脚本。

**做法。**
- 体系：两条路。找到原构建脚本加参数重建；或对现有 `System` 按拓扑的成键关系做同样的质量搬移。后者不改变任何力和能量（质量不进力求值），最容易核对。
- 节奏参数改成以时间表达。现在配置以步计数：`pace: 500`、`segment_steps: 500`、`checkpoint_every: 20`。2 fs 下 500 步是 1 ps；换 4 fs 后要写 250 步才是 1 ps。不改的话 OPES 每皮秒的沉积次数减半，偏置的收敛行为跟着变。建议配置接受 ps 写法，由运行层按步长换算。
- 质量和步长进运行身份。

**验收。**
- 同一构型下能量和力与原体系逐位相同。
- 解析体系（double well、Muller–Brown）上给定物理时长的分布和自由能面与 2 fs 对照。
- PTP1B 短跑在 4 fs 下稳定，特别是带墙（`kappa` 5000）和从成熟 OPES 偏置态续跑时不出现 NaN。
- 5090 实测 ns/day。
- 与对照后端比较时，对照也用 4 fs。

**风险。** 偏置刚度可能限制 4 fs 的稳定性，要实测。体系变了，已有 900 ns 的轨迹与新体系不是同一个哈密顿量下的对照。

### B2 / B3. MTS

**现状。** OpenMM 8.5.2 有 `MTSLangevinIntegrator`（BAOAB-RESPA），按 force group 给求力频率；文档字符串的例子就是"倒空间非键每 4 fs 一次，其余每 2 fs"【文献 4, 5】。`PathA*` 和 `PathB*` 各类都已接受 `force_group`，`api.Job` 目前只建 `LangevinMiddleIntegrator`。

**上限公式：** 省下的是 (1 − 1/k) × 慢力在墙钟里的占比。

| 场景 | 慢力占比 | k=4 | k=8 |
|---|---:|---:|---:|
| G2 的 CV 力 | 8% | 1.06× | 1.07× |
| SERT 的水合 CV（0.679 对 0.515 ms/步） | 24% | 1.22× | 1.27× |
| PTP1B 的 PME | 约等于 0（被非键盖住） | 1.00× | 1.00× |
| DHFR 的 PME | 10.8%（PME 相位 56.4 减去非键加成键 42.4，再除以普通步 129.4） | 1.09× | 1.10× |

**结论：只为重 CV 做 MTS**，也就是 `ROADMAP_v2` v2.0-A 的 SERT 水桥。PTP1B 的轻 CV 和 PME 分频都不值得单独立项。

**验收。** 按 v2.0-A 已定的顺序：解析体系先用同一 MTS 积分器的全频（k=1）对齐现有基线，再试 k=2、4；先用固定偏置隔离分频误差，再开 OPES。force group 布局、k 和积分器参数进运行身份。对照后端用相同频率。

### B4–B7. 剩下的每步开销

这四项合起来针对的是 G2 那 18 µs 和重负载下更大的余额，属于收尾，不改变量级。

- **B4 composite 合并。** 实测 composite 比 C3 每步多约 22 µs（两个额外的原生力）和约 20 µs（第二张表的边界工作）。同频分量合并后，前一项可省。
- **B5 读数。** G2 读数摊到每步 4.2 µs。保持 float64 读数合同，原子子集传输要重测后再决定。
- **B6 内核融合。** molink 侧测得：PTP1B C2 的 20 个二面角/三角行，ost_geom_bias 每步加成 19.1 µs，KERNELCRAFT 融合算子 8.2 µs（5090，待独立复测）。G2 时间线里原生内核与 OpenMM 的 FFT 同时驻留，少占 SM 时间就是少争用。这类改动受逐位约束。
- **B7 直接对 kernel 求和。** 换表现在只占 0.7 µs/步，速度上不值得做。它的价值在别处：没有表和样条，1D、3D、周期表、`OPES_EXPLORE` 不需要各做一套 GPU 建表（V1.1-2 的建表部分可以不做），维数高了也不受网格规模限制。它与表路径不逐位相同，要作为新模式进运行身份。

### A1 / A2. 把重 CV 轴当头条数字

**规律。** 比值是 (T_MD + T_CV,CPU) / (T_MD + T_CV,GPU)。CV 越重，比值越靠近 CV 本身的 CPU/GPU 之比，没有 MD 地板封顶。距离、二面角这类轻 CV 的天花板就是 2.3×。

**已有。** SERT：原生 0.679 ms/步，openmm-plumed 96.2 ms/步，141×。

**缺口。** 这是配置级对比。DHFR 上量过水合的全对与邻居表：全对 +0.142、邻居表 +0.058 ms/步，算法收益 2.4×。SERT 没有原生的全对计时。补一条，就能把 141× 写成"邻居表算法 A× GPU B×"。按 DHFR 的比例猜 GPU 那一项在几十倍【估算】，以实测为准。

### C1. 多 walker 跨节点

**现状。** 多 walker OPES（`WALKERS_MPI` 语义）已实现并与 PLUMED 对拍通过。启动器 `run_walkers` 在本机起子进程，端点是 `ipc://`。`protocol.md` §1 写明协议不依赖 IPC，但跨节点 `tcp://` 没测过。用户 2026-10-16 定"暂不做"，当时的理由是没有做跨节点实验的机器。

**需要做什么。** `tcp://` 端点的协议测试；远端 walker 的启动方式；联合 checkpoint 在 NFS 上的续跑；崩溃测试。

**说清楚它是什么。** W 个 walker 用 W 张卡。往返次数随墙钟约 W×，算力开销也是 W×。它是用机器换等待，不是省机器。

### C2 / C3. 不等往返的方法

- **OPES_EXPANDED。** 沿扩展 CV 给 ΔG，不依赖构象往返，正对着"open→closed 只有 1/3"这个问题。第一版已有（伞线 ECV），确定性和短验证通过；长采样和目标卡计时没做。扩展 CV 选不全会有迟滞。
- **OPES_EXPLORE。** 原文的定位是以收敛速度换探索：快速逃离亚稳态，但给出准确的自由能估计可能要长得多的时间【文献 3】。所以它只适合第一阶段（发现状态和 CV），之后换 OPES_METAD；composite 的分量冻结能接这个切换。第一版已有。

### C4. 读数即观测

无偏或弱偏置地跑，同时记录大量候选 CV，离线找慢变量，再决定偏置谁。这利用的是本项目"读数在 GPU 上算"的底子，针对的是 PTP1B 真正的瓶颈（CV 选得不够好）。模型训练按用户 2026-10-20 的决定不进本仓库。几百个 CV 的读数成本要先测。

### C5. 加权系综 / AWE

参考论文用的就是 AWE（数值未核）。它给的是稀有事件的速率，是"50× 在这类方法里算小数字"的那一类。底子有：Sidecar 已经是多 walker 的协调器，二进制 checkpoint 4.7 ms，分段重启的成本可以接受。但它是一个新方法，需要 binning、分裂合并、权重记录和恢复合同，工程量最大。

## 5. 叠加与顺序

### 5.1 50× 的预算

对"今天的 openmm-plumed 单 walker、2 fs"：

| 项 | 倍数 | 性质 |
|---|---:|---|
| 原生对 openmm-plumed | 2.1 | 实测 |
| 4 fs 步长 | 2 | 估算，未做 |
| W 个 walker | W | 墙钟；算力同倍 |
| 方法（CV、OPES_EXPANDED、加权系综） | m | 不确定 |

2.1 × 2 × W × m ≥ 50 要求 W × m ≥ 12。公平对比要注意两点：对照后端也能用 4 fs，所以"原生对 PLUMED"的比值不因步长上涨；重 CV 轴上的比值（SERT 141×）不需要 walker 就超过 50×，但口径是配置级的。

### 5.2 每纳秒墙钟的天花板

4 fs × MTS 上限：PTP1B 轻 CV 约 2.0 × 1.0，SERT 类重 CV 约 2.0 × 1.27。再往上要减簿记，那得改 OpenMM 内核，不在本项目范围。

### 5.3 建议顺序

1. **B1 的设计与解析体系验证。** 改动最小，所有作业都受益。
2. **PTP1B 和 SERT 的 4 fs 短跑**，看稳定性和实测 ns/day。
3. **A2：SERT 原生全对计时**，把 141× 拆账，头条数字换成重 CV 轴。
4. **B2 的 MTS 设计稿**，只服务 SERT 水桥。
5. **方法侧选一件**：跨节点 walker（要用户先解除"暂不做"），或先用现成的 OPES_EXPANDED 在 PTP1B 上短跑。

## 6. 需要用户定的事

1. 跨节点 walker 是否解除 2026-10-16 的"暂不做"。
2. 4 fs 要换体系。PTP1B 已有的 900 ns 是 2 fs、原质量；换体系之后的对比口径要先说好。
3. 头条数字用哪个口径：同设置对比（2.11×，上限 2.3×），还是重 CV 轴（141×，配置级）。
4. §2 的复算结果是否落到 `experiments/` 下。本文只新建了这一个文件。

## 7. 不做清单

| 不做 | 理由 |
|---|---|
| 整步 CUDA Graph | 普通步 GPU 忙碌率 94–98%，空档不到 2–6% |
| PME 参数调优、精度档位 | PME 在 PTP1B 上被非键盖住，省不出墙钟；单精度影响能量守恒 |
| 为 PME 分频单独立 MTS | 上限约 1.0–1.09× |
| 改 OpenMM 的约束或邻居表内核 | 要另建环境，超出本项目范围 |
| 压 G2 的每步开销当作主攻 | 全部空间只有 8% |

## 附录 A. 复算方法

对 nsys 导出的 sqlite 只读打开。步界取相邻两次 `integrateLangevinMiddlePart1` 的起点。每步内：

- **积分 + 约束**：步起点到 `clearThreeBuffers` 结束。
- **邻居表排序**：`clearThreeBuffers` 结束到 `gridSpreadCharge` 开始。
- **PME 相位**：`gridSpreadCharge` 开始到 `gridInterpolateForce` 结束。
- **其余**：到下一步起点（非键收尾、MOLINK、空档）。
- **重建步**：该步的 `findBlocksWithInteractions` 超过阈值（10 µs；DHFR 用 5 µs）。
- **忙碌**：步内所有流的内核区间并集。

```python
#!/usr/bin/env python
"""按积分步拆一份 nsys 导出的 sqlite（只读打开，不写任何文件）。
用法：python step_phases.py PROF.sqlite [跳过步数=300] [重建判定阈值 ns=10000]
适用于带 PME、LangevinMiddle 积分器的 profile。"""
import bisect, collections, sqlite3, statistics as st, sys

NL = ('findBlocksWithInteractions', 'findAtomGridIndex', 'computeRange', 'computeSortKeys', 'sortShortList2',
      'assignElementsToBuckets', 'computeBucketPositions', 'copyDataToBuckets', 'sortBuckets', 'sortBoxData',
      'findBlockBounds')


def cat(n):
    if n in ('computeNonbonded', 'exclusionTilesKernel', 'interactingTilesKernel'):
        return 'nonbonded'
    if n in NL:
        return 'neighborlist'
    if n.startswith(('gridSpreadCharge', 'gridInterpolateForce', 'reciprocalConvolution', 'regular_fft',
                     'gridEvaluateEnergy', 'pme')):
        return 'pme'
    if n == 'computeBondedForces':
        return 'bonded'
    if n.startswith(('applySettle', 'applyShake')):
        return 'constraints'
    if n.startswith(('integrateLangevinMiddle', 'calcCenterOfMassMomentum', 'removeCenterOfMassMomentum',
                     'clearThreeBuffers', 'generateRandomNumbers')):
        return 'integration'
    return 'other'


def span(seg, name):
    """seg 内名为 name 的内核的 (最早开始, 最晚结束)。"""
    t = [(r[0], r[1]) for r in seg if r[2] == name]
    return min(s for s, _ in t), max(e for _, e in t)


def med(sel, key):
    return st.median(s[key] for s in sel) / 1e3


def main(path, skip=300, rebuild_ns=10000):
    c = sqlite3.connect('file:' + path + '?mode=ro', uri=True)
    rows = c.execute('select k.start, k.end, coalesce(s.value, k.shortName) '
                     'from CUPTI_ACTIVITY_KIND_KERNEL k left join StringIds s on s.id = k.shortName').fetchall()
    rows.sort()
    starts = [r[0] for r in rows]
    p1 = [r[0] for r in rows if r[2] == 'integrateLangevinMiddlePart1']
    cats, steps = collections.Counter(), []
    for i in range(skip, len(p1) - 1):
        t0, t1 = p1[i], p1[i + 1]
        seg = rows[bisect.bisect_left(starts, t0):bisect.bisect_left(starts, t1)]
        _, cl1 = span(seg, 'clearThreeBuffers')
        gs0, _ = span(seg, 'gridSpreadCharge')
        _, gi1 = span(seg, 'gridInterpolateForce')
        union, cs, ce = [], None, None
        for s, e in sorted((r[0], r[1]) for r in seg):     # 所有流的忙碌区间并集
            if cs is None or s > ce:
                if cs is not None:
                    union.append(ce - cs)
                cs, ce = s, e
            else:
                ce = max(ce, e)
        if cs is not None:
            union.append(ce - cs)
        for r in seg:
            cats[cat(r[2])] += r[1] - r[0]
        steps.append(dict(
            rebuild=any(r[2] == 'findBlocksWithInteractions' and r[1] - r[0] > rebuild_ns for r in seg),
            wall=t1 - t0, busy=sum(union), launches=len(seg),
            A=cl1 - t0,            # 积分 + 约束
            B=gs0 - cl1,           # 邻居表排序
            C=gi1 - gs0,           # PME 相位
            D=t1 - gi1))           # 其余
    n, nreb = len(steps), sum(s['rebuild'] for s in steps)
    print(f'steady steps {n}, rebuild steps {nreb} (1 every {n / nreb:.2f} steps), '
          f'launches/step {st.median(s["launches"] for s in steps):.0f}')
    for label, sel in (('ordinary', [s for s in steps if not s['rebuild']]),
                       ('rebuild', [s for s in steps if s['rebuild']])):
        print(f'{label:9s} n={len(sel):4d} wall {med(sel, "wall"):.1f} busy {med(sel, "busy"):.1f} | '
              f'A integ+constraints {med(sel, "A"):.1f} | B neighbor list {med(sel, "B"):.1f} | '
              f'C pme {med(sel, "C"):.1f} | D rest {med(sel, "D"):.1f} us')
    total = sum(cats.values())
    for k, v in cats.most_common():
        print(f'{k:14s} {v / n / 1e3:7.1f} us/step  {100 * v / total:5.1f}%')


if __name__ == '__main__':
    a = sys.argv[1:]
    main(a[0], int(a[1]) if len(a) > 1 else 300, int(a[2]) if len(a) > 2 else 10000)
```

用它在两份 profile 上的输出（2026-12-06）：

| | PTP1B C1 | DHFR |
|---|---|---|
| 命令行参数 | `300`，阈值 10000 ns | `200`，阈值 5000 ns |
| 稳态步数 / 重建步数 | 2999 / 855（每 3.51 步） | 999 / 178（每 5.61 步） |
| 普通步：墙钟 / 忙碌 | 191.1 / 187.0 | 129.4 / 121.4 |
| 普通步：A / B / C / D | 54.1 / 29.1 / 46.0 / 62.0 | 44.6 / 23.5 / 56.4 / 4.5 |
| 重建步墙钟 | 280.1 | 180.2 |

PTP1B 那份是 C1 加异步 MOLINK 的 profile，所以"其余"（D）里含原生链。脚本输出里的占比按全部内核算，PTP1B 那份的 `other`（30.1 µs/步）是 MOLINK 内核；§2.1 表里的占比只算 OpenMM 自己的内核，所以两处的百分比不同。

## 参考

1. Hopkins, C. W.; Le Grand, S.; Walker, R. C.; Roitberg, A. E. Long-Time-Step Molecular Dynamics through Hydrogen Mass Repartitioning. *J. Chem. Theory Comput.* **2015**, *11* (4), 1864–1874. doi:10.1021/ct5010406（已核对 PubMed）
2. Sahil, M.; Sarkar, S.; Mondal, J. Long-time-step molecular dynamics can retard simulation of protein-ligand recognition process. *Biophys. J.* **2023**, *122* (5), 802–816. doi:10.1016/j.bpj.2023.01.036（已核对 PubMed；只按标题引用）
3. Invernizzi, M.; Parrinello, M. Exploration vs Convergence Speed in Adaptive-bias Enhanced Sampling. *J. Chem. Theory Comput.* **2022**. doi:10.1021/acs.jctc.2c00152（已核对 arXiv 摘要页）
4. Tuckerman, M.; Berne, B. J.; Martyna, G. J. Reversible multiple time scale molecular dynamics. *J. Chem. Phys.* **1992**, *97*, 1990–2001.（OpenMM 文档字符串所引）
5. Lagardère, L. 等. *J. Phys. Chem. Lett.* **2019**, *10* (10), 2593–2599.（OpenMM 文档字符串所引）

没有在线核对、因此没有引用的：多 walker 的收敛随 walker 数的标度、加权系综的加速倍数、参考论文（Yeh 2023）的数值。
