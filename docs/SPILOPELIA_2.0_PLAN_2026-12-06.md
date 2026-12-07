# Spilopelia 2.0 总体架构与详细实施计划

制定日期：**2026-12-06**。
基线与前置文档：[TECHNICAL_REPORT.md](TECHNICAL_REPORT.md)（v1.0 / 模块 `0.8.22` 现状）、[ACCELERATION_ROADMAP_2026-12-06.md](ACCELERATION_ROADMAP_2026-12-06.md)（三个比较基准与 OpenMM 内核拆账）、[ROADMAP_v2_2026-11-29.md](ROADMAP_v2_2026-11-29.md)（v1.1–v3.0 交付顺序与避撞边界）。

> 本文是 Spilopelia 2.0 的系统级架构与施工蓝图，不改动当前代码与运行环境；所有新增模块均遵循既有物理合同（[physics_contract.md](physics_contract.md)）与协议规范（[protocol.md](protocol.md)），并保持与 v1.0 作业的向后兼容。

---

## 1. 为什么必须从 1.0 跃迁到 2.0

截至 2026-12-06，v1.0（`ost_geom_bias` **0.8.22** + 二进制 checkpoint + 异步 `MOLINKForce`）已经基本触及“单步 CV/偏置开销最小化”的 Amdahl 天花板：

| 事实（RTX 5090，CUDA mixed） | 实测 / 复算数据 | 工程推论 |
|---|---|---|
| PTP1B G2 相对纯 OpenMM 开销 | 原生 225 vs 纯 OpenMM 207 µs/步（剩余 **18 µs/步，仅 8%**） | 继续抠 2D 轻 CV 单步微秒最多再挤 1.08×，已无代差空间 |
| OpenMM 自身 MD 地板构成 | 簿记（邻居表 33.6% + 约束 14.6% + 积分 7.3%）占 **55.5%**，力计算仅 **44.5%** | 每纳秒墙钟的大杠杆是**减少步数（4 fs HMR）**与**重 CV 降频（MTS）**，而非整步 CUDA Graph |
| 重 CV 轴加速空间 | SERT 水合 2D OPES：原生 0.679 vs `openmm-plumed` 96.2 ms/步（**141×**） | 越并行越重的 CV（水合、空腔场、百维特征+网络）相对 CPU 的倍率无 MD 地板封顶 |
| 真实蛋白采样瓶颈 | PTP1B 900 ns 三组生产跑：open → closed 每组仅 1/3 到达，ΔG 未收敛 | **时间到答案（Time-to-Answer）**的真瓶颈是 **2D 网格维度受限、手工 CV 漏掉慢自由度、以及缺乏无偏动力学/高效分叉手段** |

### 2.0 的核心定位跃迁

- **Spilopelia 1.0**：OpenMM 的 **GPU 原生 CV/偏置加速层**（让增强采样不再拖慢 MD）。
- **Spilopelia 2.0**：面向显式溶剂生物大分子的 **OpenMM 高维自适应增强采样引擎（GPU-Native Adaptive Sampling Engine）**——将已建成的四张底牌（**原生 CUDA 重 CV、0.8.22 核数组直达 GPU、4.7 ms 二进制状态、ZeroMQ 多 walker Sidecar**）整合为五大支柱，直接攻克 **Time-to-Answer 10×–100×+** 与 **Complexity Frontier 50×–140×+**。

### 与 PLUMED-JAX 的四条硬边界（不撞车）

1. **宿主与体系**：锁定 OpenMM 显式溶剂生物大分子（5 万–15 万原子蛋白/膜蛋白/水通道，AMBER/CHARMM/PME/约束），不以材料/硅晶体或 JAX-MD 为主场。
2. **执行模型**：原生定制 CUDA 解析 VJP + OpenMM 旁路流异步重叠 + OpenMM 邻居表 + `MTSLangevinIntegrator` + 4 fs HMR，不做通用自动微分 DSL。
3. **ML-CV 角色**：只做 **OpenMM 生产推理部署**（原生高维物理特征前端 → 设备内零拷贝冻结模型 → 解析 VJP），训练留在 `mlcolvar` 等外部生态。
4. **运行时独特性**：毫秒级常驻内存状态克隆（AWE）、高维无网格 GPU 核求值、跨节点异构弹性 Sidecar 算力池——这些是纯 AD 框架不具备的生产级采样运行时壁垒。

---

## 2. Spilopelia 2.0 总体架构图

```mermaid
flowchart TD
    subgraph Cluster["异构多卡 / 跨节点弹性 Worker 池 (Pillar 5: tcp:// & ipc://)"]
        W0["常驻 OpenMM Worker 0<br/>(4 fs HMR + 重 CV 自动 MTS)"]
        W1["常驻 OpenMM Worker 1<br/>(4 fs HMR + 重 CV 自动 MTS)"]
        Wk["动态加入/可容错 Worker k"]
    end

    subgraph GPUForce["OpenMM CUDA Context + 异步旁路流 (MOLINKForce)"]
        FE["原生特征前端<br/>(基础几何 / 接触网 / 水桥图 / 3D 空腔场 / 球谐)"]
        ML["可选冻结 Neural CV / 在线 TICA 线性层<br/>(设备内零拷贝前向 + 解析 VJP)"]
        GF["Pillar 2: 旋正 / 局域子空间低秩 GPU-OPES<br/>(流式 EM 低秩 CP 密度, 4D–6D+ 恒定参数/算力)"]
        TB["兼容路径: 0.8.22 GPU 样条表 / Composite"]
        FE --> ML --> GF
        FE --> GF
        FE --> TB
    end

    subgraph Sidecar["ZeroMQ Sidecar 调度大脑 (esc.v3)"]
        BRAIN["Pillar 4: 闭环慢变量大脑<br/>(百维 GPU 读数 → 在线 TICA/VAMP-2 → 冻结/热切换)"]
        AWE["Pillar 3: 零重启 AWE / 分叉引擎<br/>(TRANSPLANT_STATE 内存级状态克隆 < 5 ms)"]
        OPES["高维核压缩 / 异步异构合并 / 二进制 .npz Checkpoint"]
    end

    W0 --- GPUForce
    W0 <-->|"高维核帧 / 二进制状态 / TRANSPLANT_STATE"| Sidecar
    W1 <-->|"异步非阻塞上报 (无木桶效应)"| Sidecar
    Wk <-->|"动态 Join / Leave"| Sidecar
```

---

## 3. 五大核心支柱详细设计

### Pillar 1｜引擎与重 CV 倍增器：4 fs HMR + 重 CV 自动 MTS + 生物口袋重原语

**目标**：先拿到最扎实、无争议的墙钟吞吐翻倍（×2–×2.5 ns/day），并在显式溶剂重 CV 轴上坐实 **50×–140×+** 的代差曲线。

#### 1.1 一键 4 fs 氢质量重分配（HMR）与时间口径配置
- **原理**：OpenMM 每步 55.5% 是簿记（邻居表/约束/积分），步长 2 fs → 4 fs 直接让步数、簿记、力与 CV 总墙钟同步减半（估算 **×2.0 ns/day**），且平衡态构型分布与质量无关，OPES 重加权 $\Delta G$ 数学不变（动力学速率类任务如 AWE 禁用 HMR，保持物理质量）。
- **实现方案**：
  - 在系统加载层提供 `hmr: {enabled: true, hydrogen_mass_amu: 3.0}`（对 `ForceField.createSystem` 传 `hydrogenMass`，或对已序列化 `system.xml` 按拓扑键连关系执行等价重原子-氢质量搬移，保证零力/零能量改动）；
  - 配置层引入时间单位字段（`pace_ps`、`segment_ps`、`checkpoint_ps`、`trajectory_ps`），由 `api.Job` 按 `timestep_ps` 自动换算为整数步并严格校验整除；
  - 将 `timestep_ps` 与 `hmr` 哈希/摘要写入 `identity.json`，禁止不同步长或质量方案混续跑。
- **验收标准**：
  - 同一构型下 HMR 前后势能与原子力逐位相同；
  - 解析双阱 / Müller–Brown 在相同物理时长（ns）下 2 fs 与 4 fs 自由能面一致；
  - PTP1B 与 SERT 在 4 fs + 墙（$\kappa=5000$）+ 成熟 OPES 偏置态下连续稳定运行，无 NaN，实测 5090 ns/day 提升接近 2×。

#### 1.2 重 CV 自动多时间步长（MTS）
- **定位**：严格只服务重 CV（SERT 水合、口袋水桥图、3D 空腔场、百维特征 + Neural CV），**不为轻 CV 或 PME 单独做 MTS**（由复算可知 PTP1B G2 上限仅 1.06×、PME 上限 1.00×）。
- **实现方案**：
  - `api.Job` 支持 `integrator: mts_langevin`（OpenMM `MTSLangevinIntegrator` / BAOAB-RESPA），将无偏物理力留在高频组，重 CV/偏置的 `MOLINKForce` 按声明的 `cv_stride: k`（默认 `k=2` 或 `k=4`）分配到慢频 `force_group`；
  - 严格对齐 Sidecar 读数步、沉积生效步与 `force_group` 评估步（`segment_steps` 须为 `k` 的整数倍）；
  - `force_group` 布局与 `k` 写入 `identity.json`。
- **验收标准**：
  - `k=1` 与现有 `LangevinMiddleIntegrator` 在解析体系上分布一致；
  - 固定偏置 → 自适应 OPES 两阶段验证 `k=2, 4` 的能量漂移与分布偏差，明确共振上限；
  - 同卡对 `openmm-plumed` 对比时，双方同设 `STRIDE=k` 单列报告。

#### 1.3 重 CV 轴拆账与生物口袋重原语（二选一先打穿）
- **优先补账（A2）**：补跑 SERT 原生全对水合计时，将已测 **141×** 正式拆分为 `邻居表算法收益 × GPU 执行收益`，作为 2.0 复杂度轴的定量锚点。
- **重原语 B1 — Spatial / Water Graph（动态水桥与孔道氢键网络）**：
  - 复用 OpenMM 邻居表 + 分段归约，原生 CUDA 计算溶质-水-溶质二跳水桥占有率与平滑连通度及其解析 VJP；
  - 直接服务 PTP1B 催化口袋水网络与 SERT 通道水合。
- **重原语 B2 — Field / Cavity CV（3D 可微空腔体积与密度场）**：
  - 在局部锚定网格上用平滑高斯核构建共享 3D 溶剂/蛋白占有场，多读数（空腔体积、通道截面积、水密度梯度）共用同一张场与同一条 VJP 回传链路。

---

### Pillar 2｜旋正 / 局域子空间低秩 GPU-OPES（彻底解决 $d \ge 4$ 核爆炸与跨维耦合）

**核心动机与 2026-12-06 / 12-07 两轮解析势实测**：
1. **第一轮（12-06，直接高维 OPES）**：$d \ge 4$ 时 OPES 默认核压缩基本失效（$d=6$ 时 4,000 次沉积留下 3,997 核），核数随模拟时长线性增长（1 µs 约 100 万核 / 88 MB），同时拖慢慢变量往返（65 → 31）。
2. **第二轮（12-07，6D 耦合随机旋转势 B，无坐标轴对齐慢方向，200 ps × 3 种子）**：
   - **PBMetaD**（零耦合）：5–8 次往返，失效；
   - **6D 各向同性 OPES**：~5.2 万参数（持续线性增长），17–23 次往返，$\Delta G$ 误差 $-0.09 \pm 1.16\ \text{kJ/mol}$；
   - **不旋转 CP（$R=8$）**：2,456 参数，仅 1 次往返，失效；
   - **加权 PCA 旋正 + 流式 EM CP（$R=8$）**：**2,498 固定参数（~20 KB）**，往返复活至 **23–38 次**（超过全核 OPES），$\Delta G$ 误差 $+1.05 \pm 1.65$；跑 10 倍时长（2,000 万步）每百万步墙钟稳定 **72–76 s**（严格 $O(1)$），往返线性增至 **386 次**，$\Delta G$ 收敛到 **$+0.27\ \text{kJ/mol}$**；
   - **加权 PCA 旋正 + 流式 EM CP（$R=32$）**：**9,866 固定参数（~79 KB）**，往返 22–23 次，$\Delta G$ 误差 **$-0.03 \pm 1.13\ \text{kJ/mol}$**（追平全核 OPES 且永不膨胀）。

> **数学路线定型**：高维偏置（$d = 4\text{–}8$）不再走“直接对全量 OPES 核暴力求和”，而是走 **“在线旋正 / 局域各向异性子空间（IBS-OPES 思路：k-means + 局域耦合主轴）+ 流式 EM 低秩 CP 密度”**；1D–3D 仍可并行提供轻量无网格直接 OPES 作为统一底座。

| 维度 | 传统查表 / 全核 OPES | PBMetaD | Pillar 2：旋正 / 局域子空间低秩 GPU-OPES |
|---|---|---|---|
| 参数与显存 | 2D 表 29.5 MB；$d\ge 4$ 全核线性涨至百万核（88 MB+） | $O(d\cdot M)$ | **恒定 $O(R\cdot d\cdot M)$（$R=8\text{–}32$ 仅 20–80 KB，全驻 GPU L1/L2）** |
| 跨维度耦合 | 完整保留 | 零耦合（旋转耦合势 B 失效） | **完整保留**（旋正后 $R=8$ 往返超全核 OPES，$R=32$ 误差追平 OPES） |
| 长程时间复杂度 | Sidecar & GPU 随核数 $O(N_k)$ 退化 | $O(1)$ | **流式 EM 严格 $O(1)$**（10× 长跑墙钟零退化） |
| 越界与混合周期 | 查表受限 | 1D 独立 | **天然支持任意混合周期/非周期，永不越界** |

#### 2.1 算法迭代与 GPU 内核设计
- **下一步算法精进（把 $R=8$ 的短程 $\Delta G$ 离散压进 $\le 1.0\ \text{kJ/mol}$）**：
  1. **局域子空间替代单一全局 PCA**：引入类似 IBS-OPES 的自动细子空间（k-means 分簇 + 簇内局域主轴/各向异性度量 $\mathbf{Q}_k$），使弯曲通道的不同区段在各自局部坐标架下均可低秩表达；
  2. **坐标架平滑/冻结**：探索期更新 $\mathbf{Q}$（或 $\mathbf{Q}_k$），稳定后冻结坐标架以消除流式 EM 充分统计量错位。
- **GPU 单步求值内核 `lowrankOpesKernel`**：
  - 每步将 $d$ 维 CV 值 $\mathbf{s}$ 做小矩阵旋正 $\mathbf{z} = \mathbf{Q}\mathbf{s}$，计算 $R\cdot d$ 个 1D 固定基组合值及其导数，连乘求和得 $p(\mathbf{s})$ 与 $\nabla_{\mathbf{s}} p$，代入 OPES 公式 $V = k_B T(1-1/\gamma)\ln(p/Z + \varepsilon)$ 并通过 $\mathbf{Q}^T$ 反传梯度至 `geomBiasKernel`；
  - 预算：在 RTX 5090 上 $d=6, R=8\text{–}32$ 仅几千次标量/乘加运算且参数全驻缓存，预计单步 **< 5 µs**。

#### 2.2 协议、身份与验收
- **配置与身份**：新增 `bias.kind: lowrank_opes`（含 `rank`、`basis`、`subspace_mode: pca | local_kmeans`），参数与坐标架快照走二进制 `.npz` checkpoint，完整进 `identity.json`；
- **验收**：
  1. 6D 耦合旋转势 B 上验证局域子空间版本在 $R=8$ 下的 $\Delta G$ 离散与往返数；
  2. 原生 CUDA 内核对独立 Python double 参考误差 $< 10^{-11}$ 相对值，有限差分通过，崩溃续跑一致；
  3. **PTP1B 实战大考**：将 `dwpd`、`drx`、`D181 ψ`、`F182 φ`、`hyd181` 等 5–6 维候选 CV 一起送入低秩 GPU-OPES（配 4 fs HMR），在 RTX 5090 上实测每步开销与双向闭合覆盖。

---

### Pillar 3｜内存级瞬间克隆与零重启 GPU-Native AWE（Weighted Ensemble / 自适应分叉）

**核心动机**：解决“偏置模拟拿不到真实动力学速率、且复杂蛋白难以反复往返”的终极痛点。传统 WE 工具（如 WESTPA）每轮 50–100 ps 就拆建 OpenMM 进程与写盘，启停开销吞掉大量 GPU 时间；而 Spilopelia 的**常驻 worker + ZeroMQ + 毫秒级二进制状态**可以把它变成 **< 5 ms 的纯内存状态移植**。

#### 3.1 `esc.v3` 协议扩展：`TRANSPLANT_STATE`
- **不新增重量级依赖，仅在常驻 worker 循环中新增一条指令**：
  - 每轮结束（如 $\tau = 50$ 或 $100\text{ ps}$），每个 worker 上报本轮末的 CV 向量、权重 $w_i$ 与当前状态摘要；
  - Sidecar 的 WE 调度器按分箱（Voronoi / 自适应网格 / 探索 Bandit）计算下一轮的 **Split / Merge 计划**：
    - 保留 walker：直接续跑；
    - 被合并/淘汰的 walker $j$ ← 接收高价值 walker $i$ 的状态克隆：Sidecar 通知 worker $i$ 打包当前 `OpenMM::State` 的二进制帧（`positions` float64/float32 + `velocities` + `periodicBoxVectors`，5 万原子仅约 1.2–2.4 MB，走 ZeroMQ 多帧），直接转发给 worker $j$；
    - worker $j$ 调用现有 `Context.setPositions` / `setVelocities` / `setPeriodicBoxVectors`（可选重采样 Maxwell-Boltzmann 速度以破除轨迹相关），更新步号/轨迹谱系 ID（`lineage_id`）与权重 $w_j$，**零进程重启、零 CUDA 重编译、零磁盘 I/O**，立即跑下一轮！
- **速度预算**：ZeroMQ 内存/局域网传 1.2 MB + `Context.setPositions/Velocities` 总耗时 **< 5 ms**；哪怕每轮仅 50 ps（25,000 步 × 2 fs ≈ 5 s），调度开销占比 **< 0.1%**！

#### 3.2 权重守恒、谱系追踪与崩溃恢复
- **严格权重守恒**：每轮结束校验 $\sum_i w_i = 1$（误差 $< 10^{-14}$），记录完整的分叉/合并有向无环图（`lineage.jsonl`），用于离线 Hill 关系速率估计（$k_{A\to B}$、MFPT）与非平衡稳态/平衡态重加权；
- **联合 Checkpoint**：复用二进制 `.npz` checkpoint，按轮次原子保存所有活跃 walker 的状态与权重表，崩溃后一键整轮续跑；
- **物理纪律**：AWE 模式下**默认无偏置且禁 HMR**（保持真实动力学哈密顿量），也允许显式开启“弱辅助偏置 + WE”的探索模式（与严格无偏动力学模式在 `identity.json` 中严格区分）。

#### 3.3 验收标准
1. **解析双阱 / 1D 势垒基准**：精确复现解析 Kramers 速率与平衡布居（对照超长无偏 MD），校验权重守恒与分叉后去相关；
2. **吞吐基准**：PTP1B（48.6k 原子），16 walkers × 100 ps/轮，实测单轮克隆与调度开销占比 $< 1\%$；
3. **崩溃恢复**：在 split/merge 边界注入 walker 崩溃，重启后谱系、权重与轨迹一致；
4. **标志性科学目标**：在 PTP1B 上用多卡常驻 AWE 直接攻克 **open ↔ closed 双向通量与速率估计**，对照 Yeh 2023。

---

### Pillar 4｜闭环在线慢变量大脑（GPU 百维特征 → 在线 TICA / 冻结 DeepTICA → 热切换偏置）

**核心动机**：把“离线猜 CV → 跑废 900 ns → 停机训练 → 改配置重跑”的割裂流程，升级为 **OpenMM 内的端到端闭环自适应采样**。

#### 4.1 原生特征前端 + 设备内冻结网络推理管线（Neural CV Runtime）
- **定位**：严格**只做推理不做训练**，直接消费 `mlcolvar` / PyTorch 导出的冻结权重（支持纯线性投影矩阵 TICA/VAMP、小型固定形状 MLP 2–4 层、`tanh/silu/gelu` 激活）；
- **执行链路（零主机往返）**：
  1. **前端特征计算**：CVGraph v2 将数十至数百个高复用物理描述符（接触对、DRMSD、二面角 `cos/sin`、口袋水合/水桥）在原生 CUDA 中共享 pair/邻域一次性算出，输出紧凑特征向量 $\mathbf{x}\in\mathbb{R}^M$（驻留显存）；
  2. **设备内轻量推理 + VJP**：专用 CUDA kernel（小矩阵乘 GEMV/GEMM，或接 cuBLAS/WMMA Tensor Core）计算 $\mathbf{s} = f_\theta(\mathbf{x}) \in \mathbb{R}^d$ 及上游导数 $\partial \mathbf{s}/\partial \mathbf{x}$；
  3. **链式回传**：与偏置梯度 $\nabla_{\mathbf{s}} V$ 缩并得到 $\partial V/\partial \mathbf{x}$，直接送回前端原生描述符的解析 VJP，固定顺序归约到原子力——**全程不构造 $N_{\text{atoms}} \times M$ 大 Jacobian，不触碰 TorchForce 派发开销**。

#### 4.2 闭环在线慢变量发现与不停机热切换
- **三阶段自动工作流**（全部由 Sidecar 编排，单次 `api.Job` 完成）：
  - **Stage A（探索与采样）**：运行 `OPES_EXPLORE`（或高维 Grid-Free 探索），GPU 每边界吐出 $M = 100\text{–}500$ 维原生特征序列存入 Sidecar 环形缓冲；
  - **Stage B（在线提炼）**：达到设定采样步数或探索覆盖阈值后，Sidecar 异步在旁路线程运行 **增量/加权 TICA（或 VAMP-2 特征值分解）**——无需梯度反传训练、毫秒至秒级算出最优线性慢变量权重矩阵 $W \in \mathbb{R}^{d\times M}$（也支持配置钩子调用外部冻结 `mlcolvar` 权重文件热重载）；
  - **Stage C（无缝切换）**：借助已有 `composite` 分量冻结机制与版本化参数下发，冻结探索偏置并激活基于新慢变量 $\mathbf{s}=W\mathbf{x}$ 的 `OPES_METAD` 精算偏置（全部切换步与权重快照记入 `run.json` 与 checkpoint，保证可复现与可重加权）。

#### 4.3 验收标准
1. **前向与 VJP 数值对拍**：$M=200$ 共享特征 → 3 层冻结 MLP → 2D 输出，原生 CUDA 与 TorchForce float64 参考及有限差分对拍全过；
2. **吞吐压测**：PTP1B（48.6k 原子）跑 `200 原生特征 + 3 层冻结 MLP + OPES`，同卡对比 `openmm-plumed`（libtorch/CPU）与 `TorchForce`，目标是把端到端吞吐压在无偏 OpenMM 的 **60%–85%**；
3. **科学验证**：在隐藏慢变量解析模型（如旋转 Müller–Brown + 20 维噪声干扰特征）上，闭环自动发现真实慢方向并收敛自由能面；再在蛋白体系上做严格独立数据验收（CV 发现轨与自由能验收轨分离）。

---

### Pillar 5｜跨节点异构弹性 Sidecar 算力池（“土法 Anton”）

**核心动机**：解决科研集群里“显卡型号混杂（3090 / 4080S / 4090 / 5090）+ 节点排队/抢占”的现实算力痛点，把零散多卡无缝拼成高吞吐采样池。

#### 5.1 架构设计
- **跨节点传输**：正式打通并验证 `protocol.md` 预留的 **`tcp://` 端点**（含心跳保活、超时重连、端口/鉴权令牌配置，避免裸端口暴露）；
- **异构异步池（消除木桶效应）**：
  - 保留 `strict` 同步多 walker 语义供确定性对照；
  - 新增 `elastic_async` 模式：每个 walker 独立以自己显卡的满速推进，到达边界时异步向 Sidecar 上报样本并立刻获取当前最新核集合（或 AWE 轮次任务）继续积分——5090 跑得比 3090 快 2 倍就自然多贡献 2 倍采样，互不阻塞；
- **动态扩缩容与容错**：
  - 新增 `REGISTER_WORKER` / `DEREGISTER_WORKER` 握手消息；PBS/Slurm 新排到的 GPU 节点可中途热接入正在运行的 Sidecar，被抢占或宕机的节点在心跳超时后自动摘除而不中断其余 walker（AWE 模式下由 Sidecar 从最近轮次快照自动把掉线 walker 的权重重分配给存活节点）。
- **协同优化（CVGraph v2 + 算子融合）**：
  - 配合 `molink` 侧 KERNELCRAFT 算子融合（此前 C2 20-torsion 已测出融合比 `ost_geom_bias` 快 ~2.3×）与 `composite` 单 `MOLINKForce` 合并，在 200+ 高重叠特征前端上释放真正的图编译与共享邻域红利。

---

## 4. 分阶段实施路线与里程碑（含 Go/No-Go 门控）

遵循**“先拿确定性高 ROI 杠杆 → 再打核心范式突破 → 最后合体攻克硬骨头分子体系”**的节奏，拆为 5 个可独立交付的里程碑：

| 阶段 | 周期估算 | 核心交付物 | 关键 Go/No-Go 验收门 |
|---|---|---|---|
| **M0：v1.1 收口** | 1–2 周 | R5 运行层清理；`composite` 单 `MOLINKForce` 合并（省 ~22 µs/步）；SERT 原生全对水合计时（把 **141×** 正式拆账）；边界读数轻量化（-4 µs/步） | 双后端回归全过；SERT 拆账落盘；`composite` 5090 实测提速达标 |
| **M1：引擎翻倍与重 CV 底座** | 2–3 周 | **Pillar 1**：一键 **4 fs HMR** + 时间口径 YAML 配置；**重 CV 自动 MTS**（服务 SERT 水合 / 口袋重原语）；**Water Graph 或 3D Field CV**（二选一先打穿） | 4 fs 在 PTP1B/SERT 成熟偏置态零 NaN 且实测 ~2× ns/day；MTS `k=4` 解析分布无漂移；重原语对拍与 5090 计时完成 |
| **M2：旋正 / 局域子空间低秩 GPU-OPES** | 3–4 周 | **Pillar 2**：完成局域子空间（k-means + 局域主轴）toy 验收；实现原生 CUDA `lowrankOpesKernel` + 流式 EM Sidecar；在 PTP1B 5–6D CV + 4 fs HMR 上跑实战验证 | 6D 耦合势 B 上 $R=8$ 离散压进 $\le 1.0\ \text{kJ/mol}$；CUDA 数值对拍 $< 10^{-11}$；5090 单步开销 $< 5\text{ µs}$ 且长跑 $O(1)$；崩溃续跑通过 |
| **M3：两大王炸并行推进（二选一优先）** | 4–6 周 | **路线 3A（Pillar 3 零重启 GPU-AWE）**：常驻 worker `TRANSPLANT_STATE`（< 5 ms）+ Sidecar WE 调度与谱系/速率分析；<br>**路线 3B（Pillar 4 闭环慢变量与 Neural CV）**：原生百维特征前端 + 设备内冻结 MLP / 在线 TICA + `composite` 热切换 | **3A**：解析势垒 Kramers 速率对拍通过 + PTP1B 16-walker 克隆开销 $< 1\%$；<br>**3B**：200 特征 + 冻结 MLP 原生 VJP 对拍通过 + 5090 保留 $\ge 60\%$ 无偏吞吐 + 隐藏慢变量模型自动收敛 |
| **M4：弹性算力池与 2.0 标杆战役** | 4–6 周 | **Pillar 5**：`tcp://` 跨节点异构弹性 Sidecar + 故障容错；合体 2.0 全栈重攻 **PTP1B（补齐 α7）与 SERT**，产出 2.0 论文级证据（复杂度相图 + 收敛 $\Delta G$ / 跃迁速率） | 跨节点混卡连续稳定跑通 + 掉线容错通过；PTP1B 或 SERT 拿到两端一致的收敛热力学/动力学结果 |

---

## 5. 需要提前拍板的 4 个关键决策

启动 M1–M3 前，按项目惯例只需确认以下四个方向选择：

1. **M3 优先顺序**：在 **Pillar 3（零重启内存级 GPU-AWE，直接出稀有事件速率）** 与 **Pillar 4（原生百维特征 + 冻结 DeepTICA / 在线 TICA 闭环）** 之间，哪一个先打第一炮？
2. **重原语首项（M1）**：在 **Spatial/Water Graph（动态水桥/氢键网）** 与 **3D Field/Cavity CV（可微空腔体积与密度场）** 之间先选哪一个作为首个高算量生物口袋原语？
3. **跨节点 `tcp://` 解除暂缓**：确认解除 2026-10-16 对跨节点多 walker 的“暂不做”限制，进入 M4 排期。
4. **4 fs HMR 对照口径**：在 2.0 基准里，与 `openmm-plumed` 对比时双方统一用 4 fs（公平比后端），同时把 `2 fs → 4 fs` 的体系级吞吐收益单独列账。

---

## 6. 2.0 明确不做的事（Non-Goals）

| 明确不做 | 原因 |
|---|---|
| 继续围绕 PTP1B G2 的剩余 18 µs/步做微秒级内卷 | 全量上限仅 8%，远不如 4 fs HMR（×2）、高维 OPES 或 AWE 收益大 |
| 整步 OpenMM CUDA Graph 捕获 | 5090 普通步 GPU 忙碌率已达 94–98%，发射空档仅 2–6%，无实质收益 |
| 为 PME 单独做 MTS 或修改 OpenMM 底层约束/邻居表内核 | PTP1B 上 PME 被非键完全掩盖（上限 1.00×）；改 OpenMM 本体破坏生产环境兼容性 |
| 在本仓库内做深度学习模型训练或自研通用 AD 框架 | 与 `mlcolvar` / PyTorch / JAX 重复造轮子；Spilopelia 坚持只做 OpenMM 高吞吐生产推理部署 |
| 一次性铺开 Atlas 全部 194 个 CV 候选 | Atlas 作为原语字典按需取用，每个新原语必须先绑定真实生物大分子消费者与完整验收门 |
| 非平衡开关 + SMC 克隆绕过隐藏慢自由度（2026-12-07 证伪） | 2D 门控势实测：克隆无法造出隐慢坐标 $y$ 的跃迁，MD 初态滞后 3 kJ/mol、oracle 初态权重塌缩偏 +10.9 kJ/mol |
| 非可逆反对称旋度项（2026-12-07 证伪） | 无偏动力学同求力次数下为步长假象；eABF 的 8× 仅出现在过阻尼极限，真实 MD 用的欠阻尼 Langevin 下零净收益 |
