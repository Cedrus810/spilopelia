# CVGraph：最小组合图与共享执行（TODOLIST 1120-06；2026-11-20 设计稿，CG1–CG5 用户"可以"，施工中；§0.1 分工核对，§0.2 公共执行底层交给 molink（用户决定））

**状态（2026-11-23 补记）**：第一版已实现（计划报告、S1、S2、S4-lite、S6；§6），S3 与 eABF 合并留第二版；见 `docs/STATUS.md`。

**状态（11-20 写稿时）**：只有设计，没有代码。用户原话（2026-11-20，逐字）："这样 我们先把 代码 和技术 全写好。。。 然后再让他跑起来同意吗"；
"我们有先有的酶可以验证代码正确性  之后在做 PTP1B"；"我们先把 整体 性能做起来再做大实验同意吧"；Claude 问"要我先写 1120-06 CVGraph
的设计稿吗？验证和粗测用 DHFR"，用户："可以 开始 你做吧"。

**依据（已读）**：`TODOLIST.md` 1120-06 / 1120-07 / 1120-14；`CODE_GAPS_2026-11-20.md`；Atlas `spilopelia_GPU_CV_Atlas_2026-11-10.md`
§0、§1（12 原语与共同执行结构）、§5.1–§5.4、§6.1、§8；`OpenMM_ES_Plan_v0.3.md` §4.2（路径 B 的代价：每个 CV 一个 TorchForce）、§4.3；
`docs/physics_contract.md` §1（combine 行：不嵌套）、§7；源码 `backends/torch/cvset.py`、`runtime/openmm_torchforce.py`（`_OneCV`、
`_cv_torchforce`、PathBMetaD）、`runtime/molink_force.py`（`_cv_entries` 一族、`geom_bias_config`、PathAMolink / PathBMolink /
PathBPBMolink）、`runtime/api.py`、`backends/molink/ost_geom_bias.cu` 0.8.7（enqueue :3684–3739）。

## 0. 和 Atlas §5.4 的关系

Atlas §5.4 写："先找共享 pair / reference / group 条目的实际重复，再决定是否抽象或融合；不预先新建通用编译框架。"TODOLIST 1120-06 要
"最小有向无环图 + 公共中间量复用 + 执行计划"。本稿把两者接起来：**图是宿主侧（Python）的 CV 依赖与去重计划，不是新的 GPU 运行时**；
它降到两条腿现有的执行器（TorchForce 的 `CVSet`、MOLINK 的 `ost_geom_bias` 配置）。第一步就是一个**计划报告**（CG-0），给出
每个配置"请求的计算量 vs 去重后的计算量"，后面每项共享都以它的计数为证据（这也是 1120-07 消融要的"实际几何评估次数"）。

### 0.1 和 molink 窗口的分工核对（2026-11-20；用户："我给你了 一个molink 的 窗口你俩对重复的问题"）

molink 窗口（molink-79）只读核查后回复；下面 Claude 读原文核实过的标【已核实】，其余是对方报告【未核实】。

| 问题 | 结论 | 依据 |
|---|---|---|
| molink 有没有在做 CV 依赖图 / 跨 CV 共享 / 一个 Force 多模块 | 没有在做、没排期；S1 / S2 / S4 / S6 都在 openmm-ES 的模块或宿主侧，不冲突 | 【已核实】`molink/docs/ABI_MODULE_LOADER_DESIGN.md:43`"不做：多个模块共享一次 gather"；【未核实】`MERGE_KOKKOS_PLAN.md:172`、`MOLINKForce.h:63-69` 一个 Force 一个后端 |
| 设计层重叠 | KERNELCRAFT 计划里有 CSE（"Canonicalization / CSE [V0 ✗(V1)]"）和 shared gather fusion，代码里还没有；本稿的"规范键去重 + 计划报告"是同一类事。**本稿的去重在宿主侧做；以后 KERNELCRAFT 的 CSE 接进 MOLINKForce（CODE_GAPS 的 MOL-1）时再看要不要统一——由用户定（CG6）** | 【已核实】`molink/docs/KERNELCRAFT_ARCHITECTURE_V0.md:48`；【未核实】RFC v0.1 :326 / :519、`compiler/kernelcraft` 无 CSE 代码 |
| R5（openmm-ES 运行层切到 `molink.runtime`） | 没有人在搬；`INDEX.md` 记为"待 openmm-ES 窗口"。`molink_force.py`、`backends/molink/`、`api.py` 明确不搬，所以 S1 不冲突。唯一耦合点：R5 要把 runner 调用点改成 Readout / CommitTarget / Identity / MethodSpec 注入（`molink/runtime/interfaces.py`），S1 合并 PathAMolink / PathBMolink 后实现这些接口的对象和 identity.json 的 biases 节会变，做 R5 时按合并后的对象对账 | 【已核实】`molink/runtime/EXTRACTION.md:62–69`、`molink/docs/INDEX.md:37` |
| 邻居表多 CV 共用 | 现有接口已支持**同一个 MOLINKForce 内**多个 CV 读同一张表（所有表首尾相接在 `neighbor_pairs`，`neighbor_counts` 给起点 / 对数）；不同 Force 之间不能共用。每张表每步扫一遍（对方报 0.022 ms/步 2080 Ti、0.015 ms/步 5090）。**所以 S1 合成一个 Force 之后，S3 在本模块里就能做，不用等 molink 改接口**；合表时 d_max 取最大，各 CV 自己按各自 d_max 截断 | 【已核实】`molink/docs/NEIGHBOR_LIST_DESIGN.md:85–89`；【未核实】`:132` 计时、`NeighborPairsCuda.cpp:322` |
| 原生 CUDA Graph replay（1120-14） | MOLINKForce / abi.module 运行层没有计划和代码；KERNELCRAFT V1-4 在它自己的独立执行器里做过 graph（未接 OpenMM）；模块级 replay 没人做。本稿把 1120-14 列为不做不矛盾；以后做的话落点更像 MOL-1 那条线，归谁由用户定 | 【未核实】`experiments/2026-11-15_kernelcraft_v1_4_graph/RESULTS.md`、`KERNELCRAFT_VERIFICATION_BENCHMARKS_V0.md:102`、`MERGE_KOKKOS_PLAN.md:242`（模块内捕获会把参数固定在捕获时） |

### 0.2 分工：公共执行底层交给 molink（用户决定 2026-11-20）

用户原话（逐字）：Claude 问"理论上好多东西应该是叫对面写的公共底层"时列了归属表，用户："你把他的分工全部丢过去"。
CG6 因此不再是待定项：**通用的依赖图 / CSE / 融合编译器归 molink（KERNELCRAFT）**；本稿的 CVGraph 收窄为 openmm-ES 自己模块内的去重。

| 归 molink（2026-11-20 已发给 molink 窗口 molink-79，需求清单见 §0.3） | 留在 openmm-ES（本稿范围） |
|---|---|
| M-A：abi.module / MOLINKForce 层的原生 CUDA Graph capture / replay（= TODOLIST 1120-14） | S1 一个作业一个 MOLINKForce（静态项 + 表放进同一个 `ost_geom_bias` 配置） |
| M-B：一个 Force 挂多个模块、多个模块共享一次 gather / 力散射 | S2 `ost_geom_bias` 内 pair 跨 CV 去重 |
| M-C：跨模块 / 跨 Force 共享邻居表 | S4 MSD 条目宿主侧去重 |
| M-D：通用依赖图 / CSE / 融合编译器（KERNELCRAFT，经 MOL-1 接进 MOLINKForce） | S6 嵌套 combine（contract §1 放宽、两条腿） |
| 通用作业 runtime 本身（R1/R2 已提取到 `molink/runtime/`） | 计划报告；CV 语义与 contract；R5 的切换（openmm-ES 仓内的调用点改造，`molink/docs/INDEX.md:37` 记为"待 openmm-ES 窗口"） |

S3（同一 Force 内 hydration / Steinhardt 共用邻居表）仍是 openmm-ES 的第二版：同一 Force 内共用已被现有接口支持（§0.1），不需要 molink 改接口；跨 Force 的共享属于 M-C。

**登记位置（2026-11-20，Claude 读原文核实）**：molink `docs/INDEX.md` §6.2（:89–100）"openmm-ES 交来的公共执行底层 M-A～M-D"，
状态"未开工，排期与设计未定"。molink 窗口另报：用户让 MOLINK 暂时挂起（"我们有 更要急项目"，经 molink 窗口转述，本窗口未见原文）。
**更正（同日）**：用户澄清那个"更要急项目"就是 M-A～M-D 本身（原话："对面 更急的就是这个啊"；molink 窗口转述用户另一句："这些 都是 叫你 的 工作 因为 对面 搭建的时候 遇到了问题"）。所以 M-A～M-D 是 molink 窗口当前的施工；
openmm-ES 建议顺序 M-A → M-B（含 M-C）→ M-D，由 molink 窗口和用户定。S1–S6 仍不依赖它们；1120-09～13 的新原语模块按 M-B 的接口写（接口定了 molink 窗口通知）。

### 0.3 交给 molink 的需求清单（openmm-ES 这边需要的行为与验收；molink 自己定设计）

- **M-A Graph replay**：每步新坐标与 box；按值 globals 的变化（`setParameter`，含 umbrella / schedule / string 中心）必须生效——11-03 的独立模块实验观察到捕获后 globals 保留旧值（Atlas §5.4）；`setTableValues` + `updateParametersInContext` 后下一次力评估用新表（D1 时序不能变，表地址可能变）；邻居表重建 / 扩容；续跑后缓冲区重建。开关显式、默认关。验收：openmm-ES `tests/molink` 全套在开 / 关下逐位相同，含 crash-resume；capture / update / 重捕获 / 稳态 replay 分开计时；性能结论在 4090 / 5090。
- **M-B 多模块一个 Force**：触发条件是 TODOLIST 1120-09～13 的新原语会是独立 .so（空间 / 图 / 场），否则每个都要一个 Force、各自 gather 一遍。需要：同一 Force 内多个模块共享坐标 gather 与力散射、共享邻居表；模块之间先不需要互相读 CV 输出（组合在宿主 / 方法层做）。验收：多模块与分开多个 Force 的能量 / 力在舍入内相同，确定性归约不变。
- **M-C 跨 Force 邻居表**：如果 M-B 做了，同一 Force 内即可覆盖；否则需要跨 Force 共用一张表（d_max 取并集，各消费者自己截断）。
- **M-D CSE / 编译器**：KERNELCRAFT 的 CSE 输入应以 openmm-ES 的 CV 语义为准（`docs/physics_contract.md` §1，单位 / PBC / 周期 / 组点链式规则）；openmm-ES 的计划报告（请求数 / 唯一数 / 依赖）可以作为它的对拍参照。接入路线 = MOL-1。

## 1. 现状：已经共享的和重复的（源码核对，2026-11-20）

| | TorchForce 腿 | MOLINK 腿 |
|---|---|---|
| 一次作业的 Force 数 | 路径 A：所有静态 bias 的 CV 一个 TorchForce（`CVSet`）；路径 B：**每个表 CV 一个 TorchForce**（`_cv_torchforce`，`openmm_torchforce.py:194`），放进 CustomCVForce（设计稿 §4.2 已写明的代价） | 静态 bias 一个 MOLINKForce（`PathAMolink`，`molink_force.py:486`，只在有静态 bias 时建）+ 自适应 bias 一个（`PathBMolink` / `PathBPBMolink` / eABF）。**同一个 CV 若同时被墙和 MetaD 用，两个模块各算一遍** |
| 点（原子 / 组 COM） | 一个 CVSet 内去重（`cvset.py:57` `point_id`） | 一个模块内组点去重（`_group_index`，`molink_force.py:343`） |
| pair（coordination / contacts） | 按 (点, 点, pbc) 去重（`cvset.py:120`），多个 pair CV 共用 r² | **每个 pair CV 各自追加自己的 pair**（`_pair_entries`，`:109`），重叠的 pair 重复算 |
| MSD / 参考帧 | 按 (原子, pbc, optimal, 帧, 权重) 去重（`cvset.py:96`） | 每个 rmsd CV 一条 MSD 条目（`_msd_entries`，`:163`）；同一路径的 s / z 共用帧 |
| hydration / Steinhardt / 二级结构 | 各 CV 独立块 | 各 CV 独立；hydration 的邻居表每个 CV 一张（`hyd<CV index>`） |
| COMBINE | 参数只能是非 combine CV（contract §1：不嵌套） | 同左（`_combine_entries`，`:370`） |
| 每步 kernel | TorchForce：每个 Force 一次前向 + autograd 反向 | 一个模块每步按需发约 20 种 kernel（`ost_geom_bias.cu:3684–3739`），bias 在单线程 `geomBiasKernel` |

**结论**：重复主要在三处——① MOLINK 的"静态 + 自适应"两个模块；② MOLINK 的 pair 不跨 CV 去重；③ 嵌套组合做不了（功能缺口，PTP1B C2/C3
那类"多个距离/接触组合成一个 CV"现在写不出来）。TorchForce 路径 B 的"每 CV 一个 TorchForce"是 CustomCVForce 的结构约束（一个 CV
就是一个标量能量），**本稿不改它**；TorchForce 腿保持正确性参照的角色。

## 2. 设计

### 2.1 图（宿主侧，纯 Python，不 import torch）

新包 `src/om_sampling/cvgraph/`：

- **节点**：`point`（原子或组点：原子集合、center、whole）、`pair`（点对 + pbc，产出 r²）、`geom`（distance / angle / torsion /
  position，引用点）、`msd`（原子集、参考帧、权重、type、pbc）、`path`（msd 帧 → s / z）、`block`（hydration / Steinhardt / 二级结构 /
  gyrate，先作不可再分的叶子块）、`combine`（引用任意 CV 节点，**允许嵌套**，按拓扑序）、`output`（用户的 CV 名）。
- **规范键**（去重的依据）：节点的全部语义参数（原子按约定排序、单位、PBC 旗、参数的精确浮点值）；键相同 ⇒ 同一个节点。不用 hash
  （项目约定）：键就是元组本身。
- **计划**：拓扑排序 + 每类节点的唯一列表 + "请求数 vs 唯一数"计数 + 每个 output 的依赖子图。
- 输入是现有的 `CVSpec` 列表（语义不变）；输出给两个降级器（§2.2）。

### 2.2 降级

| 腿 | 做什么 |
|---|---|
| MOLINK | **S1 一个作业一个 MOLINKForce**：静态项（`term_*`）、自适应表（`table_*` / `pb_*`）放进同一个模块配置、同一组 CV（模块本来就支持 term + 表同在一个配置）。eABF（弹簧 + λ 对）先不合并（它要改 System 加虚拟粒子，单独处理，见 §5）。**S2 pair 跨 CV 去重**：模块加"唯一 pair 列表 + 每 CV 的项（pair 下标、权重、开关参数）"两级结构，r² 和单位向量每对算一次（模块 0.8.8）。**S4 MSD 去重**：键相同的 rmsd 条目合并（纯宿主侧，模块不改）。**S6 嵌套 combine**：combine 行按拓扑序排，`geomBiasKernel` 里正向逐行求值、反向逆序链式（模块 0.8.8） |
| TorchForce | 图的计划直接喂 `CVSet`（它本来就按类批量 + 点 / pair / MSD 去重）；新增 S6 嵌套 combine（按拓扑层逐层 `index_add`，仍是固定形状、无同步）。路径 B 结构不变 |
| §5.5 读数 | 与 TorchForce 腿相同的 float64 `CVSet` 读数图，跟着支持嵌套 combine，保证 colvar / Sidecar 样本两条腿一致 |

### 2.3 开关与消融（给 1120-07）

`run.cv_sharing`：`true`（默认，§2.2 全开）/ `false`（现有执行方式：两个模块、pair 不去重）。嵌套 combine 是功能，不随开关关掉
（关掉时嵌套配置直接报错）。计划报告写进 `run.json`。数值上：S2 / S4 预期与不共享**逐位相同**（同一对的同一算式只算一次）；S1 不逐位
（两个 Force 的力在 OpenMM 里相加 vs 模块内部相加，求和顺序不同），见 CG3。

### 2.4 计划报告（CG-0，先做）

`python -m om_sampling.cvgraph.report <config.yaml>`：每类节点的请求数 / 唯一数、MOLINK Force 数、预估每步 kernel 种类、pair 总数与唯一
pair 数、MSD 条目与唯一条目、每个 output 的依赖。只读 config 与 System，不建 Context、不占 GPU。DHFR 的测试配置（§4）先过一遍，
用数字确认 S1 / S2 / S4 在这些配置里确有重复，再动模块。

## 3. 不做 / 不变

- 不改 CV 的数学定义与 contract 语义（嵌套 combine 是在 contract §1 上**放宽一条限制**，要改 contract，见 CG2）。
- 不改 TorchForce 路径 B 的"每 CV 一个 TorchForce"。
- 不做原生 CUDA Graph（1120-14，归 molink，§0.2 M-A）；不做新原语（1120-09～13）；不做多 bias 组合（1120-08）；不动 molink runtime 与 `abi.h`；
  不做 ES-1 / R5（openmm-ES 侧的切换，单独排）。
- hydration / Steinhardt 的跨 CV 邻居表共享（S3）不进第一版：要等有"多个口袋 / 多组中心"的真实配置，计划报告先给出计数。
- 不新增会拦运行的门；`cv_sharing` 是否进运行身份见 CG3。

## 4. 验证计划（181，DHFR；用户："我们有先有的酶可以验证代码正确性"）

测试配置（都在 DHFR 23,558 原子上，CUDA mixed / double）：
- **A**：φ/ψ 若干扭转 + 上下墙（静态）+ WT-MetaD 表（同一组 CV）→ 测 S1；
- **B**：几十个 contacts CV，残基组相互重叠（同一批原子对出现在多个 CV 里）+ 一个 coordination → 测 S2；
- **C**：rmsd（squared 与不 squared 同一参考）+ pathmsd s / z → 测 S4；
- **D**：嵌套 combine：combine(combine(d1, d2), torsion, contacts) → 测 S6，并和手写的展开式比。

| 编号 | 内容 |
|---|---|
| CG-V0 | 计划报告：A–D 的请求数 / 唯一数与人工计数一致 |
| CG-V1 | 共享开 vs 关（同一 MOLINK 构建）：S2 / S4 能量与力**逐位相同**；S1 在 3 × 噪声界内（界 = TorchForce mixed vs double，同 M2a 推法） |
| CG-V2 | MOLINK vs TorchForce double：A–D 的 CV 值、能量、力在 3 × 噪声界内；嵌套 combine 对有限差分 |
| CG-V3 | runner：A 和 D 的 strict 运行 MD 崩溃续跑逐位；换表时序（D1）不变 |
| CG-V4 | 模块 create 报错（新键）逐条按文字核对；嵌套成环、引用不存在的 CV、combine 自引用按名字报错 |
| CG-V5 | 回归：`tests/molink`、`tests/torch_backend`、`tests/api`、`tests/spec` |
| 计时 | 181 上只做粗测（kernel 种类数、nsys launch 计数）；性能结论等 4090 / 5090（1120-04 / 1120-07） |

## 5. 用户决定（2026-11-20：Claude 问"CG1–CG5 都按建议定吗？"（问句里写明 CG3 是一道会拦续跑的门），用户："可以"——全部按建议）

| # | 问题 | 建议 |
|---|---|---|
| CG1 | 第一版范围 | CG-0 计划报告 + S1（一个作业一个 MOLINKForce，不含 eABF）+ S2（pair 跨 CV 去重）+ S4（MSD 去重）+ S6（嵌套 combine，两条腿）。S3（hydration / Steinhardt 共享邻居表）和 eABF 合并放第二版 |
| CG2 | 嵌套 combine 放宽 contract §1 | 允许 combine 的参数是 combine（输出非周期，嵌套层不再 wrap，和 PLUMED COMBINE 套 COMBINE 一致）；禁止成环；嵌套深度不设上限（拓扑序求值）。先用 `plumed driver`（181 `plumed4dev`）对一个嵌套 COMBINE 实跑核对 |
| CG3 | `run.cv_sharing` 是否进运行身份 | S1 改变力的求和顺序、轨迹不逐位，所以建议**进 identity**：同一输出目录换开关续跑时按名字报错（和换平台一样）。这是一道会拦续跑的门：防的是"一半轨迹共享、一半不共享"混在一条轨迹里；误拦的代价是用户换开关要换输出目录 |
| CG4 | 模块版本 | S2 + S6 进模块 0.8.8（按你 11-13 的"第三位"规则）；先编到实验目录，测完你说"换"再换（同 PM3） |
| CG5 | 默认值 | `cv_sharing: true`（共享默认开）；`false` 只给消融和排错用 |
| ~~CG6~~ | ~~和 KERNELCRAFT 的 CSE 是否统一~~ | **已由用户定（2026-11-20 "你把他的分工全部丢过去"）：通用 CSE / 编译器归 molink，见 §0.2** |

## 未确认（Claude 推断）

- S2 的收益只在 pair CV 之间确有重叠时出现；DHFR 测试配置 B 是人为构造的重叠，真实体系（PTP1B C3）的重叠比例要等 1120-03 的 CV 清单。
- S1 省下的是"同一 CV 在两个模块各算一遍"和一次模块调度；对只有一个自适应 bias、没有墙的作业没有收益。
- 单线程 `geomBiasKernel` 在 CV / 项很多时可能成为瓶颈（Atlas §5.1 也提到），本稿不改它；要不要拆，等 1120-07 的 profile。

## 6. 实现记录（2026-11-20，Claude；证据 `experiments/2026-11-20_cvgraph/RESULTS.md`）

- **CG-0 计划报告**：`src/om_sampling/cvgraph/plan.py`；DHFR A–D 和复杂负载上确认了 S1 / S2 / S4 的重复（数字见 RESULTS）。
- **S6 嵌套 combine**：已实现（两条腿 + 模块 0.8.8 + PLUMED 输入），PLUMED driver 对拍通过（CG2 的前置核对），MOLINK vs TorchForce、有限差分、
  无嵌套时 0.8.8 == 0.8.7 逐位、路径 B、create 报错都通过。
- **S1 一个作业一个 MOLINKForce**：已实现（`PathAMolink(merge=True)` + 表模块接管 term 与全局参数；`run.cv_sharing`；identity 平台节
  `molink_merged_force` 只在合并时写，续跑跟随 identity，显式矛盾按名字拒绝 = CG3）。偏离设计稿的一点：§2.3 原写"`cv_sharing` 进 identity"，
  实现为"合并这件事进 identity"，这样 11-20 以前的作业续跑不被拦（全局规则 §8.3）；用户定的 CG3 意图（不让一条轨迹混两种布局）不变。
- **S2 / S4（用户 2026-11-20 "可以做"）**：S2 已实现（模块 0.8.8 `pair_share`，`pairSharedKernel`；共享开 / 关逐位相同）；S4 只做 S4-lite（完全相同的 rmsd 变成 COMBINE，
  只算一个 MSD）——通用版要重构 MSD 梯度路径、收益只是一个小 MSD，不做。两者都由 `run.cv_sharing` 控制（默认开），数值不变所以不进 identity。
- **计划报告**另有 `molink_shared` 一节、命令行 `python -m om_sampling.cvgraph.report`、run.json 的 `cvgraph` 记录（§2.3 / §2.4 补齐）。
- `build/molink/` 仍是 0.8.7（CG4）；0.8.8 在 `experiments/2026-11-20_cvgraph/build_v11/`。
