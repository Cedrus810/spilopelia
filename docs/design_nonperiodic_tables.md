# 路径 B 非周期表：设计方案（2026-10-19，待用户定）

**状态（2026-10-19）：用户已定 N1–N4（全部按建议，见第 5 节），已实现并验证 S1、V1–V5 和 GPU 冒烟；V6（FES）
已在 183 上跑完：重加权 FES 与精确解在统计误差内一致（`experiments/2026-10-19_wtmetad_fes/RESULTS.md`）。** 证据：`experiments/2026-10-19_nonperiodic_tables/RESULTS.md`；约定已写进
`docs/physics_contract.md` §5 和 `docs/protocol.md` §3。

**依据（已全文读完）：** `OpenMM_ES_Plan_v0.3.md`（§4.2、§7.2、§7.6、§10 Phase 4、§11）、`docs/physics_contract.md`（§5）、
`docs/protocol.md`（§3、§5）、`docs/HANDOVER_2026-10-17.md`、`docs/STATUS.md`。下面引用的源码行号都是 2026-10-19 当场读过的。

## 1. 为什么先做这一项

§7.6 的路线里，P1 是"coordination / contacts 上的 MetaD、WT-MetaD"，P2 是 OPES_METAD。这些 CV 都是非周期的。现在路径 B
只支持 [−π, π] 上的周期 CV（contract §5 "Limits"），所以：

- Phase 4 首批做的 coordination / contacts（`docs/phase4_initial.md`）只能用于静态 bias 和读数，**不能用来做 MetaD**；
- 后面要做的 OPES，只要是非周期 CV，也要用到同一个提交通道；
- 解析模型（§7.5，`examples/analytic_models`，x 坐标是非周期的）上没法跑 MetaD，
  所以 WT-MetaD 至今还**没有任何 FES 层面的检查**（HANDOVER "Not covered"）。
  非周期表做出来以后，这一项就能做：在有精确解的双阱上跑 WT-MetaD，拿 FES 和精确解比较。

## 2. 现状（代码，2026-10-19 读过）

| 位置 | 现在的行为 |
|---|---|
| `runtime/openmm_torchforce.py:187-191` | `PathBMetaD` 遇到非周期 CV 就报 `NotImplementedError`；周期 CV 的网格必须是 [−π, π] |
| `runtime/openmm_torchforce.py:181,225-228` | 表的形状和 `Continuous{1,2,3}DFunction` 的 periodic 参数都写死成 `True` |
| `sidecar/methods/metad.py:54,102-106,143-145,176-186` | `PlumedGrid` **已经有非周期分支**：节点数为 nbin + 1；hill 的支撑区在边上截掉；样条在最后一个节点处停下；导出表格时不重复首节点。原来没有测试；**2026-10-19 V2 已与 PLUMED 对照通过**（`tests/metad/test_metad_grid.py` 的非周期用例，hill 中心逐位相同，V ≤ 7e-15 kJ/mol） |
| `sidecar/methods/metad.py:87-92` | `cell()` 遇到 CV 在网格外就抛 `ValueError`，与 PLUMED 一致 |
| `sidecar/methods/metad.py:212-213` | 每个轴的周期性取自 CV 的 `period` |

**推断（2026-10-19 读 `sidecar/worker.py`、`runtime/sidecar_client.py` 核实：lane 异常一律回 `INTERNAL` 并退出，
client 对 `INTERNAL` 只记日志、靠进程退出触发 relaunch；现已改为 `CV_OUTSIDE_GRID`，见 protocol §3）：** Sidecar 里 `cell()` 抛出异常以后，method lane 发 `ERROR INTERNAL`，worker 退出（protocol §3）；MD 把它当作崩溃，
relaunch 后重放同一个样本，再崩溃，直到 `max_relaunches` 用完才报 `SidecarError`。也就是说，"CV 出了网格"现在会表现成反复崩溃，
而不是一个清楚的报错。

## 3. 外部事实

### 3.1 PLUMED 2.10（`/home/ruigengji/plumed-2.10.1/src`）

- **非周期网格的节点：** dx = (GRID_MAX − GRID_MIN)/GRID_BIN；共 nbin + 1 个节点，从 GRID_MIN 到 GRID_MAX，两端都包括
  （`tools/Grid.cpp:279-283`，内部把 max 加了一个 dx）。我们的 `PlumedGrid` 已经照此移植。
- **hill 的支撑区在边上直接截掉**，不折回（`tools/Grid.cpp:78-83`）。
- **CV 在网格外就报错，停止运行：** `MetaD::getBias` 调 `Grid::getValue`（`bias/MetaD.cpp:1870`），下标越界时报
  "Looking for a value outside the grid"（`tools/Grid.cpp:111`）。PLUMED 每步都计算 bias，所以 CV 一出网格它当步就会停。
- **INTERVAL**（`bias/MetaD.cpp:117-134, 963-978`）：只能用于一维、非周期的 CV。设了以后，在区间外 bias 取边界上的值，力为 0；
  hill 照常沉积。开了网格时，所有网格节点上的值都按"把 CV 夹到区间里"来算（`:2004-2012, 2065-2079`），
  所以区间外的节点存的是常数、导数为 0。如果 hill 的支撑区越过区间边界，整张网格都要更新（`:1850-1853`）。

### 3.2 OpenMM 8.5.2（openmm_dev 的头文件和 `openmm/app/metadynamics.py`）

- **非周期 `Continuous{1,2,3}DFunction` 用自然三次样条插值（两端二阶导为 0），超出范围时函数值为 0**
  （`include/openmm/TabulatedFunction.h:92-94, 142, 207`）。**S1 已核实（2026-10-19，1D / 2D，Reference double、CUDA
  double、CUDA mixed）**：插值是自然样条，与 scipy 的独立实现相差在舍入误差内，not-a-knot 反向对照相差 0.10；表外的能量和力都
  正好为 0；`min` / `max` 夹取能用，表外取边界值、力为 0。证据：`experiments/2026-10-19_nonperiodic_tables/RESULTS.md`。
- **2D / 3D 表只有一个 `periodic` 参数，管所有轴**（`TabulatedFunction.h:152, 221`）。所以"周期 + 非周期"混合的表没法直接表达。
  OpenMM 自带的 Metadynamics 也是直接拒绝混合的情况（`metadynamics.py:132-134`）。
- 表的节点就是 PLUMED 的那 nbin + 1 个节点：首节点在 min，末节点在 max。

## 4. 问题和方案

### 4.1 CV 出了网格怎么办（最关键）

如果什么都不做，OpenMM 的表在网格外为 0。CV 越过 GRID_MAX 时，bias 从 V(max) 直接跳到 0。OpenMM 不会为这个跳变产生冲击力，
所以体系在网格外感觉不到 bias，能量也不守恒，采样到的分布不再是 exp(−β(U+V))。而我们只在段边界读 CV（§5.5），
两次读数之间这种越界是看不见的。PLUMED 不会有这个问题，因为它每步都检查，一出网格就报错。

| 方案 | MD 这边 | 段边界读数时 | 和 PLUMED 的关系 |
|---|---|---|---|
| A：什么都不加 | 网格外 V = 0（跳变） | CV 在网格外时报错 | 网格内一致；网格外 PLUMED 会报错，我们会悄悄跑出错误的动力学 |
| **B（建议）：夹到网格范围 + 读数时检查** | 表达式写成 `table(min(max(s, GRID_MIN), GRID_MAX))`：网格外 V 取边界值，力为 0，能量连续 | CV 在网格外时报错（与 PLUMED 一致），给出清楚的错误，不再反复崩溃 | 网格内完全一致。两次读数之间的越界，PLUMED 会报错，我们看不见，但动力学是连续的；这一条写进 contract 当作已知差异 |
| C：B 再加可选的 `interval: [lo, hi]` | 同 B；Sidecar 按 PLUMED 的 INTERVAL 填网格（区间外存常数） | 同 B | 与 PLUMED `INTERVAL` 逐项一致，可以拿 `plumed driver` 对照。只能用于一维，与 PLUMED 相同 |

建议采用 B，并把 C 作为一维的可选项一起做。理由：C 改动很小，又有现成的参照（PLUMED 的 INTERVAL 可以直接对照）；B 解决的是网格边界处能量跳变这个正确性问题。
示例配置在网格内侧加上路径 A 的 `upper_wall` / `lower_wall`，这也是 PLUMED 手册推荐的做法（`MetaD.cpp:129-130`）。

"读数时 CV 在网格外就报错"有出处：PLUMED 本身就是这样的行为，Sidecar 现在的 `cell()` 也已经会报错，不是我新发明的门。
需要改的只是报错的方式：
- MD 每次读数（每个段边界都有）之后，先检查 CV 是否在网格内，在外就直接抛 `MetaDGridError`（step、CV 值、网格范围），不发给 Sidecar；
- Sidecar 那边作为第二道保险：method lane 遇到网格外的 CV，回 `ERROR CV_OUTSIDE_GRID`（新的错误码），MD 收到后直接报错，
  不 relaunch。protocol.md §3 加这个错误码。

### 4.2 混合周期（例如 φ + coordination）

| 方案 | 做法 | 代价 |
|---|---|---|
| **i（建议先这样）：拒绝** | 一个 MetaD bias 的所有 CV 要么全是周期的，要么全是非周期的，混合时在启动时报错（与 OpenMM 自带的 Metadynamics 相同） | φ + coordination 这类组合暂时做不了 |
| ii：给周期轴加 padding | 整张表用非周期表；周期轴扩展到 [−π − p·dx, π + p·dx]，padding 区填周期像的值。Sidecar 的网格仍然按周期处理，只在导出表格时加 padding。torsion 的值本来就在 (−π, π] 内，不需要额外折回 | 周期轴上的插值变成"自然样条 + padding"，不再是 OpenMM 的周期样条。端点影响按节点衰减（三次样条大约每个节点衰减 2 − √3 ≈ 0.27 倍，这是理论值，没有实测），p 要靠实测确定；表也会变大 |
| iii：等 Phase 4.5 | `PythonTorchForce` 不需要网格 | 要等上游发版 |

建议先做 i。如果你要用 φ + coordination，再把 ii 当作单独的一步来做，先量化 padding 的误差。

### 4.3 插值与 PLUMED 的差异

在网格内部，情况和周期表一样：OpenMM 用三次样条，PLUMED 用带存储导数的 Hermite 插值，这个差异已经在 contract §5 里量化过。
非周期表多了一个边界问题：OpenMM 在两端用自然边界条件（V'' = 0），而 PLUMED 在两端也用 hill 算出的导数。
所以最外面几个格子里的差异可能比网格内部大。打算的处理：
**把内部格子和边上格子分开量化，写进 contract，当作已知差异，不当成 bug。** 不额外加修正。

### 4.4 规格（spec）

- 非周期 CV 的 `grid_min` / `grid_max` 可以是任意浮点数（要求 max > min），`grid_bin ≥ 1`，与现在相同。
- 每个轴是否周期由 CV 本身决定，用户不另外写。
- 周期 CV 的网格仍然必须是 [−π, π]。
- `interval`（如果采用方案 C）：只能用于一维、非周期的 CV，要求 `grid_min ≤ lo < hi ≤ grid_max`，与 PLUMED 相同。
- `state.json` 的大小不变（表的节点数仍然是 Π(nbin + 1)）。

## 5. 用户决定（2026-10-19：“可以”，四条全部按建议）

| # | 问题 | 决定 |
|---|---|---|
| N1 | CV 出网格时的语义 | 方案 B：表达式夹到网格范围 + 读数时报错 |
| N2 | 要不要把 PLUMED 的 `INTERVAL`（一维）一起做 | 做（方案 C），因为可以拿 PLUMED 对照 |
| N3 | 混合周期 | 先拒绝（i）；需要时再单独做 padding（ii） |
| N4 | 第一个验证用的 CV / 体系 | 先用解析双阱的 x（`examples/analytic_models`，有精确 FES，跑在 Reference 和 CUDA 上），再用 ala2 的一个 distance 或 coordination 做 GPU 冒烟 |

## 6. 验证计划（定了以后再做；都在 181 上做，因为 `plumed4dev` 只能在 181 上跑）

容差都按 §11 的原则，从实测噪声或舍入误差界推出来，不预先拍数字。

| 编号 | 内容 | 规模 |
|---|---|---|
| S1 冒烟（已做） | OpenMM 非周期表在 Reference 和 CUDA（mixed / double）上的实际行为：节点值是否原样还原；插值是否等于自然样条（用 scipy 的 `CubicSpline(bc_type="natural")` 独立算一遍）；表外的值和力；`min` / `max` 夹取时能量和力是否正确。这一步验证 §3.2 的【未核实】 | 几分钟 |
| V1 | G0 的四项，换成非周期表再做一遍（读出的 CV、链式法则力与有限差分、段边界提交的时序） | 几分钟 |
| V2 | Sidecar 网格与 `plumed driver` 重放的对照：一维和二维，包括 hill 支撑区被网格边截掉的情况和 WT；扩展 `test_metad_grid.py`；沿用现有的舍入误差界 | 约 1 分钟 |
| V3 | 如果采用 C：拿 `INTERVAL` 与 PLUMED 的 `INTERVAL` 重放对照，包括"支撑区越过区间、整张网格都要更新"的情况 | 约 1 分钟 |
| V4 | 量化表格插值与 PLUMED 样条的差异，内部格子和边上格子分开统计 | 几分钟 |
| V5 | runner：strict 单 walker 与本地参考逐位一致，续跑逐位一致，多 walker 的 hill 与 `WALKERS_MPI` 一致；CV 出网格时报错清楚、不反复崩溃。每项都配反向对照（例如不夹取时能看到能量跳变；把 periodic 标志写错时能被检测出来） | 约 5 分钟 |
| V6（长任务，要先报计划） | 在解析双阱上跑 WT-MetaD，拿 FES 和精确解比较。这是 WT-MetaD 的第一次 FES 层面检查 | 不知道要跑多久，先冒烟实测 |

## 7. 会改到的文件（开工时）

`runtime/openmm_torchforce.py`（`PathBMetaD`：去掉周期限制，按 CV 设置 periodic 标志，加夹取表达式，拒绝混合周期；
`SidecarRunner`：读数时检查网格）、`spec/bias.py`（`interval`，以及校验）、`sidecar/methods/metad.py`（INTERVAL 的取值，
网格外时给出带类型的错误）、`sidecar/worker.py` / `multi.py`（`CV_OUTSIDE_GRID`）、`diagnostics/plumed_driver.py`
（非周期和 INTERVAL 的重放）、`tests/metad`、`docs/physics_contract.md` §5、`docs/protocol.md` §3。

## 8. 不做

- 不做 `GRID_*` 以外的、非网格的 MetaD（路径 B 本来就靠网格）。
- 不做超过 3 维的表（等 Phase 4.5）。
- 不做 PLUMED 的 `GRID_WFILE` / `GRID_RFILE`。
- 方案 B 里的夹取，不在网格边界上另加平滑（那会改变 bias 的定义）。

## 9. 实现中发现的问题（2026-10-19）

- **OpenMM 在表的最后一个节点附近会 abort。** OpenMM 按 min + i·(max−min)/(n−1) 计算节点，舍入误差可能让最后一个节点落在
  max 之下（例如网格 [−0.8, −0.3]、20 bin 时，最后一个节点是 −0.30000000000000004）。参数如果落在这个节点和 max 之间，
  SplineFitter 会抛 C++ 异常，进程直接 abort，Python 层接不住。Reference 和 CUDA 上都会这样，因为 CustomCVForce 的表达式在主机端求值。
  夹取到 max 正好会让参数落进这段区间；即便不夹取，CV 恰好落在这里也会触发。修法：表两端的夹取限往里收 8 ulp。
  证据：`s1b.log`。
- **PLUMED 的 INTERVAL 在紧挨边界的那个格子里并不平**（那个格子内侧的节点保留着导数），区间外要到一个格子以外才是常数。
  我们的移植与 PLUMED 一致；MD 端在区间边界处夹取，所以在这一个格子里与 PLUMED 有差别，差值已量化并写进 contract §5。
- **在最外侧两个格子里，自然样条的力误差比 PLUMED 大**（V4：dV/ds 最大 6.4，PLUMED 为 0.31）。可行的改进是：MD 的表向网格外
  多延伸几个节点，这些节点的值由 Sidecar 按同样的 hill 算出，夹取仍停在 GRID_MAX，这样自然样条的端点就落在用不到的区域。
  这一条**还没做**，要不要做由用户决定。
