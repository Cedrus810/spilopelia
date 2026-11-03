# 2026-11-03 · 二维子采样 eABF + CZAR（设计稿 §7.3 ②-a 收尾）：实现与正确性（B-V1–B-V5）

设计：`docs/design_abf_2d.md`。用户决定 B1–B6 全部按建议：对"B1–B6 按建议定吗？"答"跑起来"，确认只走 TorchForce 路径 B 后答"好的 继续开工"（2026-11-03）。
计划当前这一步：设计稿 §7.6 P3 的 ②-a 收尾。这次只验证正确性；B-V6（FES）是长任务，没跑。
开工前（2026-11-03）查过 180 / 181 / 183，没有 openmm-ES 进程（核心冻结已由用户解除，memory 有记录）。

## 改了什么

| 文件 | 改动 |
|---|---|
| `spec/bias.py` | `eabf` 允许 1 或 2 个 CV（3 个拒绝，B1）。两个 CV 走新的 `_init_eabf_2d`：网格逐 CV；kappa / tau / maxfactor 可以是标量或逐 CV；墙是逐 CV 的 `[{at, kappa} 或 null]`。一个 CV 的路径不变 |
| `sidecar/methods/eabf.py` | 新增 `DRRGridND`（PLUMED 的 N 维地址，第一个 CV 变化最快；逐轴 log 计数差分；逐分量 MAXFACTOR 夹取，照 DRR.cpp:429）、`GradientIntegrator`（设计稿 §2.1–§2.2：bin 边节点、按"面"最小二乘、节点 Laplacian、splu 只分解一次）、`EABF2DMethod`、`eabf_constants_nd`、离线 `czar_fes_2d`（B5）。两个 CV 时由 `EABFMethod(config, options)` 返回 `EABF2DMethod`；一维的类和代码一行没动 |
| `runtime/openmm_torchforce.py` `PathBEABF` | 两个 CV 走新的 `_init_2d`：两对虚拟粒子，各自一个 k = 0 的键；无 PBC 时各自 tether，第二对的原点在 y 方向偏 0.5 nm；`CustomCVForce` 里两根弹簧，加 `Continuous2DFunction`，再加逐轴的墙。`dummy_positions`、`aux_from_state`、`set_values` 按维数分支，一维分支与原来逐字相同 |
| `tests/eabf/test_eabf_2d.py`（新） | B-V1–B-V4 |
| `tests/eabf/test_eabf_estimators.py` | `test_spec_validation` 原来断言"两个 CV 被拒绝"，按 B1 改成"三个 CV 被拒绝" |
| `before/`、`src_before/` | 改动前的三个源文件，以及用它们拼出的完整源码树（给一维逐位对照用） |

## 结果（181；CPU 测试日志 `tests/_out/eabf_2d_2026-11-03.log`，回归日志 `tests/_out/eabf_spec_2026-11-03_2d.log`）

| 检查 | 结果 |
|---|---|
| B-V1 估计量 vs 独立 numpy 参考（4000 个样本；非周期 28×27 含网格外样本、恰在边上和 max 上的样本；周期 20×18，λ 漂移跨几个周期；第二轴 MAXFACTOR 0.7） | 计数完全相同；累加力、逐样本 bias 力、CZAR 梯度：非周期逐位相同，周期 ≤ 7.7e-12（舍入界 9.1e-9） |
| B-V1 反向对照 | 两轴交换后再换回来：逐位相同；把 PLUMED 顺序的网格当成第二轴最快来读：差 385；CZAR 去掉 −kT ∂ ln ρ 项：差 190 |
| B-V1 状态存取 | 存进 JSON、读回、再喂 200 个样本：状态和表都与不中断的一样 |
| B-V2 积分器 | 光滑势的 bin 中心梯度 → 节点势：网格每加密一倍误差降为 1/3.74、1/3.75（非周期）和 1/4.03、1/4.00（周期），即二阶。纯旋度场 → max \|U\| 1.7e-3（同样大小的梯度场是 0.99）。零场 → 0。一维 = 累加和（差 2.6e-16）。同一输入逐位相同。一次求解 0.3 ms（16×16）、约 1 ms（32×32）、4–4.6 ms（64×64） |
| B-V3 力（Reference，MullerBrown2D 一个粒子，CV = 它的 x, y） | 表取双线性函数（OpenMM 的双三次样条能精确还原）：能量差 ≤ 4.5e-13，力差 ≤ 1.2e-12（界 5.1e-10 / 3.9e-10），有墙、λ 出网格夹取都覆盖；λ 读数 0 误差 |
| B-V3 周期（5 个原子链上的两个二面角） | λ 放在表节点上：能量 = 节点值 + 弹簧，差 5.7e-14（检验表的布局）；力 vs 中心差分 2.5e-6（\|F\| ≤ 527） |
| B-V4 runner（Reference，MullerBrown2D，1000 步，strict） | Sidecar 与进程内 lag-1 参考逐位相同（含虚拟粒子的位置、colvar、Sidecar 状态；10 次提交）；lag 0 的对照在第一次提交后的下一个边界（225）分开；MD 带待提交更新崩溃，续跑后与不中断的逐位相同 |
| B-V4 一维不变（`regress_1d.sh` / `.log`） | A-V3 那条一维 strict 运行，改动前的源码树 vs 改动后：colvar.dat、17 次提交、末态位置和速度、Sidecar 状态全部逐位相同。两次加载的包路径都核对过：第一次脚本被 `tests/conftest.py` 的 sys.path 带回 `src/`，那次结果作废，修正后重跑 |
| 回归 | `tests/eabf` + `tests/spec`：95 passed（88 s） |
| B-V5 GPU 冒烟（`gpu_smoke_eabf2d.py`，ala2 φ/ψ 周期 36×36，CUDA mixed，CUDA Graphs，PME，2080 Ti） | strict 10000 步（含启动 43 s）：λ 跟着 φ/ψ（平均差 0.14 / 0.13 rad），401/401 个样本计入，λ 网格 89 格、ξ 网格 70 格有样本，27 次表提交；async 4000 步：161/161 个样本，3 次提交；没有 relaunch；`/dev/shm` 干净。用最终状态离线算表 3.1 ms/次 |

**B-V5 在 fulda（RTX 5090，sm_120）上重跑（2026-11-04；用户"5090 的 fulda空出来了 你可以赶紧去试验"）**：同一个脚本，`SMOKE_TAG=_fulda`，
`gpu_smoke_fulda.sh` / `gpu_smoke_fulda.log` / `gpu_smoke_fulda.json`。19:44 启动时 fulda load 0.00、GPU 空闲。
- strict 10000 步（含从 NFS 启动，83.6 s）：401/401 个样本计入，λ 跟着 φ/ψ（平均差 0.14 / 0.14 rad），λ 网格 88 格、ξ 网格 80 格有样本，26 次表提交。
- async 4000 步：161/161 个样本，3 次提交，没有 relaunch。
- 结束后 fulda 上没有残留进程，`/dev/shm` 干净。这是二维 eABF 第一次在 sm_120 上运行。墙钟时间包含启动，不是性能数字。

### 中途发现、已处理

- **周期情形的 B-V1 第一次差一个计数。** 原因是测试故意放在 bin 边上的样本 λ₁ = −π + 7·(2π/20)：PLUMED 的周期包回（mid + `Tools::pbc`）和参考实现的 `np.mod` 舍入方向不同，分到相邻两格（6 / 7，已诊断）。两种结果都合法。周期情形改为放在边旁 1e-9 处；恰在边上的检查留给非周期情形，那边逐位相同。

## 语义差别（写进 contract §5.2）

- **二维时只有 bias 力场的保守部分作用在 λ 上（B2）。** PLUMED DRR 每步直接施加逐格的力；我们交的是最小二乘势能表。
- 其他差别与一维相同：只在段边界取样；λ 由体系的积分器推进；bias 经样条施加。

## 没做

- B-V6：MullerBrown2D 上的 FES 检查。这是长任务，跑之前报计划。
- 三维（B1 拒绝）；多 walker；PLUMED 对照（本地 PLUMED 没有 DRR）。
- 性能：表的大小、Sidecar 求解在 strict 关键路径上的占比，都没在目标卡上测。
