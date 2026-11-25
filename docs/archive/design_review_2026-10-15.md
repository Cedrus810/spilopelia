# 设计审阅：OpenMM_ES_Plan.md v0.2 × 当前环境与决定

**审阅基准：`OpenMM_ES_Plan.md` v0.2（已全文读完）**
**日期：2026-10-15 ｜ 审阅人：Claude ｜ 状态：已结案，用户的决定已经并入 `OpenMM_ES_Plan_v0.3.md`（见文末 §5）。**

## 必读（开工前全部读完）

- `OpenMM_ES_Plan.md`：被审阅的设计稿。
- `CLAUDE.md`：本次审阅所依据的环境和决定（TorchForce 起步、不做 openmm-plumed、2080 Ti 开发、4090/5090 测性能）。

## 0. 审阅依据（已核实的事实）

| 事实 | 核实方式 |
|---|---|
| openmm_dev 里装的是 openmm-torch 1.5.1，只有 `TorchForce` | `openmmtorch.py` 里只有 `class TorchForce` |
| 1.5.1 的 `TorchForce` Python API 没有 `setParticles`，也没有 `updateParametersInContext`；有 `addGlobalParameter`、`addEnergyParameterDerivative`、`setOutputsForces`、`setUsesPeriodicBoundaryConditions`、`setProperty` | `grep "def " openmmtorch.py` |
| OpenMM 自带的 `app.Metadynamics` 实现方式：`CustomCVForce('table(...)')`，每次沉积后调 `setFunctionParameters` 再调 `updateParametersInContext` | `openmm/app/metadynamics.py:127,221-224` |
| conda-forge 上没有支持 openmm ≥8.5 的 openmm-plumed；我们决定不做 openmm-plumed | api.anaconda.org；用户决定 |
| PLUMED 单机版装在 `./plumed4dev/`（不带 MPI） | `ls`；用户说还没 install 完 |
| 181 上有 `/usr/bin/nsys`、`/usr/bin/ncu` | `which` |
| mlcolvar 不装，只作参考（依赖冲突：pydantic<2、scikit-learn<1.8、lightning、KDEpy） | pyproject 和环境对比 |

## 1. P0：不改就没法按计划推进

### R1. §3、§4 和 Phase 0/1 都是按 `PythonTorchForce` 写的，`TorchForce` 1.5.1 和它有四点不同

涉及：§3 `value_and_force(...) -> energy, forces, observables`；§4.1 示例代码；§4.2 第 1、2、6 条；§10 Phase 0 第 3 条、Phase 1 第 4 条；§14 第 1 条。

1. **没有 `setParticles`**：每一步模块都会收到全部 N 个原子的坐标，取 CV 原子子集要在模块内部用 index gather。§4.2 第 2 条"用 setParticles 缩小输入"做不了。
2. **只能输出能量（和可选的力）**，不能输出 observables，所以 CV 值没法顺着 force 计算带出来。这一点牵连到 R5。
3. **context 里的模块没法更新**：在运行中，只能通过 global parameter（标量，`context.setParameter`）改变模块行为。hills、grid、模型权重都不能在运行中替换。这一点牵连到 R2。
4. **模块必须能过 TorchScript**：§4.2 第 6 条（`torch.compile`）不适用。TorchForce 的 CUDA 插件支持 `useCUDAGraphs` 和 `CUDAGraphWarmupSteps` 两个属性（已用 `strings libOpenMMTorchCUDA.so` 核实，内部是 `at::cuda::CUDAGraph` 的 capture / replay）。它和 `torch.compile` 是两套机制；实际效果要冒烟测。

**建议**：把 §4 改写成 "TorchForce V1 + PythonTorchForce V1.x"，契约 §3 不变。`observables` 在 TorchForce runtime 下改成"另一条路径获取"（见 R5）。

### R2. Phase 3 MetaD 的 bias 更新机制在 TorchForce 下还没有定义（**会决定架构**）

R1 第 3 点意味着：§5 里"Sidecar 制备新 bias → MD 在边界提交"，在 TorchForce 下没有可以用来提交的通道。候选方案：

| 方案 | 做法 | 优点 | 代价 / 风险 |
|---|---|---|---|
| **(a) 照搬 OpenMM `app.Metadynamics`** | 每个 CV 用一个 `TorchForce`（它的能量就等于 CV 值），作为 `CustomCVForce` 的 collective variable；bias 用 `table()` 网格表示，沉积后调 `setFunctionParameters` 和 `updateParametersInContext` | OpenMM 自己就是这么做的，更新机制有现成的先例；strict 的提交边界天然清楚 | 一个 CV 对应一个 Force，要多次前向计算，和 §4.2 第 1 条（合并成一个 callback）冲突；网格最多 3 维；用网格而不是逐个 Gaussian 求和，和 PLUMED 对照时，PLUMED 也要开 `GRID_*`；**`TorchForce` 能不能当 `CustomCVForce` 的 CV、CUDA 上开销多大，都【未核实】** |
| (b) global parameter 装 hills | 用固定数量的标量参数存 hill 中心和高度 | 不用重建 context | 只能装几十个 hill，实际不可用 |
| (c) 每个 PACE 重建 | 每次沉积后序列化新模块，再 `reinitialize` context | 支持任意形式的 bias | reinitialize 的开销不知道，体系越大越贵；还要注意：已知 OpenMM 8.5.2 CUDA 上 `reinitialize(preserveState=True)` 会保留旧的逆质量，这类保留状态的坑要防 |
| (d) 等 `PythonTorchForce` | Phase 3 推迟到 openmm-torch 发新版之后 | 架构最干净 | 进度受上游控制 |

**建议**：Phase 0 就冒烟测 (a)：TorchForce 放进 CustomCVForce，看能不能跑、单步耗时多少，以及 `updateParametersInContext` 每次要花多少时间。这些数据决定 Phase 3 怎么写，越早知道越好。(c) 的 reinitialize 开销也顺便测一次，做对照。

### R3. 不做 openmm-plumed 之后，PLUMED oracle 的范围要缩小

涉及：§8（PLUMED = oracle）、§11、§12 第 3 项、§10 Phase 0 第 4 条和完成判据（`T_plumed`）、Phase 3 第 3 条。

- **还能做**（用 `plumed driver` 离线按帧算）：CV 值、bias 能量、每个原子上的力、WT-MetaD 沉积序列的重放。做法是把我们 MD 跑出的轨迹喂给带同样 `METAD` 参数的 driver，比较两边的 HILLS。§11 的前四行都能覆盖。
- **做不了**：§12 第 3 项 `T_plumed`（OpenMM+PLUMED 的 ns/day）；用 PLUMED 驱动整段 MD 去比系综。
- **要改**：Phase 0 完成判据改成 `T_base / T_torch / T_native`，再加上 driver 给出的能量和力对照。
- **项目动机测不到**：用户说的动机是"在高端 GPU 上，PLUMED 的 CPU CV 计算成了瓶颈"，可这个基线我们自己测不了，只能引用文献或者别人的数字。性能评估以什么为基线，需要用户来定。

## 2. P1：要写进设计稿，但不挡开工

### R4. 硬件和性能评估

- §11 Device 行里写的 1080Ti、3090、4090，和实际情况不一样。实际是：2080 Ti 用来开发和查正确性，4090 / 5090 用来测性能。
- 设计稿里没写项目动机（高端卡上 CV 才会成为瓶颈），建议补进 §0 或 §12。在 2080 Ti 上测出"没有加速"，不能拿来否决方案。
- 5090 是 sm_120，openmm 8.5.2 cu129 构建加上 torch 2.12 能不能在上面跑，还没验证过，上卡前要先冒烟。高端卡如果走 PBS 临时节点，按全局规则 §4.5 办。

### R5. Sidecar 拿 CV 样本的路径没有定义

§5.1 和 §6.1 都默认 MD 每一步就能拿到 CV 值，但 TorchForce 不输出 observables（R1 第 2 点）。可选做法：

- 如果选了 R2(a)：用 `CustomCVForce.getCollectiveVariableValues(context)` 读，每次读都是一个同步点；
- 否则：每隔 N 步 `getState(positions)`，在 GPU 上另跑一次同一个 Torch CV 图。这样每次采样要多做一次 D2H 和一次重算。

不管哪种，**采样频率都直接决定同步开销**。§12 已经列了"同步点"，建议补一句"每次采样计一个同步点"。

### R6. 提交边界要写清楚，等于 `integrator.step(n)` 的分段边界

在 TorchForce 和 R2(a) 下，所有参数提交都只能发生在 Python 两次调 `integrator.step()` 之间。这样 strict 更好办了：每段跑 PACE 步，跑完沉积、提交，再跑下一段。async-lagged 的延迟也会以"段"为单位离散化。

需要定一个约定：第 k·PACE 步的 hill，是从第 k·PACE+1 步开始生效吗？要和 PLUMED 的约定逐条对齐，并写进 `docs/physics_contract.md`（§11 Bias state 行已经提出了这个问题）。

### R7. §6.1 里的"配置哈希、模型/偏置 hash"和用户的全局规则 §8.4 冲突

全局规则禁止用 hash 判断缓存或续跑能不能复用。建议协议里用"单调版本号 + `run_id` + `seq`"做身份和去重；hash 最多写进日志供人查看，不做门控。要请用户确认。

### R8. mlcolvar 只在 MD 侧用导出的 TorchScript 推理

和 TorchForce 刚好契合：mlcolvar 训练出的模型导出成 TorchScript 后，可以直接作为 CV 子图。训练放在哪个环境（mlcolvar 的依赖冲突），等到 Phase 4 再定。§8 和 §10 Phase 4 第 2 条可以先保持不变。

## 3. P2：实施时注意

- **R9. §11 的容差还没定**：定的时候要按全局规则 §8.2 来，先实测噪声。注意两点：PLUMED driver 用的是 double；TorchForce 收到的坐标是什么 dtype（float32 还是 float64），要实测，这是 §14 第 1 条已经列出的问题。
- **R10. §9 的目录结构**：仓库根目录下的 `mlcolvar/`、`plumed4dev/` 是第三方的东西，不要放进 `src/`。包名 `om_sampling` 和仓库名 `openmm-ES` 不一致，问题不大。
- **R11.** 181 上有 nsys 和 ncu，Phase 0 的 Nsight 时间线可以在开发机上先做；PBS 节点上有没有这两个工具，不知道。

## 4. 需要用户决定的事

1. **R2**：Phase 3 的 bias 更新走哪条路？我推荐 (a)，并在 Phase 0 冒烟。
2. **R3**：性能评估没有 `T_plumed`，拿什么当基线（文献数字，还是只比 `T_base`）？Phase 0 完成判据按 R3 改，行不行？
3. **R7**：协议里去掉 hash 门控，改用版本号，行不行？
4. **设计稿怎么改**：直接出 v0.3 吸收以上各条，还是只在 `CLAUDE.md` 和这份审阅里记一笔、设计稿保持 v0.2？

## 5. 用户决定（2026-10-15），已并入 v0.3

- **R1**：不再让 v0.2 的 `PythonTorchForce` 假设误导实现 → 出 v0.3，v0.2 标为作废。
- **R2**：MetaD 采用 `TorchForce → CustomCVForce → Tabulated Bias`，作为 Phase 0 的强制验证项 G0；G0 不通过就阻断 MetaD。依据之一：用户核对过 OpenMM-Torch v0.8 的 release notes，里面明确记载修复了 TorchForce 和 CustomCVForce 的兼容性问题。
- **R3**：性能以纯 OpenMM、原生 CustomCVForce 和 TorchForce 为基线；PLUMED driver 只负责离线数值验证。用户的判断：只要跑起来，就一定比 PLUMED 快。
- **R7**：同意去掉 hash。
