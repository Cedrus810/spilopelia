# OpenMM Enhanced Sampling Runtime — TorchForce / Native MOLINK / Sidecar

**总体设计与实施计划 v0.3.1**  
**初版日期：2026-10-15；现状整理：2026-11-13**

**状态：设计基准，已分阶段实现。本文保留带日期的早期方案／验收记录；当前实现以 `docs/STATUS.md`、具体 RESULTS 和源码为准。本版取代 v0.2（`OpenMM_ES_Plan.md`）；未实现的 adapter 不因本次整理提前开工。**

> **当前架构：共同的 CV／bias 语义、Sidecar、提交和恢复运行层，下接默认 TorchForce 与可选原生 MOLINKForce。原生模块 0.8.0 已覆盖几何、组点、pair、DRMSD、RMSD、gyrate、hydration 和 PATHMSD；邻居对由 MOLINK 提供，hydration 已接入。TorchForce/JAX adapter 的原始接口设计留作扩展。近期路线与证据见 Atlas §0／§7、`docs/design_molink_leg.md` 和 `docs/PAPER_POSITIONING_2026-11-06.md`。**

当前接手入口：`docs/HANDOVER_2026-11-13.md`。本次整理只同步文档，不改物理／协议、不运行计算。§0.1 的 PLUMED 等决定按当时日期保留；后续已授权的原生后端、openmm-plumed 对照和邻居集成优先于早期范围。

**动机（用户，2026-10-15）**：在高端 GPU（4090 / 5090 这一档）上，MD 本身已经足够快，CV 和 bias 的计算（例如 PLUMED 在 CPU 上算）成了瓶颈。所以要把 CV/Bias 放到 GPU 上算。

## 0. 修订记录

### 0.1 相对 v0.2 的修订（2026-10-15，用户决定）

| 议题 | v0.2 | v0.3 决定 |
|---|---|---|
| 实时力接口 | `PythonTorchForce` | **`TorchForce`**（openmm_dev 里的 openmm-torch 1.5.1 没有 `PythonTorchForce`。它目前只在上游 main 分支，没有进任何 release，conda-forge 上也没有构建）。`PythonTorchForce` 降为将来的 runtime adapter（§4.4） |
| 历史依赖 bias（MetaD）的提交通道 | 由 Sidecar 准备新的 GPU buffer，MD 在边界切换 | **`TorchForce`（每个 CV 一个）→ `CustomCVForce` → `table()` 网格 bias**，用 `setFunctionParameters` + `updateParametersInContext` 提交。**Phase 0 的 G0 强制验证这条路，不通过则阻断 MetaD**（§10） |
| CV/Bias 代码约束 | 普通 Torch / autograd，可以用 `torch.compile` | **必须能过 TorchScript**；`torch.compile` 不适用；性能手段改为 TorchForce 内置的 CUDA Graphs（`useCUDAGraphs`） |
| PLUMED 的角色 | 数值 oracle，同时作为性能基线 `T_plumed` | **只用 `plumed driver` 做离线数值验证**；不做 openmm-plumed，性能对照里不包含 PLUMED |
| 性能基线 | OpenMM-only / Custom*Force / PLUMED / Torch | **纯 OpenMM、原生 CustomCVForce / Custom*Force、TorchForce** 三类为主（§12） |
| 协议里的 hash | 配置 hash、模型 / 偏置 hash | **去掉**。身份和去重靠 `run_id` + `seq` + 单调递增的版本号（§6.1） |
| 硬件 | 1080Ti / 3090 / 4090 | 开发和正确性检查用 2080 Ti（181）；**性能结论在 4090 / 5090 上测** |

### 0.1.1 v0.3.1（2026-10-15）

- §7 重写为方法谱：按 runtime 需求把方法分成三类，分别给出 ABF 家族的 ②-a / ②-b 方案、FFS / string 的轨迹编排层，以及解析模型体系；加入"项目亮点 = 建立在 openmm-torch 上"（用户）。
- ala2 冒烟结果见 `experiments/2026-10-15_ala2_smoke/RESULTS.md`：路径 A 和路径 B 都能跑通，CUDA Graphs 下也能用。
- **G0 通过**（2026-10-15），见 §10 和 `experiments/2026-10-15_G0/RESULTS.md`。
- **Phase 1 完成**（2026-10-15，功能和正确性；性能未测），代码在 `src/om_sampling`，约定在 `docs/physics_contract.md`，证据在 `experiments/2026-10-15_phase1/RESULTS.md`。
- **Phase 2 完成**（2026-10-16，正确性）：协议在 `docs/protocol.md`，时序约定在 `docs/physics_contract.md` §4，证据在 `experiments/2026-10-16_phase2/RESULTS.md`。
- **Phase 3 开工前的决定（用户 2026-10-16）**：
  - **D1 hill 生效时刻：先对齐 PLUMED，以后再超越。** PLUMED 在第 b 步的力算完之后才加 hill（`MetaD::update()`），所以 hill b 从 R_{b+1} 的力开始生效；每次启动后的第一步不沉积（`isFirstStep_`）。我们在边界 b 读 CV，先用旧网格跑 `step(1)`，再提交含 hill b 的网格。续跑不跳过沉积（保证与不中断的运行一致）。细节写进 `docs/physics_contract.md` §5。
  - **D3 Sidecar 的存储：** Sidecar 的 checkpoint 内容随 `CHECKPOINT_DONE` 交给 MD，由 MD 和自己的 checkpoint 一起写到 NFS，同步点上只有这一次 NFS 写；Sidecar 的工作目录放 `/dev/shm`，结果日志由后台线程搬回项目目录，不占同步路径；RESULT 先发送，再写日志。
  - **D2 多 walker：所有 walker 连同一个 Sidecar，由它合并 hills；用 ZeroMQ 代替 PLUMED 的 `WALKERS_MPI`**（用户 2026-10-16：“ZeroMQ 代替了 MPI。也行”）。多个 walker 怎么共用一张 GPU（NVIDIA MPS）是部署层面的问题，与 D2 无关，性能在高端卡上测。
- **性能对照与 Phase 4 CV 设计（2026-10-16）**：读了 PLUMED 的性能教程 [10]。`plumed benchmark` 不进对照（理由见 §12：它排除了 GPU MD 里每步的 CPU–GPU 往返和同步，用户确认）；cutoff / 邻居表 / mask / 共享中间量 / 前向反向分开计时写进 Phase 4 的设计约束（§10）；测量方法写进 §12。
- **Phase 3 进度（2026-10-16，正确性）**：单 walker 和多 walker（D2）的 strict / async WT-MetaD 完成，两轮 opus 审查（单 walker：1 P0 + 1 P1；多 walker：4 P1）都已修复并补了测试；证据在 `experiments/2026-10-16_phase3/RESULTS.md`，约定在 `docs/physics_contract.md` §5–§6，协议在 `docs/protocol.md`（esc.v2，§7）。背压 / 缓冲溢出在 2026-10-18 按 D4 完成（见下一条和 §10）。
- **D4 背压（用户 2026-10-17）**：什么都不丢，背压靠 MD 在自己的 checkpoint 处阻塞。单 walker async 下，MD 最多领先 Sidecar K 个 checkpoint（`max_lag_checkpoints`，默认 K=1），超出就在 checkpoint 等；strict 和多 walker 本来就是 K=0。async 下 Sidecar 彻底消失（relaunch 用完）时，MD 用最后一个版本跑到下一个 checkpoint，写完 checkpoint 后报错退出，用同一条命令续跑，pending 补发给新的 Sidecar。analysis 样本不丢（§5.4 的"可按配置跳过"留到 Phase 4 有重分析时再做）。细节见 `docs/protocol.md` §5。
- **路径 B 非周期表（用户 2026-10-19，N1–N4，方案 `docs/design_nonperiodic_tables.md`）**：N1 非周期 CV 的表参数夹到网格范围（或 interval）内，段边界读数时 CV 在网格外就停止运行（与 PLUMED 一致，新错误码 `CV_OUTSIDE_GRID`）；N2 支持 PLUMED 的一维 `INTERVAL`；N3 一个 MetaD bias 里周期与非周期 CV 混用时拒绝；N4 先用解析双阱验证，再用 ala2 在 GPU 上冒烟。已实现并验证（正确性），证据在 `experiments/2026-10-19_nonperiodic_tables/RESULTS.md`，约定在 `docs/physics_contract.md` §5。开发环境用 `openmm_dev`（用户 2026-10-19）。
- **OPES_METAD（用户 2026-10-19，P1–P4，方案 `docs/design_opes.md`）**：P1 第一版只支持固定 SIGMA（ADAPTIVE 要用每步统计量，以后用段边界样本估计，写明和 PLUMED 不同）；P2 第一版只做单 walker 的 strict / async，不做 NLIST、EXCLUDED_REGION、EXTRA_BIAS、EXPLORE、多 walker；P3 MD 端用路径 B 网格表（网格由用户给）；P4 先做 PLUMED 重放、表误差、runner 测试，FES 检查要先报计划。
- **OPES_METAD 实现（2026-10-20）**：按 P1–P4 完成，O-V1–O-V3 和 GPU 冒烟通过（正确性），见 `experiments/2026-10-20_opes/RESULTS.md`、contract §5.1。O-V4（FES）待报计划。
- **Restrained string（用户 2026-10-20，S1–S6，方案 `docs/design_string.md`）**：S1 采用迭代式 restrained string，带平均力和度规（Maragliano 2006）；S2 一个 image 就是一个 walker，共用一个 Sidecar，新增方法 `string`，§7.4 的编排层这次不建轨迹池和任务队列（FFS、swarms 时再建）；S3 度规在读数时由 float64 Jacobian 按质量加权算出；S4 自由端点；S5 CV 单位不同时必须给每个 CV 的 `scale`；S6 κ、T、D、Δτ、迭代数都由用户给，不设收敛阈值。**用户要求这次只落设计文档，还没开工。**
- **方法优先级（用户 2026-10-20）**：ABF 家族（§7.3，先做 ②-a 子采样 eABF/CZAR）要做，方案 `docs/design_abf.md`，用户已定 A1–A6（第一版：eABF + CZAR，单 walker，strict/async；lag 1；只做一维；PLUMED 默认参数；λ 出网格不停止、bias 为 0；先不用 PLUMED oracle——本地 PLUMED 没编进 DRR，用 numpy 参考 + 解析 FES），还没写代码；ML-CV（§8 mlcolvar）以后从其他项目接入，这个项目里不做训练；副本交换家族（§7 没有列）这次没有纳入。
- **跨节点（`tcp://`）的 walker 暂不做（用户 2026-10-16）**：现在没有做跨节点实验的机器，181 / 183 以后再说。协议本身不依赖 IPC，但没有测过。
- **MOLINKForce 作为正式的第二条力路径（用户 2026-11-05）**：
  - 用户原话：2026-11-05 "根据当前结果 我认为 MOLINKForce 已经开始大搞特搞起来了 同意吗"；2026-11-05 "你可以转起来。。。。明确 MOLINK 做起来 多个方法 都做起来"。之前（2026-11-02）是 "我们先做 试验。。。 当然 可以这么加。。。"，当时 §13 没改。
  - 依据：同卡、同一次运行、openmm-ES 自己的脚本（`experiments/2026-11-04_molink_vs_torch_5090/RESULTS.md`）：RTX 5090、DHFR mixed，φ/ψ umbrella 每步额外开销 MOLINKForce +0.0035 ms，TorchForce 路径 A +0.246 ms，openmm-plumed +0.15–0.17 ms，原生 CustomCVForce +0.017 ms。只测了 φ/ψ。
  - 因此 §13 那条"不为最简单的几何 CV 自研一套 CUDA OpenMM 插件"作废；§7 加了 MOLINK 这条腿的说明。怎么做见 `docs/design_molink_leg.md`。TorchForce 这条腿保留，ML-CV（TorchScript 导出的模型）仍走它。
- **MOLINK 腿往大做（用户 2026-11-10："我 觉得 不是不可以 我们往大做一做"）**：路线图 `spilopelia_GPU_CV_Atlas_2026-11-10.md`（194 个 CV 候选、12 个 GPU 原语），采用方式和顺序见 `docs/design_molink_leg.md` §3.2。本设计稿和 contract 不变；§13 的"不复制 PLUMED 所有的 action"仍然成立：Atlas 是候选库，每项开工前单独写方案。

- **2026-11-13 文档整理**：按本地 0.8.0 与截至 11-11 的证据同步 Atlas、STATUS、MOLINK 路线和论文证据；A1/A2/A3 完成、A5 hydration 已接入、下一项 A4。新增 E1（统一入口／发布证据）、E2（按瓶颈决定共享计算／Graph）跟踪项。openmm-plumed 的既有同卡对照纳入账本，遵守用户 11-10 禁止重编 PLUMED 的决定；没有新增实现或计算授权。

### 0.2 相对 v0.1 的修订（沿用 v0.2）

| 议题 | v0.1 倾向 | v0.2 决定（仍然有效） |
|---|---|---|
| 首要目标 | GPU CV engine / CUDA kernel 优化 | **尽快产出可用的增强采样框架，同时保持 Torch / JAX 可以替换** |
| 第一版计算后端 | Torch 只是过渡，尽快下沉到 CUDA | **Torch 是正式的 V1 后端，不因为将来有 JAX 而延期** |
| Sidecar 的角色 | 偏向附加的协调模块 | **从早期就定义为正式组件：进程隔离，维护 bias 状态，处理异步任务** |
| JAX | 尽快直接接入 | **只冻结计算契约和测试；等接口成熟再实现** |
| IPC | 可能从一开始就做 CUDA IPC | **ZeroMQ 先传小消息；确实需要传大量 GPU 数据时再做 CUDA IPC** |
| PLUMED | 把大量 action 移植到 GPU | **分阶段覆盖最常用的 CV/Bias，并与 PLUMED 做数值对照** |
| 自研 CUDA/Triton | 核心路径 | **做过性能剖析之后才考虑，不是项目成立的前提** |

**反目标**：不为了将来的 JAX，把现在的代码重写成复杂的通用 tensor framework；不让物理算法的正确性给"非阻塞"这个口号让路；不预先宣称能让所有模拟快几倍。

## 1. 最重要的架构原则

1. **MD 进程独立，尽量单纯。** OpenMM 负责积分、常规势能，以及每一步都必须有的偏置力。不在力的计算里训练网络、写文件、等待远程分析结果或启动 JIT 编译。
2. **Sidecar 是独立进程，先用 Torch，以后可换 JAX。** 它负责不需要每步同步完成的工作：CV 分析、histogram / hills 汇总、模型训练、bias 网格和模型的预计算、多 walker 协调、协助 checkpoint。
3. **Torch / JAX 是数学后端，不是消息协议。** 控制消息里不放 `torch.Tensor` 或 JAX 对象的 Python pickle；一律使用明确的数值 schema，附带版本号和 buffer 元数据。
4. **CV 和 Bias 分开建模。** `s=f(R, box)` 和 `V=V(s; state)` 分别定义，力由链式法则得到；历史依赖型 bias 另外有显式的状态转移。
5. **物理上的依赖不能靠 ZeroMQ 消除。** 如果本步积分必须用到本步坐标下的新 bias 力，就只能等这股力算完。Sidecar 的异步化只适用于可以推迟的工作，或者明确声明了"延迟更新"语义的采样方法。
6. **从一开始就分两种验证模式。** `strict`：精确规定 hill 沉积和参数提交发生在哪一步。`async-lagged`：允许状态更新迟到，但它算作不同的采样时序，不能冒充同步 MetaD 的等价实现。

### 1.1 V1 的力接口：`TorchForce`（openmm-torch 1.5.1）

openmm_dev 里 `TorchForce` 的 Python API（2026-10-15 核对 `openmmtorch.py`）有这些：`addGlobalParameter`、`addEnergyParameterDerivative`、`setOutputsForces`、`setUsesPeriodicBoundaryConditions`、`setProperty`；**没有** `setParticles`，也**没有** `updateParametersInContext`。CUDA 插件支持 `useCUDAGraphs` 和 `CUDAGraphWarmupSteps` 两个属性（用 `strings libOpenMMTorchCUDA.so` 核对过）。

由此得到的设计约束：

| `TorchForce` 的性质 | 对设计的影响 |
|---|---|
| 模块是 TorchScript，交给 C++ 插件持有 | CV/Bias 代码必须能过 TorchScript；模型结构和权重**不能像 Python 对象那样随意热替换** |
| 有 global parameter（标量），可以用 `Context.setParameter()` 改 | 静态 / 随时间调参的 restraint（中心、力常数、wall 位置）用 global parameter 实现 |
| 每步收到全部 N 个原子的坐标（没有 `setParticles`） | CV 用到的原子子集在模块内部用一个预先建好的 index buffer 一次 gather 出来 |
| 只输出能量和（可选的）力，不输出 observables | CV 值要走单独的读取路径（§5.5） |
| 不支持 `torch.compile` | 性能手段改用内置的 **CUDA Graphs**（`setProperty("useCUDAGraphs", "true")`）。它和 `torch.compile` 是两套机制，前者在 TorchForce 下可以用 |
| context 里的模块不能更新 | 历史依赖的 bias 状态放在 `CustomCVForce` 的 tabulated function 里，用 `updateParametersInContext` 提交（§4.2） |

**同一套 Torch CV/Bias 库有两种部署方式（这一点和 v0.2 相同）：**

- **Live evaluator**：作为 `TorchForce` 模块（或 `CustomCVForce` 里的 CV）在 OpenMM 进程内运行，严格计算本步需要的能量和力。
- **Sidecar worker**：在独立进程里复用同一套 CV/Bias 定义，对收到的样本做分析、统计、训练，并构造新的 bias 状态。

## 2. 目标架构

```mermaid
flowchart TB
    Config[Python API / 可选 PLUMED 子集 DSL] --> Spec[CV/Bias Spec：版本化、单位、PBC、选原子]
    Spec --> A[OpenMM MD 进程]
    Spec --> B[Torch Sidecar 进程]
    subgraph MD[Process A：MD 关键路径]
        A --> OM[OpenMM Context / Integrator]
        OM --> TF[TorchForce：静态 / 全局参数 bias]
        OM --> CVF[CustomCVForce：每个 CV 一个 TorchForce + table 网格 bias]
        OM --> MF[MOLINKForce：原生 CV / bias / VJP 模块]
        MF --> OM
        TF --> OM
        CVF --> OM
        OM --> OBS[CV 读取 / 有界观察缓冲区]
    end
    subgraph SC[Process B：异步算法与状态管理]
        B --> S[CV analysis / statistics / MetaD hills]
        S --> TRAIN[mlcolvar / 模型训练 / 多 Walker]
        TRAIN --> STATE[构建待提交的网格 / 参数快照]
    end
    OBS --> ZMQ[ZeroMQ：step、事件、版本、状态消息]
    ZMQ --> S
    STATE --> ZMQ
    ZMQ --> COMMIT[step 分段边界提交：setFunctionParameters / setParameter]
    COMMIT --> CVF
    COMMIT --> TF
    COMMIT --> MF
    STATE -.-> JAX[JAX / PythonTorchForce Adapter：以后加入]
```

**实际实现的分层**：

| 层 | 职责 | 是否依赖 Torch | 迁移到 JAX / PythonTorchForce 时 |
|---|---|---|---|
| `spec` | 选原子、拓扑、CV/Bias 定义、单位、PBC、算法参数 | 否 | 不改 |
| `semantics` | 数学契约、步号语义、状态转移规范、验证数据 | 否 | 不改 |
| `backends/torch` | `s(R)`、`V(s)`、梯度；**能过 TorchScript 的纯函数和模块** | 是 | 保留为正式后端 |
| `backends/molink` / `runtime/molink_force` | 原生 CV／bias 模块、组装和表提交；已实现至 0.8.0 | 力计算不经 TorchForce；边界读数仍复用 Torch CV 图 | 保留，按共同语义对拍 |
| `runtime/openmm_torchforce` | `TorchForce` 和 `CustomCVForce` 的组装、global parameter、tabulated bias 提交、force group | 是 | 并存；新增 `runtime/openmm_pythontorch` |
| `sidecar` | 独立进程、事件消费、状态更新、多 walker | Torch 内核可插拔 | 协议不动，替换 worker backend |
| `transport` | ZeroMQ 消息，以及可选的共享 GPU buffer | 否 | 不改 |
| `backends/jax` | 将来的 `jit` / `grad` / 状态变换 | 否 | 新增实现 |

## 3. 数学 API：先定义契约，避免一开始就绑死 Torch

所有后端都保持一致：

\[
\mathbf s = f(\mathbf R,\mathbf H;\phi),\qquad
U_b = V(\mathbf s,t;\theta_k),\qquad
\mathbf F_b = -\left(\frac{\partial\mathbf s}{\partial\mathbf R}\right)^T\nabla_{\mathbf s} V.
\]

`R` 用 **nm**，`H` 是按约定存放的盒矢量（nm），`U_b` 用 **kJ/mol**，`F_b` 用 **kJ/mol/nm**。CV 本身的单位、角度的周期和正负号都要固定下来并测试。

**与后端无关的契约**（概念接口，不要求 JAX 端用 Python 类继承）：

```python
# Plain data / serializable schema; NO torch.Tensor in public IPC messages.
CVSpec(name, kind, atoms, pbc, parameters, units)
BiasSpec(kind, cv_names, parameters, update_schedule)

# Pure math operations (implemented separately for torch/jax):
evaluate_cv(positions, box, cv_spec) -> cv_values
value_and_force(positions, box, cv_spec, active_bias) -> energy, forces, observables

# Explicit history-dependent state transformation:
update_bias(previous_state, samples, step, config) -> next_state

# Persistence / transport:
encode_state(state) -> schema_version, arrays, metadata
decode_state(schema_version, arrays, metadata) -> state
```

**约束：**

- 在**后端边界以内**，tensor 可以是 PyTorch tensor 或 JAX Array；跨进程消息和持久化数据里不能出现 tensor 对象或自动微分图。
- JAX 版本首选纯函数 + 不可变状态；Torch 版本也用显式状态，不把状态藏在可变的 Python 全局变量里。
- **v0.3 新增**：Torch 后端的 `evaluate_cv` 和 `V(s)` 必须能过 TorchScript（`torch.jit.script`）。契约里的 `observables` 在 TorchForce runtime 下不由力计算带出，改走 §5.5 的读取路径。
- 力用 vector-Jacobian product（VJP）计算即可，不构造 `3N × d` 的完整 Jacobian（TorchForce 不设 `setOutputsForces` 时，由插件自己做 autograd）。
- 对模型的输入特征，要完整保留对齐、归一化、周期映射、PBC、原子索引等规格；不把 mlcolvar 对象直接当成通用的算法协议。

## 4. Torch V1：`TorchForce` 的两条路径

### 4.1 路径 A：单个 `TorchForce` 计算"CV + 静态 bias"（P0 的 restraint / umbrella）

```python
# 示意代码：真实代码必须处理 PBC、dtype/device 和异常路径。
import torch
from openmmtorch import TorchForce


class HarmonicTorsionBias(torch.nn.Module):
    def __init__(self, atom_idx: torch.Tensor):
        super().__init__()
        self.register_buffer("idx", atom_idx)          # 预先建好的原子子集

    def forward(self, positions: torch.Tensor, boxvectors: torch.Tensor,
                k: torch.Tensor, s0: torch.Tensor) -> torch.Tensor:
        x = positions.index_select(0, self.idx)        # 全部 N 个原子 → CV 子集
        s = torsion(x, boxvectors)                     # backends/torch，能过 TorchScript
        d = torch.remainder(s - s0 + torch.pi, 2 * torch.pi) - torch.pi
        return 0.5 * k * d * d                         # kJ/mol；力由插件做 autograd


module = torch.jit.script(HarmonicTorsionBias(idx))
force = TorchForce(module)
force.setUsesPeriodicBoundaryConditions(True)          # 只有 CV 真的需要 PBC 时才设
force.addGlobalParameter("k", 100.0)
force.addGlobalParameter("s0", 0.0)
system.addForce(force)
# 运行中：context.setParameter("s0", new_center)  → 随时间调参的 umbrella / steering
```

global parameter 是按什么顺序、以什么形式传进 `forward` 的，以及开了 `useCUDAGraphs` 之后 `setParameter` 是否还能生效，都由 Phase 0 实测确认（§10、§14）。

### 4.2 路径 B：`TorchForce → CustomCVForce → Tabulated Bias`（MetaD / WT-MetaD）

做法与 OpenMM 自带的 `openmm.app.Metadynamics` 相同（`openmm/app/metadynamics.py:127,221-224`）：

```python
cvforce = mm.CustomCVForce("table(s1, s2)")                 # 1–3 维
cvforce.addCollectiveVariable("s1", TorchForce(script_cv1)) # 每个 CV 一个 TorchForce，能量 = CV 值
cvforce.addCollectiveVariable("s2", TorchForce(script_cv2))
table = mm.Continuous2DFunction(nx, ny, grid0, xmin, xmax, ymin, ymax, periodic)
cvforce.addTabulatedFunction("table", table)
system.addForce(cvforce)
# 提交新的 bias 网格（只在 step 分段边界做）：
table.setFunctionParameters(nx, ny, new_grid, xmin, xmax, ymin, ymax)
cvforce.updateParametersInContext(context)
```

- **这条路的依据**：OpenMM 自己的 MetaD 就是这样更新 bias 的。用户核对过，OpenMM-Torch v0.8 的 release notes 明确记载修复了 TorchForce 和 CustomCVForce 的兼容性问题（用户 2026-10-15）。
- **它的代价**（写在这里，避免后面误判）：
  - 一个 CV 对应一个 `TorchForce`，多个 CV 要分别前向计算；"所有 CV 合并成一次调用"在这条路上做不到。
  - 网格最多 3 维。
  - bias 是网格插值，不是逐个 Gaussian 求和。与 PLUMED 对照时，PLUMED 那边也要开 `GRID_*`，否则语义不同。
  - CustomCVForce 内部有自己的 context，CUDA 上的额外开销要实测。
- **G0 门**：这条路能不能用，由 Phase 0 的 G0 强制验证；G0 不通过，就阻断 Phase 3 的 MetaD，并回来重新设计（§10）。

### 4.3 V1 的优化规则（不写 CUDA 也能做）

1. 路径 A 在一个 `TorchForce` 模块里组合多个 CV 和 bias，避免拆成很多个 Force。
2. 原子子集的 index、group mapping、参考结构在初始化时就建好，作为 buffer 存在模块里。
3. 同类 CV 用 Torch 的 batch / reduction 一次算多个，避免 Python 循环产生大量很小的 kernel（TorchScript 里也一样）。
4. 模型、网格、参考结构和必要的工作 buffer 都常驻 GPU。
5. 模块里不写 `.item()`、`print`，也不做显式同步。
6. **CUDA Graphs**：形状稳定的模块试开 `useCUDAGraphs`（并设 `CUDAGraphWarmupSteps`），和关闭时比较 ms/step 和正确性。不假设开了一定更快。
7. 单独测 `positions` 实际的 dtype 和 device；任何 CUDA 设备号都不写死。
8. 把 box / PBC、刚体对齐、导数奇点当作正确性问题优先解决。

### 4.4 将来：`PythonTorchForce` adapter

等 openmm-torch 正式发布带 `PythonTorchForce` 的版本后，新增 `runtime/openmm_pythontorch`：

- 新 adapter 可以把多个 CV 合并在一次 callback 里，并在 callback 中直接读取 Python 持有的 GPU 状态，用来取代路径 B 的 tabulated 网格。
- `spec`、`semantics`、`backends/torch`、协议、checkpoint 都不改；两个 runtime 必须通过同一套 golden tests。
- 不提前写这个 adapter 的空实现。

## 5. Sidecar：把工作负载分出去，但不消除力的物理依赖

以下分工保留初始设计；当前实现的事件、D1 生效时序、D4 背压与无本地 fallback 约定以 `docs/protocol.md`、`docs/physics_contract.md` 为准。ML 训练／模型热切换等候选不视为已经实现。

### 5.1 Sidecar 做什么

- 根据 MD 发来的低维 CV 样本、必要的坐标快照和诊断量，更新 histogram、hills、bias 网格和训练数据。
- 管理多 walker 数据的融合和去重。
- 训练或更新 ML-CV，产出标准化的 `model artifact + feature spec + version`。
- 做昂贵但**不需要本步立即返回**的工作：CV 重算、批量轨迹分析、重加权前处理、事件过滤。
- 生成**不可变的待提交版本**，然后通知 MD `BIAS_READY` / `MODEL_READY`。
- 接受 checkpoint 请求，保存算法状态，在严格模式下协调重启。

**v0.3 补充**：Sidecar 交给 MD 的 bias 有两种形式：路径 B 的网格数组，以及路径 A 的 global parameter 标量。新的模型结构或权重**不能**在运行中提交，因为 TorchForce 模块不能热替换。模型版本切换只能通过重建 Force / Context 完成，属于显式的重启点。

### 5.2 哪些不能简单交给 Sidecar

如果每一步的真实力取决于 `s(R_n)`，那么即使 Sidecar 能零拷贝读到 R_n，MD 也必须等它算完才能用这股力。**两个进程并不等于同一步内完全并行。** 如果想让 Sidecar 专门负责昂贵的 ML-CV，可以这样做：

- Sidecar 训练重模型，MD 本地加载轻量、冻结的 TorchScript 推理模型；
- 采用定义清楚的 `outer-step` / multiple-time-step 模式（OpenMM 的 force group 能做部分支持，但数值稳定性和方法定义都要验证）；
- 采用有理论和测试支持的延迟力方法，并明确声明结果不等同于逐步同步的 bias；
- 或者使用 `remote-strict` 性能对照模式，接受等待。

### 5.3 两种一致性模式

**v0.3 补充：提交边界就是 `integrator.step(n)` 的分段边界。** 在 TorchForce runtime 下，`setFunctionParameters` / `updateParametersInContext` / `setParameter` 都只能在两次 `step()` 调用之间由 Python 执行。所以：

**`strict`：默认模式，用于科学基准。** 以 PACE=500 的 MetaD 为例：每次跑 `step(PACE)` 一段，在段边界读 CV、沉积、提交，然后跑下一段。第 k·PACE 步沉积的 hill 从第几步开始生效，要和 PLUMED 的约定逐条对齐，写进 `docs/physics_contract.md`。Sidecar 迟到时在规定边界等待，恢复失败则按协议明确退出；当前没有本地 fallback。禁止悄悄继续用过时的 bias 还声称语义相同。

**`async-lagged`：可选的实验方法。** MD 继续用最后一个完整提交的 bias 版本运行；迟到的 hill / 网格 / 模型记录 `produced_at_step` 和 `activated_at_step`，延迟以段为单位离散化。它和严格同步 MetaD 的动力学历史不同，必须单独验证采样分布、FES 和 reweighting。

### 5.4 容错与背压

`sample` 和 `critical-event` 分到不同队列。普通的分析快照可以按配置跳过旧消息；**已接受的 hill 沉积、ABF 必需的统计、协议控制事件都不能无提示地丢失**。Sidecar 崩溃时：

- 静态 restraint：只要方法允许，MD 可以按已提交的状态继续运行。
- strict 模式下的自适应 bias：在需要更新的地方暂停或明确终止，并且能从 checkpoint 恢复。
- async-lagged：可以继续用固定的最后一个版本，同时发出告警并完整记录。

### 5.5 CV 样本的读取路径（v0.3 新增）

TorchForce 不输出 observables，所以 MD 要发给 Sidecar 的 CV 值得单独读取：

- 当前路径 A/B：在段边界用 `getState(getPositions=True)` 取坐标，再用同一个 CVSet 的 float64 读数图求值（纯数值调用在 `torch.no_grad()` 内）；MOLINK 也复用该路径。
- TorchForce 路径 B 的 `getCollectiveVariableValues` 是早期设计／数值诊断接口，当前通用 runner 的读数按 contract §5.5 执行。

**每次读取都是一个同步点**，采样频率直接决定这部分开销，§12 要单独统计。读取只在段边界做，不在力计算里做。

## 6. ZeroMQ + CUDA IPC：控制面和数据面必须分开

### 6.1 V1 先用 ZeroMQ 传小消息

pyzmq 27.2.0（libzmq 4.3.5）已经装在 openmm_dev 里。本机优先用 `ipc://` endpoint，多节点时再用受控的 `tcp://`。消息字段如下：

```json
{
  "protocol": "esc.v1",
  "run_id": "example-run",
  "walker_id": 0,
  "seq": 108,
  "message": "CV_SAMPLE",
  "step": 1000,
  "sim_time_ps": 2.0,
  "bias_version_used": 7,
  "cv": [1.42, -0.35],
  "cv_units": ["nm", "rad"]
}
```

（这个示例是 v0.3 原文的设计示意；现行协议是 `esc.v2`，字段以 `docs/protocol.md` 为准。）

**必须有的协议字段**：消息版本、`run_id`、walker、step、序号 `seq`、算法版本、`READY/ACK/ERROR`、**单调递增的 bias / model 版本号**、重启去重策略。**不使用 hash（配置 hash、模型 / 偏置 hash）来做身份判断、缓存复用或续跑判断**（v0.3，用户 2026-10-15）。新 bias 的提交按 `PREPARED → COMMITTED` 两步语义进行，不能一边写 buffer 一边算力。

**推荐的连接模式**：MD→Sidecar 的可靠事件用 DEALER/ROUTER，或者 PUSH/PULL 加 ACK；非关键的监控可以用 PUB/SUB。不能只靠 PUB/SUB 承担不能丢失的沉积事件。IPC 队列本身也不保证"端到端恰好处理一次"，持久化和幂等要由协议自己实现。[6]

### 6.2 CUDA IPC 不是 V1 的前提

只有确实需要频繁跨进程共享**大块坐标 / 特征 buffer** 时，才把数据面换成下面这样：

```text
MD allocates/exportable GPU buffer
  → CUDA IPC/VMM handle + offset/shape/dtype + producer event
  → ZeroMQ sends metadata only
  → Sidecar maps buffer and waits for event
  → Sidecar reads immutable snapshot
  → consumer completion event/ACK
  → MD safely reuses slot
```

要特别注意：OpenMM 内部的 positions buffer **不保证**能直接作为可导出的 CUDA IPC allocation。第一版应该用自己分配、生命周期受控的 staging device buffer；需要做 GPU 上的 D2D 拷贝时，就如实记录它的耗时。至少要双缓冲或三缓冲，不允许 MD 覆盖还没被消费的快照。[4]

Torch V1 可以试用 `torch.multiprocessing` 共享 CUDA tensor。前提是用兼容的进程启动方式（`spawn` / `forkserver`），并且生产者进程的生命周期必须覆盖消费者持有 tensor 的整个期间。[5]

**将来的 JAX 不要被 Torch 的共享机制锁住。** 普通的 `DLPack` 能在兼容的运行时和设备之间交换数组，但不会自动让独立进程里的任意 GPU 内存变得可访问；真正跨进程仍然需要 CUDA IPC/VMM、映射和同步适配。JAX 从外部 DLPack buffer 建立只读语义的 Array 之后，如果外部同时原地改写这个 buffer，可能导致未定义行为，所以要用不可变快照和明确的生命周期。[7]

所以初期尽量只从 MD 向 Sidecar 发送低维 CV 值和增量状态，不先去造一个昂贵的 GPU IPC 通信库。

## 7. 方法谱与路线（v0.3.1，2026-10-15）

**项目亮点（用户 2026-10-15）**：整个框架建立在 **openmm-torch** 之上。所有 CV 都是 TorchScript 模块，在 GPU 上、在 OpenMM 进程内计算；mlcolvar 这类 ML-CV 导出后可以直接作为 CV 子图接进来。这是本项目和 PLUMED（CPU）、PySAGES（JAX）的区别所在。下面所有方法共用同一个 CV 库，不同方法只在"bias 怎么表示""数据怎么流动"上有差别。

**第二条力路径 MOLINKForce（用户 2026-11-05："明确 MOLINK 做起来 多个方法 都做起来"）**：CV + bias 也可以写成 openmm-ES 自己的 C ABI 模块（`.so`），由 molink 的 `MOLINKForce("abi.module")` 在 OpenMM 的 CUDA context 里执行，不经过 TorchForce 的插件开销。方法层（Sidecar、协议、段边界时序、checkpoint）两条腿共用；CV / bias 的语义按 `docs/physics_contract.md`，每个模块都要和 TorchForce 腿对拍。ML-CV 仍走 TorchForce。路线和验证见 `docs/design_molink_leg.md`。

**目标**：逐步高度复刻主流增强采样方法（用户："慢慢来"）。复刻的范围大致和 PySAGES 的方法集对应。

### 7.1 按"runtime 需要提供什么"把方法分成三类

| 类 | 方法 | bias 的形式 | 每步需要的数据 | 走哪条力路径 | 现在的状态 |
|---|---|---|---|---|---|
| **①** 周期更新的 bias，只依赖 s | umbrella、MetaD、WT-MetaD、OPES_METAD | 固定参数，或者是 s 上的网格 | 不需要；在段边界读一次 CV 就够 | umbrella 走路径 A；其余走路径 B | **ala2 冒烟已经跑通**（1D / 2D，开 CUDA Graphs） |
| **②** 每步统计或子采样扩展变量统计 | eABF / CZAR；其他 ABF 变体待做 | 平均力积分后的网格，或者网络候选 | 已实现方案在段边界读弹簧力统计 | 路径 B 加扩展变量（②-a），每步统计（②-b）待接口 | 1D / 2D 子采样 eABF 已有数值和解析 FES；不推广到全部变体 |
| **③** 不加 bias，靠编排轨迹 | forward flux（FFS）、string method（restrained / swarms / improved string） | 没有 bias，或者是路径 A 上的约束 | 只需要在段边界读 CV | 路径 A（string）；只读 CV（FFS） | restrained string 最小编排已实现并有验证；通用 FFS / swarms 编排待做 |

### 7.2 第①类：周期更新的 bias

| 方法 | 状态由谁持有 | 提交什么 | 数值 oracle | 注意 |
|---|---|---|---|---|
| Umbrella / 随时间调参的约束 | 配置（多个窗口就对应多个 walker） | 通过 `setParameter` 改 k 和 s0 | `plumed driver` 的 `RESTRAINT` | 窗口分析（WHAM / MBAR）离线做 |
| MetaD / WT-MetaD | Sidecar 里的 hills 列表（规范状态） | 网格，`updateParametersInContext` | `plumed driver` 的 `METAD`，并且开 `GRID_*` | WT 的 hill 高度用网格上的 V(s) 算，和 PLUMED GRID 的语义对齐 |
| OPES_METAD | Sidecar 里压缩后的 kernel 列表，以及 Z、ε | 网格 | `plumed driver` 的 `OPES_METAD`（本地编译的 PLUMED 里 `opes` 模块已开） | PLUMED 的 OPES 是直接对 kernel 求和，我们是网格插值。两者的差异要单独量化，不能当成 bug，也不能拿它掩盖 bug |

**共同的限制**：最多 3 维，这是 `Continuous{1,2,3}DFunction` 的上限。

### 7.3 第②类：ABF 家族（子采样 eABF 已实现，其余为候选）

当前 1D / 2D eABF/CZAR 证据见 `docs/STATUS.md` 与 `docs/physics_contract.md` §5.2；下列早期推导不替代实际虚拟粒子、积分和提交约定。

**难点**：ABF 要用每一步的瞬时量来估计平均力，可 TorchForce runtime 只能在段边界读数据（§5.5）。经典 ABF 还要投影整个体系的总力，等于每步都要做一次 N×3 的 D2H 传输，所以**不采用经典 ABF，而是以扩展变量 ABF（eABF / CZAR）为基础**。

**②-a：子采样 eABF，走路径 B（候选方案，现在就能试）**

- 每个 CV 配一个**虚拟粒子** λ：不参与非键作用，有自己的质量和热浴。
- 耦合项是 `CustomCVForce("0.5*kappa*(s-lam)^2 + table(lam)")`，其中：
  - `s` 是 TorchForce CV；
  - `lam` 是一个 `CustomExternalForce`，它的能量等于 λ 粒子的坐标；
  - `table(lam)` 是只作用在 λ 上的 ABF bias 网格。
- 每 n 步在段边界读一次 `(s, λ)`，统计量送到 Sidecar。Sidecar 累积 histogram 和 κ(λ−s) 的均值，做 CZAR 估计，积分成网格，再在段边界提交。
- **语义声明**：bias 按段更新，统计量是子采样得到的，所以**和 PLUMED DRR 那种每步更新的 eABF 不是同一个动力学历史**。要按 §5.3 的 async 精神单独验证 FES，不能宣称和每步更新的版本等价。
- 实际 oracle：本地 PLUMED 构建没有可用 DRR，已采用独立 numpy 估计量与解析 FES；不为补该模块重编 PLUMED。
- **ala2 冒烟结果（2026-10-15，见 `experiments/2026-10-15_ala2_smoke/RESULTS.md` 冒烟 3）**：
  1. 虚拟粒子可以作为 `CustomCVForce` 的 CV，但 **λ 必须用 pair 定义**：两个虚拟粒子用 k=0 的键连成同一个分子，λ = x₂ − x₁，通过 `CustomCompoundBondForce` 读取。如果用单个粒子的 x（`CustomExternalForce("x")`），CUDA 平台把分子平移回盒子时，λ 会跳一个盒长（实测跳变量等于盒长 3.28529 nm），而且还会被 barostat 缩放。
  2. pair 定义下，和约束、PME、MonteCarloBarostat 都没有冲突（barostat 下 λ 的相对变化约 6e-7）。CMMotionRemover 会把虚拟粒子算进质心，它对 λ 动力学的影响没有测量。
  3. 统计误差、采样步长 n 和同步开销三者之间怎么权衡，还没测。

**神经网络 / 谱方法变体**（FUNN、CFF、spectral ABF）：它们的差别只在 Sidecar 里"怎么从统计量估出平均力或自由能"——训练网络，或者拟合基函数。交给 MD 的仍然是网格（不超过 3 维）。所以它们都建立在 ②-a 之上，复用同一个提交通道。

**②-b：每步统计（等 Phase 4.5 的 `PythonTorchForce`）**：在 callback 里直接读写 Python 持有的 GPU 统计 buffer，做到每步更新，和 PLUMED DRR 的语义一致。在 TorchForce 模块里改写 buffer 也许能累积，但 C++ 持有的模块里的数据 Python 读不出来，所以不作为方案。【推断，没有验证】

### 7.4 第③类：轨迹编排（需要新增一个组件）

v0.3 原来的架构里没有这一层。建议在 Sidecar 和多 walker 的基础上扩展出一个 **orchestrator**，负责：轨迹池（多个 Context 或多个进程）、任务队列、构象存储（`Context.getState` / `setState` 加 checkpoint）、每条轨迹的随机数种子、界面判定。

| 方法 | 力这一层需要什么 | 编排层需要什么 | 要声明的语义 |
|---|---|---|---|
| String（restrained / improved string） | 路径 A：每个 image 一组多维约束，中心是 global parameter | 每轮迭代收集各 image 的平均 CV 漂移，更新并重新参数化 string，再用 `setParameter` 提交 | 迭代的收敛判据要按全局规则 §8 来定 |
| String（swarms of trajectories） | 不加 bias | 从每个 image 发射大量短轨迹，统计漂移 | 同上 |
| FFS | 不加 bias，只读 CV | 测 basin 的通量；越过界面时存构象；从存下的构象发射试验轨迹，跑到下一个界面或者回到 A 为止 | **只能在段边界检测是否越过界面**，检测步长要写进结果，它会影响通量估计 |

**oracle**：PLUMED 没有对应的功能。这一类用**解析模型体系**验证，例如用 `CustomExternalForce` 写的 Müller–Brown 或二维双阱：这些体系的最小自由能路径和速率可以独立算出来。

### 7.5 解析模型体系（所有类别通用的验证手段）

ala2 只能做冒烟（用户 2026-10-15："ala2 测不出来任何意义"），而且它的 FES 没有精确解。建议补一组**有精确解的低维模型**：一个或几个粒子在 `CustomExternalForce` 写的解析势上运动。第①、②类可以拿 FES 和精确解比较；第③类可以拿路径和速率比较。这些模型都是我们自己写的数学势函数，不涉及"自造测试体系"的问题；真实体系的研究等框架做出来以后，用用户的大体系做。

### 7.6 路线（替换 v0.3 原来的 P0–P3 表）

| 级别 | CV | 方法 | 依赖 |
|---|---|---|---|
| P0 | distance、angle、torsion、COM、基本组合 | umbrella、walls、随时间调参的约束 | 路径 A |
| P1 | 多距离、coordination、contacts | MetaD、WT-MetaD（1D → 2D） | 路径 B，以 **G0 通过**为前提 |
| P2 | RMSD、path CV | OPES_METAD；restrained string | 路径 B；orchestrator 的最小版本 |
| P3 | mlcolvar 导出的 ML-CV | 子采样 eABF（②-a）；FFS；swarms string | ②-a 的三项待验证；完整的 orchestrator |
| P4 | 神经 / committor CV | FUNN、CFF、spectral ABF（建立在 ②-a 上）；多 walker | Sidecar 训练环境（Phase 4 前定） |
| 4.5 | — | 每步统计的 ABF 家族（②-b）；超过 3 维的 bias | openmm-torch 正式发布 `PythonTorchForce` |

**OPES（用户 2026-10-15："慢慢实现"）**：OpenMM 本身没有 OPES。查过 openmm_dev：`openmm/app` 里只有 `metadynamics.py`，`openmm/`、`openmm/app/`、`openmmtools/` 的 .py 文件里都没有 "opes"。所以 OPES 要自己做，参考实现是 PLUMED 的 `src/opes/`。

**兼容策略**：Python / YAML API 优先；PLUMED 输入子集的 parser 放在 P1 后期。和 PLUMED 对比时，只要求同一 CV/Bias 的语义一致，不需要第一天就支持完整的 `plumed.dat`。[2]
2026-10-18 已补首批严格子集（基本几何 CV、非周期输出 COMBINE、静态 restraint/walls；不支持的输入按行报错），
范围与段边界时序限制见 `docs/phase4_initial.md`；不是完整 PLUMED 执行器。

## 8. mlcolvar、PySAGES、PLUMED 的分工

**mlcolvar = Torch 侧的 ML-CV 模型生态。** 训练好的模型**导出成 TorchScript**，作为 CV 子图使用（路径 A 的模块，或路径 B 里的一个 CV）。输入特征规格要包含训练和推理时相同的 normalization、PBC 和模型版本号。mlcolvar 的源码在 `./mlcolvar/`，只作参考，没有装进 openmm_dev（依赖冲突：`pydantic<2`、`scikit-learn<1.8`、`lightning`、`KDEpy`）。模型由其他项目训练并提供，本项目不新增训练环境或训练任务。[3]

**PySAGES = 增强采样方法设计和 JAX 后端的参考。** 借鉴它的 CV 微分、采样方法的 `initialize/update` 结构、bias 状态变换和 OpenMM 适配经验。但不直接套用它的完整运行时，也不假定它的所有方法在我们的 Sidecar 模式下都能保持原来的严格时序。[8]

**PLUMED = 离线数值 oracle（v0.3 收窄）。** 只用 `plumed driver`（PLUMED 2.10，装在 `./plumed4dev/`）对同一 topology / 坐标 / PBC / CV 定义的帧做对照：CV 值、bias 能量、每个原子上的力、WT-MetaD 的 hill 序列重放（把我们 MD 跑出的轨迹喂给参数相同的 `METAD`，PLUMED 那边开 `GRID_*`，然后比较两边的 HILLS）。**本项目运行路径不依赖 PLUMED；既有 openmm-plumed 构建已用于独立性能对照。** 不只比较最终 FES，还核对局部数值和力；使用现有构建，不再编译 PLUMED。[2]

## 9. Repo 结构：模块边界专门为替换后端做准备

```text
openmm-ES/
├── local project notes
├── OpenMM_ES_Plan_v0.3.md
├── pyproject.toml
├── mlcolvar/                 # 第三方源码，仅供参考，不进 src
├── plumed4dev/               # 用户编译的 PLUMED 2.10，仅用于离线 driver
├── configs/
│   ├── ala2_umbrella.yaml
│   └── ala2_wtmetad.yaml
├── src/om_sampling/
│   ├── spec/                 # CVSpec、BiasSpec、units、topology、serializer
│   ├── cv/                   # CV definitions、selection、reference semantics
│   ├── bias/                 # bias definitions、history/state contracts
│   ├── backends/
│   │   ├── torch/            # TorchScript-compatible math + mlcolvar 导出模型加载
│   │   └── jax/              # placeholder: future implementation only
│   ├── runtime/
│   │   ├── openmm_torchforce.py   # 路径 A/B 组装、global parameter、tabulated 提交、step 分段边界
│   │   └── openmm_pythontorch.py  # 将来（§4.4）；现在不建
│   ├── sidecar/
│   │   ├── worker.py
│   │   ├── methods/          # MetaD/histogram/training/multiple walkers
│   │   └── state_store.py
│   ├── orchestrator/         # v0.3.1：轨迹池 / 任务队列 / 构象存储（FFS、string，§7.4）
│   ├── transport/
│   │   ├── protocol.py
│   │   ├── zmq.py
│   │   └── cuda_ipc.py       # optional; not part of MVP
│   └── diagnostics/
├── tests/
│   ├── reference_cv/
│   ├── finite_difference/
│   ├── plumed_driver/        # 离线 PLUMED 对照
│   ├── bias_timeline/
│   ├── restart/
│   ├── protocol/
│   └── torch_backend/
├── benchmarks/
│   ├── micro/
│   ├── end_to_end/
│   └── nsight/
├── experiments/              # <日期>_<主题>/，包括 Phase 0 冒烟和 G0
├── examples/
│   ├── analytic_models/      # v0.3.1：有精确解的低维势（§7.5）
│   ├── harmonic_distance/
│   ├── ala2_phi_psi/
│   ├── wtmetad_single_walker/
│   ├── sidecar_restart/
│   └── mlcolvar_cv/
└── docs/
    ├── physics_contract.md
    ├── protocol.md
    ├── compatibility.md
    └── benchmark_method.md
```

不要在 repo 里为将来的 JAX 或 `PythonTorchForce` 写一大堆空实现；只保留接口定义、可读的技术契约、与后端无关的 golden tests，以及最小的 placeholder。

**实际建成情况（截至 2026-10-16，Phase 3 进行中）**

已有：
- `pyproject.toml`（没装进环境，用 `PYTHONPATH=src` 跑）
- `configs/ala2_umbrella.yaml`
- `src/om_sampling/`：
  - `spec/`：`cv.py`、`bias.py`、`config.py`
  - `cv/`：`selection.py`、`reference.py`
  - `bias/reference.py`
  - `backends/torch/`：`geometry.py`、`cvset.py`、`biasset.py`
  - `runtime/openmm_torchforce.py`：`PathABias`、`SegmentRunner`
  - `diagnostics/`：`plumed_driver.py`、`native_mirror.py`
- `tests/`：
  - `torch_backend/`、`plumed_driver/`、`finite_difference/`、`restart/`
  - `ensemble/`：系综测试，上面的树里没有，是新增的
  - 共用的 `ala2_case.py`，以及 `data/ala2_frames.npy`
- `examples/ala2_phi_psi/umbrella.py`
- `docs/`：`physics_contract.md`，以及新增的 `STATUS.md`

与上面的树不同的地方：
- **还没建**：`orchestrator/`、`benchmarks/`、`docs/compatibility.md` / `benchmark_method.md`，以及 `tests/` 下的 `reference_cv`、`bias_timeline`（hill 时序测试放在 `tests/metad`）。它们按各自的 Phase 再建。
- **Phase 2 新建（2026-10-16）**：
  - `transport/`：`protocol.py`、`zmq.py`；没有 `cuda_ipc.py`。
  - `sidecar/`：`worker.py`、`state_store.py`、`process.py`、`methods/`（`schedule`、`probe`、`statistics`）。
  - `runtime/sidecar_client.py`。
  - `docs/protocol.md`。
  - `tests/protocol`，以及 `tests/sidecar`（上面的树里没有，是新增的）。
- **Phase 3 新建（2026-10-16）**：
  - `sidecar/methods/metad.py`（PLUMED METAD 网格的 numpy 移植）；`runtime/openmm_torchforce.py` 里的 `PathBMetaD`。
  - `configs/ala2_wtmetad.yaml`、`examples/wtmetad_single_walker/wtmetad.py`。
  - `tests/metad`（上面的树里没有，是新增的；hill 时序的测试在这里，没有单独建 `bias_timeline`）。
  - 多 walker：`sidecar/multi.py`（共用的 Sidecar）、`runtime/multiwalker.py`（启动器）；`wtmetad.py --walkers N`；测试 `tests/protocol/test_multiwalker.py`、`tests/metad/test_metad_multiwalker.py`。没有单独建 `examples/wtmetad_multiwalker`（并入单 walker 示例）。
- **numpy 参考语义放的位置**：放在 `cv/reference.py` 和 `bias/reference.py`，没有单独建 `semantics` 目录。
- **路径 A 的版本时序测试放的位置**：在 `tests/restart` 里。

## 10. 分阶段开发计划与验收

以下保留各日期的原始开发／验收记录；未勾选项需结合当时日期理解，当前完成状态以 STATUS 的 Current snapshot 和具体 RESULTS 为准。

### Phase 0 — 确认真实环境，建立性能账本，过 G0

- [x] 记录版本：Python 3.12、OpenMM 8.5.2、openmm-torch 1.5.1、torch 2.12.0（cu129）、CUDA 驱动；记录 GPU 型号和 precision mode。 **（2026-10-15 已记：Python 3.12、OpenMM 8.5.2、openmm-torch 1.5.1、torch 2.12.0、驱动 580.178.04、2080 Ti；mixed 下 positions 为 float32，double 下为 float64）**
- [ ] 跑 `OpenMM-only` 基线：同一 topology、dt、PME、约束和温压设定下测 ns/day。
- [x] 路径 A：`TorchForce` 零 bias、harmonic distance、torsion 三个例子，确认模块签名、global parameter 怎么传进 `forward`、positions 的 dtype / device、单位和力。 **（2026-10-15 完成，全部通过，见 `experiments/2026-10-15_phase0_pathA/RESULTS.md`）**
- [ ] 同一个简单 restraint 用 OpenMM 原生的 `Custom*Force` / `CustomCVForce` 实现一遍，作为性能和数值基准。 **（数值部分完成：与 TorchForce 在 double 下逐项相等；性能部分待测，GPU 被占用）**
- [x] 同一批帧交给 `plumed driver`，对照 CV 值、bias 能量和力。 **（2026-10-15 完成：CV 值差 1.2e-11 rad；路径 A 总能量差 1.1e-10、逐原子力差 2.5e-9）**
- [ ] 打开 `useCUDAGraphs` 后，确认 `context.setParameter` 仍然生效，并比较 ms/step。 **（setParameter 生效已确认，无一步滞后；ms/step 待测）**
- [x] **G0（强制门，用户 2026-10-15 定）**：在 openmm_dev 的 CUDA 平台上验证路径 B。四项都通过才算 G0 通过：
  1. `TorchForce` 作为 `CustomCVForce` 的 CV，能建立 Context 并正常积分；
  2. `getCollectiveVariableValues` 读出的 CV 值，和单独的 TorchForce 能量、numpy 解析值一致；
  3. table bias 产生的总力等于 $-(\partial V/\partial s)\,\partial s/\partial R$，与有限差分一致；
  4. 在段边界 `setFunctionParameters` + `updateParametersInContext` 之后，下一次能量和力用的就是新网格，提交前后每一步用的是哪个 bias 版本能明确确定。
  
  第 2、3 项的容差按 §11 的原则，从实测的数值噪声推出来，不预先拍数字。
  
  **同时记录，但不作为门槛**：单次 `updateParametersInContext` 的耗时；路径 B 相对路径 A 的 ms/step 开销；CV 数从 1 增加到 2、3 时开销怎么变。
  
  **G0 不通过 → 阻断 Phase 3 的 MetaD**，回到设计层面重新选方案（候选：每次沉积后 reinitialize、等 §4.4），不在路径 B 上一层层叠补丁。

  **G0 结果（2026-10-15，181 / 2080 Ti，ala2，torsion CV，1–3D 周期表，mixed/double × graphs 开/关）：通过。** 四项全部在噪声推出的容差内；double 下路径 B 与原生实现的力完全相等；在段边界提交后，版本 k 管第 (k·n, (k+1)·n] 步，与 setParameter 切换逐位一致，迟一步的对照能检测出来。证据见 `experiments/2026-10-15_G0/RESULTS.md`。Phase 3 MetaD 不再被阻断。未覆盖：非周期表、跨分子 CV 的路径 B、NPT 下的路径 B；性能数字这次 GPU 被别的任务占用，不可用。
- [ ] 用 Nsight Systems（181 上有 `/usr/bin/nsys`）看 Force 计算、kernel launch、D2D / CPU 传输和同步点，不预先承诺加速比。

**完成判据**：给出同一体系 `T_base` / `T_native` / `T_torchA` / `T_torchB` 的可重现实测值，并注明 GPU 型号；Torch 的力与原生实现、`plumed driver` 精确对齐；G0 有明确的通过 / 不通过结论和证据。

**Phase 0 现状（2026-10-15）**：
- **数值部分和 G0 已完成。**
- **性能账本还没测**，原因是 181 的 GPU 一直被别的窗口的任务占用：先是 PID 6479 的 `long_run_1aki.py`，后来是 PID 286642 的 `replay_s1.py`。
- **T_native 怎么测**：Phase 1 的 `diagnostics/native_mirror.py` 可以对任意配置生成原生实现。但它只能用来测性能和估计 mixed 精度的噪声，不能当 double 精度的参考（见 §14）。
- **在哪张卡上测**：按 §12，到 4090 / 5090 上测，等用户安排。

### Phase 1 — Torch CV/Bias 能用（最高优先级）

- [x] 用 Python / YAML 定义 CV 和 bias，统一选原子、PBC 和单位。 **（`src/om_sampling/spec`、`cv/selection.py`；约定见 `docs/physics_contract.md`）**
- [x] Distance、angle、torsion、COM 和算术组合，集中在一个能过 TorchScript 的 Torch 模块里。 **（`backends/torch/cvset.py`：一次 gather，组中心一次 index_add，按种类批量计算，跨分子最小镜像；算术组合 = PLUMED COMBINE，不支持嵌套）**
- [x] Harmonic、walls、umbrella、可随时间调参的 restraint（通过 global parameter）。 **（PLUMED RESTRAINT / UPPER_WALLS / LOWER_WALLS 语义；`update_schedule` = MOVINGRESTRAINT 的分段常数版本，段长 n=1 时等同）**
- [x] 基于 `TorchForce` 的 live evaluator（路径 A）。 **（`runtime/openmm_torchforce.py`：`PathABias` + `SegmentRunner`；forward 签名按参数个数在运行时生成）**
- [x] 有限差分检查、PBC / 盒矢量检查、重启和带版本的状态。 **（2026-10-15，见 `experiments/2026-10-15_phase1/RESULTS.md`）**

**完成判据**：用户不用自己写 TorchScript，只要声明 2D φ/ψ 或 distance CV，就能在 OpenMM 里跑 umbrella sampling，并且有物理正确性测试。

**Phase 1 结果（2026-10-15，181 / 2080 Ti，GPU 与别的窗口共用，所以没有性能数字）：功能和正确性完成。** 用 YAML 声明 φ/ψ，再跑 `examples/ala2_phi_psi/umbrella.py` 就能跑 umbrella 窗口（2 个窗口冒烟加续跑已验证；生产规模的 144 窗口 × 1 ns 和 WHAM/MBAR 都没跑，要先报计划）。

正确性证据：
- CV 和 bias 与 numpy 一致（≤2.7e-15）；
- 与 `plumed driver` 一致（CV ≤1.6e-12，能量 8.0e-10，逐原子力 9.3e-9）；
- FD 比值 0.033；
- mixed 精度在噪声的 1/7 以内；
- 平移晶格像后 CV 不变；
- 崩溃后续跑与不中断的运行逐位一致；
- 版本时序可以逐段核对；
- 解析双阱模型上 umbrella 窗口的 ⟨r⟩ 和 Var(r) 与精确分布一致（最大 |z| 1.55）。

反向对照（同一批数据对错误的参考值）："漏掉 ½" 偏离到 16.6σ；漏掉 r² Jacobian 只偏离到 5.0σ，这类错误这个测试只能勉强看出来。

### Phase 2 — Sidecar + ZeroMQ 基础闭环（不要跳过）

- [x] 启动独立的 Python / Torch Sidecar；MD 仍然能独立积分。 **（`sidecar/worker.py`，由 `sidecar/process.py` 用 Popen 启动；Phase 2 的 Sidecar 只用 numpy + pyzmq，不 import torch）**
- [x] 一开始只传 `(step, simulation_time, CV, bias_version)` 这样的小消息，CV 按 §5.5 读取。 **（协议 `esc.v1`，Phase 3 升级为 `esc.v2`，见 `docs/protocol.md`）**
- [x] Sidecar 计算样本统计、写 checkpoint，构造一个带版本的静态 / 按时间调度的 bias 更新。 **（`schedule` 方法；统计放在单独的 analysis lane）**
- [x] MD 在 step 分段边界安全提交；消息有序号、ACK、去重、超时和重连。 **（丢包靠 PING/PONG 判定，不用超时阈值；`wait_timeout_s` 可选）**
- [x] 验证 Sidecar 很慢、暂停或崩溃时，strict 和 async 两种模式的行为都符合契约。 **（strict 下与本地 Phase 1 逐位一致）**

**Phase 2 结果（2026-10-16，181 / 2080 Ti，只做正确性）**：

- **测试**：`tests/protocol` 7 项、`tests/sidecar` 8 项，全部通过。
- **strict 模式**：下列情况都与本地 schedule 逐位一致，Sidecar 的日志也与不中断的运行一致：
  - Sidecar 慢、暂停（SIGSTOP）、崩溃后 relaunch；
  - MD 崩溃后续跑；
  - 起点步数不是 n 的倍数。
- **async 模式**：
  - 滞后的提交记录了 `produced_at_step`；
  - MD 只在开始和结束处等待；
  - Sidecar 永久消失时 MD 照常跑完，pending 消息保存在 `state.json`；
  - 带 pending 续跑时，每个样本恰好到达一次。
- **opus 审查**：发现 1 个 P0（更新边界原来按 `step % n` 判定，起点不对齐时 bias 会悄悄停止更新）和 4 个 P1，都已修复，并补了反向对照测试。
- **未做**：
  - 本地 fallback；
  - backpressure（留到 Phase 3）；
  - 多 walker；
  - tcp。
- **已知代价**：strict 模式下，analysis lane 会卡住 checkpoint；Sidecar 的输出目录放在 NFS 上时，同步点会被拖慢。

**完成判据**：Sidecar 真的是另一个进程；它的运行时长、独立的 GC 和日志不会无故阻塞 MD 的每一步，只在定义好的参数依赖点同步。

### Phase 3 — WT-MetaD + 多 walker（**前提：G0 通过**）

- [x] 用路径 B 实现 1D / 2D MetaD 和 WT-MetaD；hill 状态在 Sidecar 里以 hills 列表的形式保存，投影成网格后再提交。沉积时序写进 `docs/physics_contract.md`。 **（2026-10-16：`sidecar/methods/metad.py`、`PathBMetaD`；时序见 `docs/physics_contract.md` §5）**
- [x] Sidecar 持有并合并 hills，更新 MD 侧的网格。 **（单 walker 和多 walker）**
- [x] 单 walker `strict`：用 `plumed driver` 重放（`METAD` 参数相同，并开 `GRID_*`），对比 hill 历史和 bias 力。 **（hill 中心、高度、V(s)、dV/ds 都在舍入误差界内一致；表格插值与 PLUMED 网格插值的差异已量化）**
- [x] 多 walker `strict` 的一致性；`async-lagged` 的版本记录；replay 测试。 **（2026-10-16，按 D2：共用一个 Sidecar（`sidecar/multi.py`），启动器 `runtime/multiwalker.py`；strict 与 PLUMED `WALKERS_MPI` 的 hill 完全一致，walker / Sidecar 崩溃续跑逐位一致；见 `docs/physics_contract.md` §6、`docs/protocol.md` §7）**
- [x] 模拟 Sidecar 迟到、消息乱序、缓冲溢出和重启恢复。 **（迟到、乱序、重启恢复已有测试；背压按 D4 实现（2026-10-18）：Sidecar 暂停时 pending 峰值 5 ≤ 推导上界 8，不设上界的反向对照为 14；证据见 `experiments/2026-10-17_phase3_backpressure/RESULTS.md`。两项 PLUMED 重放对照因 180 上 plumed 起不来，待在 181 补跑）**

**Phase 3 进度（2026-10-16，181 / 2080 Ti，只做正确性）**：单 walker 和多 walker 的 strict / async WT-MetaD 完成，证据见 `experiments/2026-10-16_phase3/RESULTS.md`；缓冲溢出 / 背压 2026-10-18 按 D4 完成，证据见 `experiments/2026-10-17_phase3_backpressure/RESULTS.md`。
- hill 时序按 D1 对齐 PLUMED：边界 b 读 CV，`step(1)` 后提交含 hill b 的网格；strict 运行与测试里独立写的参考逐位一致，提前一步提交的反向对照在第一个 hill 之后的边界就分开。
- Sidecar 的 METAD 网格是 PLUMED 源码的 numpy 移植，与 `plumed driver` 重放在舍入误差界内一致。
- 协议升级到 esc.v2（D3）：Sidecar 状态存在 MD 的 checkpoint 里，Sidecar 工作目录在 `/dev/shm`。
- MD 崩溃（含待提交的 hill）、Sidecar 崩溃、续跑延长都与不中断的运行逐位一致。
- 多 walker（D2）：共用一个 Sidecar，strict 按 PLUMED `WALKERS_MPI` 的轮次沉积，与 `plumed driver --multi` 的 hill 完全相同；walker 崩溃（含停在不同 checkpoint）、Sidecar 崩溃后续跑都与不中断的运行逐位一致；async 多 walker 不保证续跑后逐位复现（每个 hill 仍恰好一次）。
- 限制：只支持周期 CV；`pace` 必须等于 `segment_steps × update_stride`；表格力是 OpenMM 的样条，不是 PLUMED 的；跨节点 `tcp://` 暂不做（用户 2026-10-16）。

**完成判据**：从 checkpoint 恢复后得到同一逻辑下的 bias 历史；不会因为网络波动而无声地丢 hill。

### Phase 4 — 更复杂的 CV / mlcolvar / 性能优化

**首批实现方案（2026-10-18）：固定完整 pair 集。** `coordination` 在构造模块时展开两组原子的笛卡尔积，
去掉 self-pair、把无序重复 pair 合并；`contacts` 使用显式、唯一的原子 pair（可带权重）。这两种都是标量，
contact map 用每个 pair 一个 `contacts` CV 表达。pair 索引固定，所有 pair 每步都算，多个 CV 共用距离；
不按初始构象删 pair，不维护动态邻居表，所以粒子移动或盒子变化不会漏邻居，代价仍是 O(P)。
首版开关函数定义为 `s(r)=1/(1+(r/r0)^nn)`（正偶整数 nn，默认 6），可选在 `cutoff_start < cutoff` 区间
乘 quintic smoothstep（`t=(r²-cutoff_start²)/(cutoff²-cutoff_start²)`，钳制在 [0,1]），
从 1 平滑降到 0，cutoff 外严格为 0。截断区间也是 CV 身份的一部分；它不是
PLUMED RATIONAL 的 D_MAX stretch，不能直接声称数值等价。前向使用平方距离计算，重合原子的梯度也有限。
这一步只验证 TorchScript / 固定张量形状、数值和力；CUDA Graphs 实测及性能结论另行记录。

后续若改为稀疏邻居表，必须先补 skin、每步位移/盒子失效检测和容量溢出拒绝的完整协议；
仅在段边界重建不足以保证段内不漏 pair。首版不把稀疏邻居表或 Phase 4 整体标为完成。

- [x] 首批 coordination / 显式 contacts / contact-map 标量分量（2026-10-18，CPU 数值与梯度验证；`docs/phase4_initial.md`）。
- [x] RMSD / path CV（2026-10-19，PLUMED RMSD / PATHMSD 语义，与 `plumed driver` 对照；`docs/rmsd_path.md`，`experiments/2026-10-19_rmsd_path/RESULTS.md`）。发现 openmm-torch 的 `torch.jit.freeze` 会去掉 `.detach()`，规则写进 contract §1.2。
- [x] OPES_METAD（2026-10-20，PLUMED 语义，固定 SIGMA，单 walker，路径 B 网格表；用户决定 P1–P4）：Sidecar 与 `plumed driver` 重放在测得的舍入噪声内一致、每次合并决策一致；strict 逐位一致、续跑逐位一致；ala2 GPU 冒烟。PLUMED 的力不等于 −∂V/∂s、表在 kernel cutoff 处的误差写为已知差异（contract §5.1；`experiments/2026-10-20_opes/RESULTS.md`）。FES 检查（O-V4，2026-10-20，183，32 × 8 ns）：重加权 FES 在统计误差内等于精确解，表与直接求和的差别在 FES 上不可见（`experiments/2026-10-20_opes_fes/RESULTS.md`）。
- [x] 子采样 eABF + CZAR（§7.3 ②-a，2026-10-20，一维，用户决定 A1–A6）：估计量与独立 numpy 参考一致，力与解析一致，strict 逐位一致、续跑逐位一致，ala2 GPU 冒烟（`experiments/2026-10-20_eabf/RESULTS.md`，contract §5.2）。FES 检查（A-V4，183，32 × 48 ns）：CZAR 的 FES 在统计误差内等于精确解（RMSE 0.020 kJ/mol，分辨率 0.11 kJ/mol，`experiments/2026-10-20_eabf_fes/RESULTS.md`）；二维要 Poisson 积分，下一步。
- [ ] 新 pair CV 的 CUDA Graphs 实测；RMSD 的性能实测（Jacobi 的 kernel 数）。
  **设计约束（2026-10-16，参考 PLUMED 团队的性能教程 [10]）：**
  - **cutoff 与邻居表。** coordination / contact 这类成对 CV 不加 cutoff 是 O(N²)；PLUMED 用开关函数的 `D_MAX` 让函数在 cutoff 外严格为 0，再配 linked-cell 和稀疏存储，降到 O(N)。我们的难点是 **CUDA Graphs 要求形状固定，而邻居表的长度是动态的**。候选做法：固定容量的邻居表加 mask（溢出时显式报错或重建 Context，不能悄悄截断），或者只在段边界重建邻居表。动手前先在设计稿里定方案，并测 graphs 开 / 关的代价。
  - **cutoff 改变了 CV 的定义。** `D_MAX` 截断后的 CV 与不截断的不同；与 `plumed driver` 对照时两边必须用同样的 `D_MAX`，误差要量化，不能当成数值噪声。
  - **mask 预筛选。** 先用便宜的量（例如某个球内的原子）筛出参与计算的原子，再算昂贵的部分（PLUMED 的 `MASK`、`STRANDS_CUTOFF`）。同样受固定形状的约束。
  - **共享中间量。** 多个 CV 共用一张距离矩阵 / 接触矩阵只算一次（PLUMED 重写后正是靠这个消掉大部分额外代价）。我们"所有 CV 放进一个 TorchScript 模块"的做法（§4.3）天然支持，新 CV 要沿用。
  - **前向和反向分开计时。** PLUMED 实测算力会让代价翻 2–3 倍；我们的力来自 autograd 反向，性能账本里要把 CV 前向和反向分开列。
  - **多时间步。** 昂贵的 CV / bias 放进单独的 force group 用多时间步积分（§5.2 已列为候选），要单独验证数值稳定性和方法定义。
- [ ] 接入其他项目提供的冻结 ML-CV：特征／归一化／PBC、梯度、模型身份和本地推理；模型切换作为显式重启点。本项目不训练，MOLINK 远期推理接口按既有路线等待。
- [ ] 比较 CUDA Graphs 开 / 关、CV batch、减少 Force 数量、减少数据分配的效果。
- [ ] 只有确实存在频繁的大数据跨进程传输时，才做 CUDA IPC staging buffer 原型。
- [ ] 如果 Torch 调度或反向图仍然是瓶颈，再挑热点试 Triton / CUDA / 自定义 autograd；**这不是强制里程碑**。

**完成判据**：在不牺牲正确性的前提下，在真实的复杂 CV 体系上（在 4090 / 5090 上测）得到可复现的总吞吐提升，或显著的可用性提升。

### Phase 4.5 — `PythonTorchForce` adapter（条件：openmm-torch 正式发布）

- [ ] 新增 `runtime/openmm_pythontorch`，和 TorchForce runtime 跑同一套 golden tests 和 bias timeline 测试。
- [ ] 评估用它取代路径 B 的网格 bias（解除 3 维上限，多个 CV 合并成一次 callback）。
- [ ] openmm_8.6_dev 届时会转为生产环境（用户 2026-10-15）；迁移计划到那时另写。

### Phase 5 — JAX Adapter（等接口可用；不影响前面各阶段）

- [ ] 确认计划使用的 OpenMM↔JAX bridge 在目标 OpenMM / CUDA / JAX 版本上真正支持实时的 energy + force 通道。
- [ ] `backends/jax` 复用同一套 `CVSpec`、`BiasSpec` 和带版本的 bias checkpoint。
- [ ] 不依赖 Torch 的 IPC 对象；共享 buffer 通过可替换的 transport adapter 重新实现。
- [ ] 对同一个快照，比较 `torch` 和 `jax` 的 CV、bias 能量和 VJP 力。
- [ ] 对 static umbrella、MetaD timeline、restart 和 ns/day 重新验证。

**完成判据**：同一份 config、同一个算法协议，可以指定 `backend=torch` 或 `backend=jax`（各自在支持的 runtime 上运行）。不要求两者的轨迹逐步 bitwise 一致。

## 11. 科学验证矩阵（任何后端都必须通过）

| 范畴 | 测什么 | 重点 |
|---|---|---|
| CV 值 | 与 `plumed driver` / 解析结果对比 | nm/rad、PBC、选原子、最小镜像、分支切割 |
| CV 梯度 | autograd 与有限差分对比 | torsion 接近奇点、RMSD 简并、周期变换 |
| 力 | `F = -∇U`；路径 B 的链式法则 | GPU 精度与差分步长；虚功测试 |
| Bias 状态 | 事件步号 + `bias_version_used` | hill 是在本步还是下一步生效，要明确，并与 PLUMED 对齐 |
| 系综 | static umbrella / WT-MetaD 的采样统计 | 考虑相关时间和统计误差，不要求逐帧相同 |
| 重启 | 全状态 checkpoint 和 replay | integrator 和随机数种子、待提交的更新、hill / 模型版本 |
| 设备 | 2080 Ti 做正确性；4090 / 5090 做性能 | 5090（sm_120）上先冒烟确认能跑；不强求各卡精度一致 |
| Runtime | worker 缺失或过时 | 超时、重复、丢包、乱序、状态冲突、背压 |
| 后端迁移 | 跨后端 / 跨 runtime 的 golden vectors | 容差一致；不允许把差异藏在无声的 fallback 里 |

**容差原则（v0.3 新增）**：每个比较项都要写明比较的量和它的量级、实测的噪声（重复运行的抖动、float32 和 float64 之间的差异，`plumed driver` 用的是 double）、阈值取噪声的几倍及其依据。不预先拍数字，换体系或换方法时重新推导。

有 NPT / barostat 的体系，要单独测试 box、压力和 virial 的语义；验证之前，只能声称支持已经测试过的系综组合。

## 12. 性能评估的客观指标

对同一个体系分别测：

1. OpenMM-only
2. OpenMM + 原生 `Custom*Force` / `CustomCVForce`（只要能用 OpenMM 表达式写出来）
3. OpenMM + TorchForce 路径 A（静态 bias）
4. OpenMM + TorchForce 路径 B（CustomCVForce + table）
5. 3 或 4，再加上 Sidecar
6. OpenMM + MOLINKForce（原生 CV／bias，含对应 Sidecar／输出策略）
7. OpenMM + openmm-plumed（使用既有构建；记录线程、输入及定义差异）
8. （以后）`PythonTorchForce` / JAX

第 2 项可以用 `src/om_sampling/diagnostics/native_mirror.py` 从同一份配置生成（一个 CustomCVForce，全局参数名和路径 A 一样）。限制：组中心不能跨分子。

**后续范围更新（2026-10-30 起）**：用户已授权 openmm-plumed 对照，已有可移植构建与多线程同卡结果；它与原生 OpenMM、TorchForce、MOLINK 一并进入账本。用户 2026-11-10 禁止再编译 PLUMED；某 action 在现有目标机构建中缺失时，记录缺口并保留能做的数值对拍，不为它重建依赖。

**为什么不拿 `plumed benchmark` 当对照（2026-10-16，用户确认）**：PLUMED 2.10 自带 `plumed benchmark`（本地 `plumed4dev` 里有），它在内存里的固定坐标上反复算一份 input，测的是 CV 本身的计算代价 [10]。但在 GPU MD 里接 PLUMED，每一步都要：坐标 GPU→CPU、CPU 算 CV 和 bias、力 CPU→GPU，并且每步都有一次同步，打断 GPU 的 kernel 队列。这一来回和同步的代价不随 CPU 优化而消失，卡越快、单步越短占比越大，5090 上最不能容忍（用户 2026-10-16）。`plumed benchmark` 恰好把这部分排除在外，拿它对照会让 PLUMED 显得比实际快。所以不用。

**反过来，我们自己的"每步没有 CPU–GPU 往返"也要实测，不能只当前提**：openmm-torch 在 CUDA 上是否完全不经过 host、有没有隐藏的同步，由 Phase 0 的 nsys 一项给出（§10）。账本里单列"每步的同步点数"和"每步的 D2H / H2D 字节数"。

核心统计：**ns/day、ms/step、CV + bias 的额外开销（前向和反向分开）、GPU 时间线、kernel launch 次数、每步的同步点数（含 §5.5 的 CV 读取，按段摊薄后的值）、每步的 D2H / H2D 字节数、`updateParametersInContext` 的耗时、VRAM 峰值、Sidecar 的队列长度、bias 版本的滞后。**

**测量方法（写 `docs/benchmark_method.md` 时沿用，借鉴 [10]）**：
- 微基准（只测 CV / bias 模块）：固定的坐标快照放在 GPU 上反复调用，排除初始化、TorchScript 编译和 CUDA Graphs 捕获；
- 端到端：真实 MD，预热后计时，记录 nsys 时间线；
- 两个版本 / 两种配置交替运行，减少机器负载漂移的影响；
- 重复测量，用 bootstrap 给误差；没有误差的数字不用来下结论；
- 每个数字注明 GPU 型号、体系规模、CV 数量、precision 和 graphs 开关。

**硬件**：性能结论要在 4090 / 5090 上测，因为项目的动机就是"高端卡上 CV 成了瓶颈"。2080 Ti 上的性能数字只能作为开发参考，**不能拿来否决方案**。每个数字都注明 GPU 型号。

**关于 GPU 很难算满**：SM 利用率低，可能是 CPU 调度、同步、kernel 太短、SM 并发受限造成的，也可能只是小体系在单卡上本来就用不满。要看时间线，不能只看 GPU 利用率的百分比。

只有证明 CPU round-trip 或 Python 调度确实占了主要耗时，才值得优先优化对应的路径。Sidecar 作为独立进程，可以让一部分 CPU 工作不干扰关键路径；**但如果在同一张 GPU 上同时训练大网络，它也会和 MD 抢显存带宽和算力**。实测性能变差时，允许配置 `sidecar_device=cpu` 或用第二张 GPU。

## 13. 交付顺序：最小成功路线

```text
0) Phase 0：基线 + 路径 A 冒烟 + G0（路径 B 验证）
        ↓
1) OpenMM + TorchForce（路径 A）+ torsion / umbrella
        ↓
2) CV/Bias Torch 库（能过 TorchScript、可复用、可测试、和 IPC 无耦合）
        ↓
3) ZeroMQ Sidecar：只传 CV 样本和带版本的更新
        ↓
4) strict WT-MetaD（路径 B，G0 通过为前提）+ plumed driver 对照 + restart
        ↓
5) coordination / RMSD / mlcolvar（TorchScript 导出）/ 多 walker
        ↓
6) profiling：CUDA Graphs / CUDA IPC / native kernel（有必要时才做）
        ↓
7) PythonTorchForce adapter（openmm-torch 发版后）；JAX backend（接口可用后）
```

**进度（2026-10-16）**：
- 第 0 步：数值部分和 G0 已完成，性能没测。
- 第 1、2 步：已完成，在 ala2 上做过冒烟，并有正确性和系综测试。
- 第 3 步（Sidecar）：已完成（2026-10-16），见 `experiments/2026-10-16_phase2/RESULTS.md`。
- 第 4 步（strict WT-MetaD）：单 walker 和多 walker 已完成（2026-10-16，正确性），见 `experiments/2026-10-16_phase3/RESULTS.md`；背压 2026-10-18 完成（D4）。第 5 步里的多 walker 因此已经提前完成。
- 当前状态以 `docs/STATUS.md` 为准。

**V1 发布门槛**：`Torch CV/Bias`、`TorchForce`（路径 A + 路径 B）、`basic Sidecar`、`strict umbrella`、`strict single-walker WT-MetaD`、`checkpoint/restart`、`plumed driver 数值对照`、`在高端卡上的性能基准`，全部完成。**现状（2026-10-16）**：除"在高端卡上的性能基准"外，其余各项的功能和正确性都已完成（ala2 上验证；umbrella 只做了 2 个窗口的冒烟，没有生产规模的运行）。

### 首先明确不做

- 不等 JAX 或 `PythonTorchForce` 完善才开工；不提前开发依赖于不存在或未验证接口的 adapter。
- 本项目实际采样不依赖 PLUMED；openmm-plumed 仅用于已授权对照。使用现有构建，禁止再编译 PLUMED（用户 2026-11-10）。
- 不复制 PLUMED 所有的 action，也不把完整的 PLUMED parser 当成 V1 的前提。
- ~~不为最简单的几何 CV 自研一套 CUDA OpenMM 插件。~~ **作废（用户 2026-11-05："明确 MOLINK 做起来 多个方法 都做起来"；见 §0.1.1 和 `docs/design_molink_leg.md`）。**
- 不在 ZeroMQ 里传每一步的完整 GPU 坐标和力，假装这样能加速积分。
- 不把 `torch.multiprocessing` 共享 CUDA tensor 直接当成将来 JAX 也能用的通用跨进程协议。
- 不把 Sidecar 的 async-lagged 更新冒充严格同步的 Metadynamics。
- 不为了 GPU 利用率牺牲端到端的 ns/day 或采样的正确性。
- 不用 hash 判断身份、缓存或续跑能否复用。

## 14. 还需要小实验确定的工程细节（不能想当然）

- TorchForce 1.5.1：global parameter 以什么顺序、什么形式传进 `forward`；positions 实际的 dtype（float32 还是 float64，和 precision mode 有没有关系）；`setUsesPeriodicBoundaryConditions` 打开后 box 的格式。
- `useCUDAGraphs`：哪些模块能被捕获；开了之后 `setParameter` 是否仍然生效；warmup 步数怎么定。
- 路径 B（G0）：TorchForce 放在 CustomCVForce 里的 CUDA 开销；`updateParametersInContext` 的耗时随网格大小怎么变；有多个 CV 时的开销。
- **CUDA 平台会把分子整体平移回盒子里，TorchForce 收到的就是平移后的坐标**（冒烟 3、4 已实测）。TorchForce 不管单独用还是放在 `CustomCVForce` 里、开不开 graphs，看到的都是平移后的坐标；`setPositions` 时就平移一次，运行中还会再平移，平移以 OpenMM 意义上的"分子"为单位（任何 Force 里的 bond 都会把原子连成同一个分子）。**因此：凡是跨分子的 CV，在 TorchScript 里必须用 `boxvectors` 做最小镜像**（TorchForce 要设 `setUsesPeriodicBoundaryConditions(True)`）；同一分子内部的 CV 不需要。最小镜像的 TorchScript 实现（三斜约化形式）已和 numpy、原生带 PBC 的 `CustomBondForce` 对过，NVT、NPT 下都一致（距离差 ≤3.7e-7 nm）。注意：在 System 里给 CV 原子加 bond（哪怕 k=0）会改变分子划分，也会改变平移行为。这正是 eABF 的 pair λ 能用的原因，但不要无意中引入。
- **重复 `setPositions`（坐标完全相同）也会改变 DeterministicForces 轨迹**（2026-10-15 实测：1 步后差 2.3e-7 nm，500 步混沌放大到 0.32 nm；只调 `getState` 不影响；内部原因未查）。所以：比轨迹的测试，各 context 的 API 调用序列必须完全一致；Phase 3 的 restart 应走 `createCheckpoint` / `loadCheckpoint`，不能假定 `setState` / `setPositions` 能逐步复现（建 restart 时验证）。见 `experiments/2026-10-15_phase0_pathA/RESULTS.md`。
- **TorchForce 的 global parameter 是按添加顺序、作为位置参数传进 `forward` 的**，每个都是 shape (1,) 的张量，dtype 和 positions 一样（mixed 下是 float32，double 下是 float64）。因此 Phase 1 在运行时按参数个数生成 forward 签名（`exec` + `linecache`；CUDA Graphs 下也能用，`setParameter` 能传到）。见 `experiments/2026-10-15_phase1/probe_codegen.log`。
- **原生 `CustomCVForce` 不能当 double 精度的参考**：CUDA double 下，它算出的力和 PLUMED 差 7.5e-9 到 3.4e-7，TorchForce 只差 ≤9.3e-9。数量级和"内层 CV 的力按 2^-32 定点量化，再乘以 dV/ds"吻合，但没有进一步核实。double 精度的对照一律用 `plumed driver`；原生实现只用来估计 mixed 精度的噪声尺度。见 `experiments/2026-10-15_phase1/diag_native_double.log`。
- 盒矢量会不会引入每一步的 CPU→GPU 小数据更新；barostat 更新盒子时，缓存怎么失效。
- `torch.multiprocessing` 共享 CUDA tensor 的对象生命周期、生产者和消费者的关闭顺序，以及 Sidecar 崩溃后的恢复。
- 不同体系规模、CV 密度和同卡 Sidecar GPU 负载下，是否真的有加速；什么时候另配 GPU 更合理（在 4090 / 5090 上测）。
- 5090（sm_120）兼容性已有多轮实际运行证据；新模型／新模块仍先做相应冒烟。
- JAX 的接入路径，以有公开、可维护的接口能真正完成 `positions → CV → energy/forces → OpenMM integration` 为验收条件；**不能因为 JAX 支持 DLPack，就当作 OpenMM-JAX 的力桥接已经完成**。

## 15. 参考资料（优先官方源码和文档）

1. OpenMM-Torch 官方仓库（`TorchForce`、global parameter、`useCUDAGraphs`；`PythonTorchForce` 目前只在 main 分支）：<https://github.com/openmm/openmm-torch>；v0.8 release notes 记载修复了 TorchForce 和 CustomCVForce 的兼容性问题（用户核对，2026-10-15）
2. PLUMED 用户手册（`driver`、`METAD`、`GRID_*`）：<https://www.plumed.org/doc>；本地源码在 `<home>/plumed-2.10.1`
3. mlcolvar 官方文档：<https://mlcolvar.readthedocs.io/en/release-2.0/>；本地源码在 `./mlcolvar/`
4. NVIDIA CUDA 进程间通信：<https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/inter-process-communication.html>
5. PyTorch `torch.multiprocessing` / 共享 CUDA tensor：<https://docs.pytorch.org/docs/stable/multiprocessing>
6. ZeroMQ Guide，通信模式和 socket 语义：<https://zguide.zeromq.org/docs/chapter2/>
7. JAX `from_dlpack`、共享内存和外部写入的限制：<https://docs.jax.dev/en/latest/_autosummary/jax.dlpack.from_dlpack.html>
8. PySAGES 官方仓库：<https://github.com/SSAGESLabs/PySAGES>
9. OpenMM `CustomCVForce`：<https://docs.openmm.org/latest/api-python/generated/openmm.openmm.CustomCVForce.html>；OpenMM 自带的 MetaD 实现：`openmm/app/metadynamics.py`（openmm_dev 里，第 127、221–224 行）
10. D. Rapetti, M. Bonomi, C. Camilloni, G. Bussi, G. A. Tribello, "Making PLUMED fly: a tutorial on optimizing performance", arXiv:2511.02699（2025-11）：<https://arxiv.org/html/2511.02699v1>。用到的结论（向量化 action、`D_MAX` + linked-cell、`MASK`、共享中间量、算力使代价翻 2–3 倍、`plumed benchmark` 的方法）是通过网页摘要读到的，细节【未逐条核实】；用到具体数字前先读原文

---

## 当前实施原则（2026-11-13 整理）

- 保留 TorchForce 默认路径与原生 MOLINKForce；数学语义、Sidecar、提交／恢复运行层共用。原生模块当前为 0.8.0，能力和覆盖以 STATUS / RESULTS 为准。
- A1 hydration、A2 groups、A3 PATHMSD、A5 hydration 邻居接入已完成。近期 A4 secondary OPTIMAL / SIMPLE，A6 Q4/Q6 按接口和科学需求接续；Atlas 的其余 194 项保留长期候选身份。
- 每步力与历史状态更新分开；D1、strict/async、D4 和联合 checkpoint 按现有 contract / esc.v2 执行，不以性能优化改写方法语义。
- E1 整理入口、版本和论文证据，按 11-13 授权搭框架；应用体系用户尚未决定，见 `paper/`；E2 仅在瓶颈证据支持时探索共享计算／原生 Graph。当前文档整理不启动实现、构建或占卡。
- 性能分别报告 CV／bias 增量、积分循环和完整 Job，使用同机对照。PLUMED 作独立数值／性能参照，使用现有构建；禁止重编。
- ML 模型由其他项目提供；JAX / PythonTorchForce 在约定接口可用后再接，不提前写空 adapter。
