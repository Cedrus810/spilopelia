# OpenMM Enhanced Sampling Runtime — Torch-first / JAX-ready / Sidecar-enabled

> **⚠ 已被 v0.3 取代（2026-10-15）：见 `OpenMM_ES_Plan_v0.3.md`。本文中以 `PythonTorchForce` 为前提的内容（§1、§4、Phase 0/1 等）和 PLUMED 性能基线都已作废，不要据此实现。**

**总体设计与实施计划 v0.2**  
**日期：2026-10-15**  
**状态：待实现的工程设计；除引用的第三方接口外，本文中的模块和协议均为规划，不代表已经实现。**

> **一句话：先用 OpenMM + `PythonTorchForce` 把 PLUMED 风格的 CV/Bias 和增强采样方法跑起来；从第一天就隔离计算后端和进程间协议；通过 ZeroMQ Sidecar 承担不必在每步积分时执行的计算、训练和状态更新。未来 JAX 接口成熟后，可以替换 Torch，而不必重建上层算法与分布式管理。**

## 0. 相对 v0.1 的重大修订

| 议题 | v0.1 倾向 | v0.2 决定 |
|---|---|---|
| 首要目标 | GPU CV engine / CUDA kernel 优化 | **尽快产出可用的增强采样框架；保持 Torch/JAX 可替换** |
| 第一版计算后端 | Torch 只是过渡，尽快下沉 CUDA | **Torch 是正式 V1 后端，不因未来 JAX 而延期** |
| Sidecar 的角色 | 偏附加的协调模块 | **从早期定义的正式组件；进程隔离、维护 bias 状态与异步任务** |
| 实时 bias force | 考虑 GPU 原生 kernel | **当前优先 `PythonTorchForce`，在 MD 进程本地计算** |
| JAX | 尽快直接接入 | **只冻结计算契约和测试；等接口成熟再实现** |
| IPC | 可能从一开始做 CUDA IPC | **ZeroMQ 先传小消息；确需大量 GPU 数据时再做 CUDA IPC** |
| PLUMED | 大量 action 的 GPU 移植 | **分阶段覆盖最常用 CV/Bias；与 PLUMED 做数值对照** |
| 自研 CUDA/Triton | 核心路径 | **性能剖析后才可选引入，不是产品成立的条件** |

**反目标**：不为了实现未来的 JAX，把今天的代码重写成复杂的通用 tensor framework；不把物理算法正确性让位于“非阻塞”这个口号；不预先宣称可以让所有模拟快数倍。

## 1. 最重要的架构原则

1. **MD 进程独立、尽可能单纯。** OpenMM 做积分、常规势能和每一步严格需要的偏置力。不在 force callback 内训练网络、写文件、等待远程数据分析或启动 JAX 编译。
2. **Sidecar 是独立进程，先 Torch 后 JAX。** 它负责不必每步同步完成的 CV 分析、histogram/hills 汇总、模型训练、bias/grid/model 预计算、多 walker 协调和 checkpoint 协助。
3. **Torch/JAX 是数学后端，不是消息协议。** 控制消息不携带 `torch.Tensor` 或 JAX 对象的 Python pickle；都使用明确的数值 schema、版本与 buffer 元数据。
4. **CV 和 Bias 独立建模。** `s=f(R, box)` 与 `V=V(s; state)` 分开，力按链式法则计算；历史依赖型 bias 另有显式状态转移。
5. **物理上的依赖不能靠 ZeroMQ 消除。** 如果积分本步必须使用本步坐标下的新 bias force，就必须等这股力算完。Sidecar 异步化只适用于可以延后的工作，或明确声明了延迟更新语义的采样方法。
6. **从一开始设两个验证模式。** `strict` 精确规定 deposition / 参数提交的步号；`async-lagged` 允许迟到的状态更新，但视为不同采样时序，不能冒充同步 MetaD 的等价实现。

### 特别澄清 `PythonTorchForce`

官方 OpenMM-Torch 推荐 `PythonTorchForce`，其 callback 接收 OpenMM 提供的 positions GPU tensor，返回能量和力；CUDA 平台上的同卡数据交换可避免 GPU→CPU→GPU 搬运，但不等于 Python callback 没有调度开销，也不等于它本身会在 Sidecar 进程内运行。[1]

所以 **V1 由同一套 Torch CV/Bias 库支持两种部署**：

- **Live evaluator**：在 OpenMM 进程里被 `PythonTorchForce` 调用，严格计算本步需要的 CV / energy / bias force。
- **Sidecar worker**：在独立进程里复用相同 CV/Bias 定义，对传来的采样快照进行分析、统计、训练、构建新的 bias 状态。

如果未来确实希望每一步 force 都在 Sidecar 算，可以提供 **`remote-strict` 实验模式**，但它必然需要 round-trip + 同步，是性能对照或复杂算法实验模式，而不是默认生产模式。

## 2. 目标架构

```mermaid
flowchart TB
    Config[Python API / 可选 PLUMED 子集 DSL] --> Spec[CV/Bias Spec：版本化、单位、PBC、选原子]
    Spec --> A[OpenMM MD 进程]
    Spec --> B[Torch Sidecar 进程]
    subgraph MD[Process A：MD 的关键路径]
        A --> OM[OpenMM Context / Integrator]
        OM --> PF[PythonTorchForce]
        PF --> E[Live Torch CV + Bias + autograd VJP]
        E --> OM
        OM --> OBS[采样事件 / 有界观察缓冲区]
    end
    subgraph SC[Process B：异步算法与状态管理]
        B --> S[CV analysis / statistics / MetaD state]
        S --> TRAIN[mlcolvar / 模型训练 / 多 Walker]
        TRAIN --> STATE[构建待提交 bias/model 快照]
    end
    OBS --> ZMQ[ZeroMQ：step、事件、版本、状态消息]
    ZMQ --> S
    STATE --> ZMQ
    ZMQ --> COMMIT[参数合法边界提交]
    COMMIT --> E
    STATE -.-> JAX[JAX Adapter：以后加入]
```

**真正实现的分层**：

| 层 | 责任 | 是否依赖 Torch | JAX 迁移时 |
|---|---|---|---|
| `spec` | atom selection、拓扑、CV/Bias 定义、单位、PBC、算法参数 | 否 | 不改 |
| `semantics` | 数学契约、步号语义、状态转移规范、验证数据 | 否 | 不改 |
| `backends/torch` | `s(R)`、`V(s)`、梯度、运行中的 state buffers | 是 | 保留为正式后端 |
| `runtime/openmm_torch` | `PythonTorchForce` callback、OpenMM 参数适配、force group | 是 | 新增 runtime adapter |
| `sidecar` | 独立进程、事件消费、状态更新、多 walker | Torch 内核可插拔 | 不动协议；替换 worker backend |
| `transport` | ZeroMQ 消息和可选共享 GPU buffer | 否 | 不改 |
| `backends/jax` | 未来 `jit` / `grad` / state transformation | 否 | 新增实现 |

## 3. 数学 API：先定义契约，避免一次性绑死 Torch

对所有后端保持一致：

\[
\mathbf s = f(\mathbf R,\mathbf H;\phi),\qquad
U_b = V(\mathbf s,t;\theta_k),\qquad
\mathbf F_b = -\left(\frac{\partial\mathbf s}{\partial\mathbf R}\right)^T\nabla_{\mathbf s} V.
\]

`R` 用 **nm**，`H` 为按约定存放的盒矢量（nm），`U_b` 用 **kJ/mol**，`F_b` 用 **kJ/mol/nm**。固定并测试 CV 本身的单位、角度周期和正负号。

**Backend-neutral 的契约（概念接口；不是要求在 JAX 中使用 Python 类继承）：**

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

**约束**：

- Tensor 在**后端边界以内**可以是 PyTorch tensor、JAX Array；跨进程消息和持久化不泄漏 tensor 对象及自动微分图。
- JAX 版本以纯函数 + immutable state 为首选；Torch 版本也使用显式状态，而非把所有状态偷偷藏在可变 Python 全局变量里。
- force 使用 vector-Jacobian product（VJP）即可，不构造 `3N × d` 的完整 Jacobian。
- 需要的活跃 bias 快照尽量常驻 GPU；Sidecar 制备新参数后，MD 在约定边界安全切换。
- 对模型输入特征，保留对齐、归一化、周期映射、PBC、原子索引等完整 specification；不把 mlcolvar 对象直接视为通用算法协议。

## 4. Torch V1：将 `PythonTorchForce` 用到极致

### 4.1 推荐的最小计算形式

```python
# 示意代码：依赖预先构造的 torch_backend、模型和有版本的 bias 快照。
# 真实代码必须处理 PBC、参数提交、dtype/device 和异常路径。
import torch
from openmmtorch import PythonTorchForce


def compute(state, positions):
    box = read_box_as_torch(state, device=positions.device, dtype=positions.dtype)
    with torch.enable_grad():
        x = positions.detach().requires_grad_(True)
        cv = cv_graph_torch(x, box)
        energy = active_bias_torch(cv)  # scalar kJ/mol
        (grad,) = torch.autograd.grad(energy, x)
    return energy.detach(), (-grad).detach()  # kJ/mol/nm

force = PythonTorchForce(compute)
# 仅当 CV 实际需要 PBC 时设置：
force.setUsesPeriodicBoundaryConditions(True)
# 仅选取必要的原子；callback 接收的索引随之变为局部索引：
# force.setParticles(selected_global_atom_ids)
system.addForce(force)
```

**这段代码不是完整工作示例**：`read_box_as_torch`、`cv_graph_torch` 和 `active_bias_torch` 由项目实现。尤其 OpenMM State 的盒子数据与 OpenMM 的 force callback 不一定天然遵守我们希望的 stream/缓存策略，应通过 profile 确认，不做“每步零同步”承诺。

### 4.2 V1 优化规则（不写 CUDA 也可以做）

1. 一个 `PythonTorchForce` callback 内组合多个 CV 和 bias，避免大量小 callback。
2. 静态 atom selection / group mapping / reference structures 在初始化时构造；必要时 `setParticles` 缩小输入。
3. 用 Torch batch/reduction 计算多个同型 CV；避免 Python for-loop 产生大量 tiny kernels。
4. 保持模型、hill/grid、参考结构、必要的工作 buffer 驻留 GPU，减少每步 CPU↔GPU 移动。
5. 避免 `tensor.item()`、`print(tensor)`、热路径写日志、显式 `cuda.synchronize()`。
6. 对稳定形状试 `torch.compile`，与 eager 模式比较；不能假定 callback 整体可以被 graph capture。
7. 单独测试 `positions` 的实际 dtype/device 与 atom subset；不要把任何 CUDA 设备号写死。
8. 将 box/PBC、刚体对齐、导数奇点作为正确性问题先解决。

## 5. Sidecar：分离工作负载，而不是移除力的物理依赖

### 5.1 Sidecar 干什么

- 根据 MD 发布的低维 CV 样本、必要坐标快照、诊断量，更新 histogram、hills、bias grids、训练数据。
- 管理 multiple-walker 数据融合与去重。
- 训练 / 更新 ML-CV，生成标准化的 `model artifact + feature spec + version`。
- 做昂贵但**不需要本步即刻返回**的 CV 重算、批量轨迹分析、重加权前处理、事件过滤。
- 生成 **不可变的待提交版本**，并通知 MD `BIAS_READY` / `MODEL_READY`。
- 接受 checkpoint 请求，保存算法状态，协调严格模式下的重启。

### 5.2 哪些不能简单丢给 Sidecar

如果每步真实力取决于 `s(R_n)`，Sidecar 即使零拷贝读到 R_n，MD 仍然必须在需要这股力之前等它完成。**“两个进程”不是“同一步完全并行”。** 若希望 sidecar 专门做昂贵 ML-CV，可以：

- 在 Sidecar 训练重模型，但 MD 本地加载轻量、冻结的推理/force model；
- 用定义清楚的 `outer-step` / multiple-time-step 模式（OpenMM force groups 可做部分支持，须验证数值稳定性与方法定义）；
- 使用有理论及测试支持的延迟力方法，清楚声明结果不等同逐步同步 bias；
- 或使用 `remote-strict` 性能对照模式，接受等待。

### 5.3 两种一致性模式

**`strict`：默认、用于科学基准。** 例如 PACE=500 的 MetaD，采样步号及 hill 对下一步的生效时刻必须与参考方法一致；Sidecar 迟到时在需要的 commit 边界等待、回退本地更新，或明确报错。禁止偷偷继续用过时的 bias 并声称语义相同。

**`async-lagged`：可选实验方法。** MD 使用最后一个完整提交的 bias version 继续跑；迟到的 hill/grid/模型被记录为 `produced_at_step` 与 `activated_at_step`。这与严格同步 MetaD 的动力学历史不同，必须单独做采样分布、FES 和 reweighting 验证。

### 5.4 容错与背压

`sample` 与 `critical-event` 分成不同队列。普通分析快照可以按配置跳过旧消息；**已接受的 hill deposition、ABF 必需统计或协议控制事件不能无提示丢失**。Sidecar 崩溃时：

- 静态 restraint：MD 可按已经提交的状态继续（前提是方法允许）。
- strict 的自适应 bias：在所需更新处暂停或明确终止，并且 checkpoint 可恢复。
- async-lagged：可继续使用固定的最后版本，同时产生告警和完整记录。

## 6. ZeroMQ + CUDA IPC：必须分成控制面和数据面

### 6.1 V1 先用 ZeroMQ 传小消息

优先本机 `ipc://` endpoint；多节点再使用受控 `tcp://`。传以下字段：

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

**必要协议**：消息版本、`run_id`、walker、step、序号、算法版本、`READY/ACK/ERROR`、配置哈希、重启去重策略、模型/偏置 hash。新 bias 提交采用 `PREPARED → COMMITTED` 语义，不能边写 GPU buffer 边计算力。

**推荐连接模式**：MD→Sidecar 的可靠事件用 DEALER/ROUTER 或 PUSH/PULL + ACK 设计；非关键监控可 PUB/SUB。不要仅用 PUB/SUB 承担不能丢失的 deposition 事件。消息在 IPC 队列里也不自动提供“端到端处理一次”的保证，持久化 / 幂等由协议实现。[6]

### 6.2 CUDA IPC 不是 V1 的前置条件

当确实要频繁跨进程共享**大块坐标 / feature buffer**，再把 data plane 换成：

```text
MD allocates/exportable GPU buffer
  → CUDA IPC/VMM handle + offset/shape/dtype + producer event
  → ZeroMQ sends metadata only
  → Sidecar maps buffer and waits for event
  → Sidecar reads immutable snapshot
  → consumer completion event/ACK
  → MD safely reuses slot
```

严格注意：OpenMM 的内部 positions buffer **不保证**能直接作为任意 CUDA IPC 可导出的 allocation；第一版应使用自己分配并受控生命周期的 staging device buffers，需要 GPU 上 D2D copy 时就诚实记录其耗时。至少需要双/三缓冲，禁止 MD 覆写未消费的快照。[4]

Torch V1 可以实验 `torch.multiprocessing` 共享 CUDA tensor：要求兼容的进程启动方法（`spawn`/`forkserver`），且 producer 生命周期必须覆盖 consumer 持有的 tensor 生命周期。[5]

**未来 JAX 不要被 Torch 共享机制锁住**。普通 `DLPack` 支持在兼容的运行时/设备上交换数组，不会自动把独立进程中的任意 GPU 内存变成可访问；真正跨进程仍需 CUDA IPC/VMM、映射和同步适配。JAX 从外部 DLPack buffer 创建只读语义的 Array 后，**外部同时就地改写 buffer 可能导致未定义行为**，所以要用不可变快照和明确生命周期。[7]

因此初期尽量只从 MD 向 Sidecar 发送小的 CV 值和增量状态；不先造一个昂贵的 GPU IPC 通信库。

## 7. 功能路线：Torch 实现优先，PLUMED 语义逐步覆盖

| 级别 | CV | Bias / 方法 | 先实现什么 |
|---|---|---|---|
| P0 | DISTANCE、ANGLE、TORSION、COM、基本组合 | harmonic restraint、walls、umbrella | **第一个可运行版** |
| P1 | 多距离、coordination、contacts、周期化 torsion | MetaD、WT-MetaD（先 1D，再 2D） | GPU Torch 组合 + Sidecar hill/grid 状态 |
| P2 | RMSD、path CV、orientation、投影 CV | 多 walker MetaD、基础 bias grid | 实用分析与增强采样 |
| P3 | mlcolvar、ML-CV/autoencoder、committor/神经 CV | 可版本化模型更新、ML-assisted sampling | 训练与推理分离 |
| 后续 | 高维复杂 CV | ABF/eABF、OPES/VES | 单独立项，先明确物理统计要求 |

**为什么 ABF / OPES 不放到 P0？** 它们的状态、统计与 estimators 不只是给一个任意可微 CV 加 scalar bias；须验证所需的瞬时力、历史更新、约束/PBC 等额外信息，不能用一个 `V(s)` 玩具实现冒充完整算法。

**兼容策略**：使用 Python/YAML API 为第一优先级，PLUMED 输入子集 parser 放在 P1 后期。与 PLUMED 对比相同 CV/Bias 的语义即可，不需要第一天支持完整 `plumed.dat`。[2]

## 8. mlcolvar 与 PySAGES 的具体分工

**mlcolvar = Torch 侧的 ML-CV 模型生态**：训练好的模型作为 `cv_graph` 节点；输入 feature spec 包含训练与推理相同的 normalization、PBC、模型 hash；模型 forward 与 autograd VJP 用于 MD 本地实时力计算。Sidecar 可以负责训练，参数更新按 model version 安全提交。[3]

**PySAGES = 增强采样方法设计和 JAX 后端的参考**：借鉴其 CV 微分、sampling method 的 `initialize/update` 结构、bias state transformation、OpenMM 适配经验。但不直接套用其完整运行时，也不假定其所有方法都可在我们的 Sidecar 模式下保持原样的严格时序。[8]

**PLUMED = 算法结果和输入语义的 oracle**：同一 topology / coordinate / PBC / CV 定义下对照 CV value、bias、力、hill 时间序列、restart 和 ensemble 统计。不得只对比 final FES 而忽略 force 的局部正确性。[2]

## 9. Repo 结构：模块边界专门为替换 JAX 做准备

```text
openmm-enhanced-sampling/
├── README.md
├── pyproject.toml
├── configs/
│   ├── ala2_umbrella.yaml
│   └── ala2_wtmetad.yaml
├── src/om_sampling/
│   ├── spec/                 # CVSpec、BiasSpec、units、topology、serializer
│   ├── cv/                   # CV definitions、selection、reference semantics
│   ├── bias/                 # bias definitions、history/state contracts
│   ├── backends/
│   │   ├── torch/            # Torch tensor math + autograd + mlcolvar
│   │   └── jax/              # placeholder: future implementation only
│   ├── runtime/
│   │   ├── openmm_torch.py   # PythonTorchForce + state commit boundary
│   │   └── openmm_jax.py     # placeholder: no speculative dependency
│   ├── sidecar/
│   │   ├── worker.py
│   │   ├── methods/          # MetaD/histogram/training/multiple walkers
│   │   └── state_store.py
│   ├── transport/
│   │   ├── protocol.py
│   │   ├── zmq.py
│   │   └── cuda_ipc.py      # optional; not part of MVP
│   └── diagnostics/
├── tests/
│   ├── reference_cv/
│   ├── finite_difference/
│   ├── bias_timeline/
│   ├── restart/
│   ├── protocol/
│   └── torch_backend/
├── benchmarks/
│   ├── micro/
│   ├── end_to_end/
│   └── nsight/
├── examples/
│   ├── harmonic_distance/
│   ├── ala2_phi_psi/
│   ├── wtmetad_single_walker/
│   ├── sidecar_restart/
│   └── mlcolvar_cv/
└── docs/
    ├── design.md
    ├── physics_contract.md
    ├── protocol.md
    ├── compatibility.md
    └── benchmark_method.md
```

不要在 repo 内为未来 JAX 写一大堆空实现；只保留 interface definition、可读的技术契约、backend-independent golden tests 和最小 placeholder。

## 10. 分阶段开发计划与验收

### Phase 0 — 确认真实环境，建立性能账本

- [ ] 固定 OpenMM / openmm-torch / Torch / CUDA / Python 版本，记录单卡模型与 precision mode。
- [ ] 跑 `OpenMM-only` 基线，在相同 topology、dt、PME、约束、温压设定下测 ns/day。
- [ ] 跑 `PythonTorchForce`：零 bias、harmonic distance、torsion 三个实例，确认 callback、device、dtype、单位、force。
- [ ] 同一个简单 restraint 用 OpenMM `Custom*Force` 和 PLUMED 作为基准。
- [ ] Nsight Systems 看 callback、launch、D2D/CPU、同步，不预先承诺加速比。

**完成判据**：能给出同体系 `T_base` / `T_torch` / `T_native` / `T_plumed` 的可重现实测值；Torch force 与参考精确对齐。

### Phase 1 — Torch CV/Bias 能用（最高优先级）

- [ ] Python/YAML 定义 CV 与 bias，统一 atom selection / PBC / units。
- [ ] Distance、angle、torsion、COM、arithmetic，集中在一个可微 Torch graph。
- [ ] Harmonic、walls、umbrella、可随时间调参的 restraint。
- [ ] 基于 `PythonTorchForce` 的 live evaluator 返回 energy 和 forces。
- [ ] 有限差分检查、PBC/盒矢量检查、重启与 versioned state。

**完成判据**：用户可以无需写 PyTorch callback，声明 2D φ/ψ 或 distance CV 并在 OpenMM 中执行有物理正确性测试的 umbrella sampling。

### Phase 2 — Sidecar + ZeroMQ 基础闭环（不要跳过）

- [ ] 启动独立 Python/Torch Sidecar；MD 仍能独立积分。
- [ ] 开始只传 `(step, simulation_time, CV, bias_version)` 这类小消息。
- [ ] Sidecar 计算样本统计、写 checkpoint、构造一个版本化静态/时间调度 bias 更新。
- [ ] MD 有安全提交边界；消息有序号、ACK、去重、超时与重连。
- [ ] 验证 Sidecar 很慢/暂停/崩溃时，严格模式与异步模式行为符合契约。

**完成判据**：Sidecar 是真正的另一个进程；它运行时长和独立 GC/日志不会无故阻塞 MD 每步，只有有定义的参数依赖点才同步。

### Phase 3 — WT-MetaD + 多 walker

- [ ] Torch 上实现 1D/2D MetaD 和 WT-MetaD，明确 hill deposit 时序。
- [ ] Sidecar 持有/归并 hills，并更新 GPU 侧需要的 hill/grid 快照。
- [ ] 单 walker `strict` 与 PLUMED 的 hill history / bias force 对比。
- [ ] 多 walker `strict` 一致性与 `async-lagged` 版本记录；replay 测试。
- [ ] 模拟 Sidecar 迟到、消息乱序、缓冲溢出、重启恢复。

**完成判据**：能够从 checkpoint 恢复后得到同一逻辑的 bias 历史；不能因网络波动而静默丢 hill。

### Phase 4 — 更复杂 CV / mlcolvar / 性能优化

- [ ] Torch coordination、contact map、RMSD/path CV 等。
- [ ] Sidecar 利用 mlcolvar 做 ML-CV 训练；实时模型快照由 MD 本地进行推理与求力。
- [ ] 比较 eager vs `torch.compile`、CV batch、减少调用次数、减少数据分配。
- [ ] 如确实有频繁大数据跨进程传输，才做 CUDA IPC staging buffer 原型。
- [ ] 若 Torch 调度/反向图仍是瓶颈，再选热点尝试 Triton/CUDA/自定义 autograd；**不是强制里程碑**。

**完成判据**：不牺牲正确性的前提下，在真实复杂 CV 系统得到可复现的总吞吐提升或显著的可用性提升。

### Phase 5 — JAX Adapter（等待接口可用；不影响前四阶段）

- [ ] 确认计划使用的 OpenMM↔JAX bridge 在目标 OpenMM/CUDA/JAX 版本上真正支持实时 energy+force 通道。
- [ ] `backends/jax` 复用同一 `CVSpec`、`BiasSpec` 和版本化 bias checkpoint。
- [ ] 不依赖 Torch IPC object；通过可替换的 transport adapter / 数据加载重构共享缓冲区。
- [ ] 对相同 snapshot 比较 `torch` 与 `jax` 的 CV、bias energy、VJP forces。
- [ ] 对 static umbrella、MetaD timeline、restart 和 ns/day 重新验证。

**完成判据**：同一 config、同一算法协议可以指定 `backend=torch` 或 `backend=jax`（在各自受支持的 runtime 上运行）。不要求两者 trajectory 逐步 bitwise identical。

## 11. 科学验证矩阵（任何后端必须通过）

| 范畴 | 测什么 | 重点 |
|---|---|---|
| CV value | 与 PLUMED / 解析结果对比 | nm/rad、PBC、selection、最小镜像、branch cuts |
| CV gradients | autograd vs 有限差分 | torsion 近奇点、RMSD 简并、periodic transforms |
| Forces | `F = -∇U` | GPU precision 与差分步长；虚功测试 |
| Bias state | event step + `bias_version_used` | hill 添加在本步还是下一步要明确 |
| Ensembles | static umbrella / WT-MetaD 的采样统计 | 考虑相关时间与统计误差，不要求逐帧相同 |
| Restart | 全状态 checkpoint 与 replay | MD integrator/random seeds、pending update、hill/model 版本 |
| Device | 目标 GPU + dtype | 1080Ti、3090、4090 在兼容环境下分开记录；不强行同一精度 |
| Runtime | missing/stale worker | 超时、重复、丢包、reorder、状态冲突、backpressure |
| JAX migration | 跨后端 golden vectors | 精度容忍度一致；不可把差异隐藏在 silent fallback |

有 NPT/barostat 的系统需独立测试 box/pressure/virial 语义；在验证之前只能声称支持经测试的系综组合。

## 12. 性能评估的客观指标

为同一个体系测：

1. OpenMM-only
2. OpenMM + 原生 Custom Force（适用时）
3. OpenMM + PLUMED
4. OpenMM + Torch, no-sidecar
5. OpenMM + Torch + Sidecar
6. （以后）OpenMM + JAX

核心统计：**ns/day、ms/step、CV+bias overhead、GPU timeline、kernel launches、同步点、PCIe 传输、callback CPU 时间、VRAM peak、Sidecar 处理队列长度、旧 bias version 延迟。**

**关于 GPU 很难算满**：低 SM utilization 可以是 CPU dispatch、同步、短 kernel、SM 并发限制，也可能是单卡资源在小体系时无法被充分利用；应看时间线，而不是光看 GPU utilization 百分比。

只有证明 CPU round-trip 或 Python dispatch 确实支配耗时，才值得优先优化对应路径。Sidecar 的独立进程可以避免部分 CPU 工作干扰关键路径，**但如果同 GPU 同时训练大型网络，也会与 MD 竞争显存带宽和算力**。实测性能恶化时允许配置 `sidecar_device=cpu` 或第二张 GPU。

## 13. 交付顺序：最小成功路线

```text
1) OpenMM + PythonTorchForce + torsion/umbrella
        ↓
2) CV/Bias Torch library（可复用、可测试、无 IPC 耦合）
        ↓
3) ZeroMQ Sidecar：只传 CV 样本与版本化更新
        ↓
4) strict WT-MetaD，PLUMED 对照 + restart
        ↓
5) coordination / RMSD / mlcolvar / multiple walkers
        ↓
6) profiling：必要时 torch.compile / CUDA IPC / native kernel
        ↓
7) 当可用时接 JAX backend，不改用户层算法和通信协议
```

**V1 发布门槛：** `Torch CV/Bias` + `PythonTorchForce` + `basic Sidecar` + `strict umbrella` + `strict single-walker WT-MetaD` + `checkpoint/restart` + `科学与性能基准`。

### 首先明确不做

- 不等待 JAX 完善才开始开发；不预先开发依赖不存在/未验证的 JAX force bridge。
- 不复制 PLUMED 所有 action，也不把完整 PLUMED parser 当成 V1 前置条件。
- 不为最简单的几何 CV 自研一套 CUDA OpenMM plugin。
- 不在 ZeroMQ 中发送每步的完整 GPU 坐标、force，假装这能加速积分。
- 不把 `torch.multiprocessing` 共享 CUDA tensor 直接当成未来 JAX 的通用跨进程协议。
- 不把 Sidecar 的 async-lagged 更新冒充严格同步 Metadynamics。
- 不为了 GPU 利用率而损害端到端 ns/day 或抽样正确性。

## 14. 尚需通过小实验确定的工程细节（不能想当然）

- 在具体 OpenMM/CUDA/openmm-torch 版本下，`PythonTorchForce` 是否与预期的 streams、`torch.compile` 和 force groups 配合；不同平台/精度使用哪些 tensor dtype。
- 盒矢量构造是否引入每步 CPU→GPU 小数据更新；可以缓存哪些东西，barostat 更新时如何失效。
- `torch.multiprocessing` 共享 CUDA tensor 的对象生命周期、producer/consumer shutdown 以及 Sidecar crash recovery。
- hill/grid 参数切换是否能稳定在指定 MD step 生效；若需要 host callbacks 参与，strict 模式究竟要多少开销。
- 不同系统规模、CV 密度和同卡 Sidecar GPU 负载下是否真的产生加速；什么时候另配 GPU 更合理。
- JAX 的接入路径以实际能完成 `positions → CV → energy/forces → OpenMM integration` 的公开、可维护接口为验收条件；**不能因为 JAX 有 DLPack 就当作 OpenMM-JAX force bridge 已经完成**。

## 15. 参考资料（优先官方源码 / 文档）

1. OpenMM-Torch 官方仓库，`PythonTorchForce`、`setParticles`、PBC、全局参数：<https://github.com/openmm/openmm-torch>
2. OpenMM-PLUMED 官方仓库及接口：<https://github.com/openmm/openmm-plumed>；PLUMED 用户手册：<https://www.plumed.org/doc>
3. mlcolvar 官方文档、PyTorch ML-CV：<https://mlcolvar.readthedocs.io/en/release-2.0/>；源码：<https://github.com/luigibonati/mlcolvar>
4. NVIDIA CUDA inter-process communication：<https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/inter-process-communication.html>
5. PyTorch `torch.multiprocessing` / CUDA tensor sharing：<https://docs.pytorch.org/docs/stable/multiprocessing>
6. ZeroMQ Guide，通信模式与 socket 语义：<https://zguide.zeromq.org/docs/chapter2/>
7. JAX `from_dlpack`、共享内存与外部写入限制：<https://docs.jax.dev/en/latest/_autosummary/jax.dlpack.from_dlpack.html>
8. PySAGES 官方仓库：<https://github.com/SSAGESLabs/PySAGES>；方法与 JAX state：<https://pysages.readthedocs.io/en/latest/module-pysages-methods.html>
9. OpenMM `CustomCVForce` 参考：<https://docs.openmm.org/latest/api-python/generated/openmm.openmm.CustomCVForce.html>

---

## 最终决策

**现在立即做 Torch；把 `PythonTorchForce` 当作可靠的首版力接口。**

**Sidecar 从第一天就作为正式架构的一部分设计，但只把可以脱离积分关键路径的任务异步化；实时 bias force 留在 OpenMM 进程。**

**JAX 是未来的计算后端，不是当前开发依赖。** 等桥接方式经过真实验证，替换 backend/runtime adapter，而不是重写 CV 定义、bias 协议、消息管理、checkpoint 或科学测试。

**CUDA/Triton 重写只针对 profile 已经证实的热点。** 目标是更高 end-to-end MD 吞吐与更好的增强采样开发体验，而不是重造另一个完整 PLUMED。
