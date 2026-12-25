# Spilopelia（珠颈斑鸠）

<p align="left">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

面向 **OpenMM** 的 GPU 原生增强采样运行时，将集体变量（CV）与偏置力计算**留在 GPU 内部**。在高端 GPU 上，无偏 MD 积分本身已经极快，传统在 CPU 端计算 CV 和偏置力（如主机端插件）的做法会成为主要瓶颈。Spilopelia 将 CV 与偏置评估移入 OpenMM 模拟循环内部，并提供两条可互换的力后端：

- **PyTorch / TorchForce 后端**（可微数值参考与默认路径）；
- **原生 CUDA 后端**——C-ABI 模块 `ost_geom_bias`（当前版本 **`0.8.30`**），通过 `MOLINKForce` 在 OpenMM CUDA 上下文内直接执行，支持可选异步旁路流重叠（`run.molink_async`）。

两条后端共用同一套采样运行层、偏置更新时序与联合 checkpoint/恢复合同。独立的 ZeroMQ **Sidecar** 进程负责历史依赖偏置更新、统计量与多 walker 协调，其状态与 OpenMM 状态一同写入联合 checkpoint，保证精确续跑。PLUMED 仅作为独立的数值与性能对照基准，生产运行不依赖它。

*Spilopelia* 是珠颈斑鸠属的拉丁学名——与鸽子（PLUMED）同科，但飞得更快。Python 包名为 `om_sampling`（`src/om_sampling/`）。

> 📄 **技术报告**：[`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md)（2026-12-06，`ost_geom_bias` 0.8.22 实测结果）。

---

## 已实现能力

### 偏置与增强采样方法（双后端共用运行层）

| 方法 | 说明 |
|---|---|
| **静态偏置** | 网格插值表、谐振子约束、上下墙（upper/lower wall）、恒力 `linear`、平底约束 `flat_bottom`、漏斗约束 `funnel`、外部网格 `external`（后三种只有 TorchForce 路径） |
| **Well-Tempered MetaD** | 周期与非周期查表偏置，沉积生效时序与 PLUMED 对齐 |
| **OPES_METAD** | 固定核宽，支持单 walker 与多 walker（`WALKERS_MPI` 语义）、分块增量缓存表；原生端支持 GPU 建表与二维双三次样条拟合（`0.8.22`） |
| **Composite 组合偏置** | 多个独立查表偏置分量（OPES / MetaD）组合，支持分量定时冻结与多 walker |
| **eABF + CZAR** | 一维与二维子采样扩展系综 ABF 及 CZAR 自由能估计器 |
| **Restrained String** | 每个 walker 对应一个路径点，共用单一 Sidecar |
| **多 walker** | 单传输通道共享 Sidecar，支持不同 walker 使用独立初始结构与 GPU 分配 |
| **PBMetaD** | $N$ 张一维表，原生 MOLINK 端内置 log-sum-exp 组合器 |
| **OPES_METAD_EXPLORE、VES、OPES_EXPANDED** | 第一版（单 walker；OPES_EXPANDED 支持伞线 ECV），已完成确定性状态/力/恢复验收 |
| **低秩 OPES**（`lowrank_opes`） | 第一版：局部坐标架低秩 OPES 密度，由 Sidecar 流式 EM 拟合；TorchForce 路径与 MOLINK 原生路径（模块 0.8.23 起）均可用，另有可选的子空间模式（0.8.24） |
| **无网格 OPES**（`opes_kernels`） | 1–8 维核求和 OPES，可选对最多 64 个 CV 做线性投影，角度用 von Mises 核；单 walker，只有原生路径（模块 0.8.25 起；4 维以上 0.8.26，角度 0.8.27） |
| **ABMD、EDS、MaxEnt** | 棘轮偏置；自适应线性偏置；拉格朗日乘子约束。都由 Sidecar 更新 |

### 运行器（`python -m om_sampling.runtime.<名字>`，单进程，可续跑）

| 名字 | 说明 |
|---|---|
| `reus`、`remd`、`rest2`、`hrex` | 副本交换：伞形窗口、温度、溶质回火、任意一组 OpenMM 全局参数 |
| `st`、`anneal` | 模拟回火、模拟退火 |
| `adcg` | 副本互斥（−α kT ln det M），其中一路始终无偏；强度交换不花物理能量 |
| `we` | 加权系综：分箱、分裂 / 合并、稳态通量、walker 谱系 |
| `tps`、`aimless`、`committor`、`ffs` | 路径采样、委托概率、前向通量采样 |
| `smd`、`until` | 拉伸 MD（正反双向）、跑到指定状态为止 |
| `gamd`、`alchemy` | 高斯加速 MD、炼金去耦 |
| `build`、`prep`、`check`、`energy_decomp` | 建体系、预平衡、开跑前检查、能量分解 |

`run.mts_slow_every: k`：CV / 偏置力每步算一次，体系的力算 k 次；`run.mts_integrator: middle` 用 LangevinMiddle 的写法。

### 离线分析（`python -m om_sampling.analysis.<名字>`）

- **自由能**：`opes_dg`、`umbrella`（MBAR / WHAM）、`metad_reweight`、`sum_hills`、`remd`、`hrex`、`gamd`、`smd_work`、`funnel_dg`、`boresch`、`fes_compare`、`blocks`
- **动力学**：`transitions`、`kinetics`、`imetad`、`msm`、`we`
- **找 CV**：`make_features`、`tica`（含 PCA）、`cart_pca`、`events`（读数里的罕见事件及其方向）、`subspace_export`、`make_path`、`lmax`
- **结构与轨迹**：`driver`（事后算 CV）、`cluster`、`structure`、`hbonds`、`density`、`contact_freq`、`select_frames`
- **核查**：`update_ledger`（每次偏置更新用了哪些样本）、`path_trace`、`rex_mixing`

全部命令行工具：`python -m om_sampling`。每项的细节和日期见英文版 [`README.md`](README.md)。

偏置表以 OpenMM `Continuous*` 样条表下发（`0.8.22` 中二维非周期 OPES 可直接由原生模块在 GPU 上按 kernel 构建并拟合样条）。联合 checkpoint 默认在后台线程异步写盘，表与 kernel 等数值数组采用 `.npz` 二进制存储。续跑身份校验使用 `run_id`、序列号与单调版本号（不使用内容哈希）。

### 原生 CUDA CV 家族（`ost_geom_bias`）

- **基础几何与组坐标**：`distance`、`angle`、`torsion`、`position`、组质心/中心 `COM` / `CENTER`（链式最小镜像重构）
- **派生与组合**：嵌套 `COMBINE`、`trig`（带偏置角的 $\cos/\sin$ 周期嵌入）、`cvpath`（CV 空间路径）
- **成对与接触**：`coordination`、`contacts`、`drmsd`（成对距离 RMSD）
- **参考结构与路径**：`RMSD`（`OPTIMAL` / `SIMPLE`，支持不同对齐/位移权重）、`ALPHARMSD` / `ANTIBETARMSD`（`DRMSD`、`OPTIMAL`、`SIMPLE`）、`gyrate`、`PATHMSD`（共享参考帧 MSD 的 $s$ 与 $z$）
- **溶剂与局域序参量**：`hydration`（可选 OpenMM 邻居表模式）、Steinhardt 序参量 `q4` / `q6` / `local_q4` / `local_q6`（单次成对定点原子力归约）
- **扭转角求和**：`alphabeta`、`dihcor`（2026-12-22）
- **模块 0.8.29 起**（默认构建已包含）：`displacement`、`axis_projection`、`vector_angle`、`plane_distance`、`native_q`、`dhenergy`

### 只有 TorchForce 路径的 CV

`model`（冻结的 TorchScript 模型）、`custom`（表达式）、`dipole`、`puckering`、`gyration_shape`、`plane_angle`、`point_distance`、`min_distance`、`contactmap_dist`、`hbond_count`、`cylinder_count`、`bridge`、`bridge2`、`cavity_volume`、`pocket_water`、`graph_heat_trace`、`pca_projection`、`cell`；`graph_fiedler`、`piv` 只作读数。原子组可写成 `"sel:resname=HOH name=O"`。

### 执行架构特性

共享 pair / MSD / group 原语、固定顺序确定性力归约、PATHMSD 帧复用、OpenMM 邻居对接口（hydration 与 Steinhardt 列表模式）、单作业单 `MOLINKForce` 合并与跨 CV pair 去重/执行计划报告（CVGraph 第一版）、模块内分支流，以及可选异步 `MOLINKForce` 并行重叠（`run.molink_async`）。

---

## 代表性性能（CUDA mixed，NVIDIA RTX 5090）

| 体系与工作负载 | 实测结果 | 测量口径与范围 |
|---|---|---|
| **DHFR**（2.36 万原子），二维 $\phi/\psi$ WT-MetaD | **1,098 vs 579 ns/day**（`openmm-plumed` 8 线程）；循环吞吐 **1.90×** | 含 Sidecar、换表与后台 checkpoint 的完整 `Job` 中位数 840 ns/day |
| **DHFR**，PATHMSD（5 / 20 参考帧） | 附加开销 **+0.043–0.083 ms/步**；比最快实测 PLUMED 低 **2.6–3.8×** | 静态偏置，10 轮配对测量 |
| **DHFR**，水合 Hydration（$W=7023, L=256$） | 全对 `+0.142` → 邻居表 `+0.058` ms/步（整步约 1.42×） | 邻居表默认关闭（$L=25$ 小组更慢） |
| **SERT**（11.15 万原子），水合 CV 上的二维 OPES_METAD（3.38 万个水氧） | **254 vs 135 ns/day**（`TorchForce`）与 **1.8 ns/day**（`openmm-plumed` 16 线程）——**141×** | 配置级比值：原生用邻居表筛选，`openmm-plumed` 用矩阵 action 重建水合；无偏 MD 335 ns/day；2 × 50 ns 轨迹（$\Delta F$ 未收敛） |
| **PTP1B**（4.86 万原子），C1–C5 复杂度阶梯（2–29 个 CV） | MOLINK **0.226–0.315** vs PLUMED **0.404–0.768**（C1–C4）与 TorchForce **0.648–1.409** ms/步 | 无偏 OpenMM 0.209 ms/步；模块 `0.8.15` 三轮中位数（`0.8.19` + 异步 C5 profiled：0.199 ms/步） |
| **PTP1B**，完整自适应 OPES 作业（55k 步） | C3 + OPES：**243.0 vs 708 µs/步（2.92×）**；composite：**272.8 vs 473 µs/步（1.73×）** | `run.molink_async`，模块 `0.8.19`，3 轮交替对比 `openmm-plumed`（1 线程） |
| **PTP1B**，G2（`drx + f`）二维 OPES（从头跑 200k 步） | **225 vs 475 µs/步（2.11×）** vs `openmm-plumed`（1 线程） | `run.molink_async`，模块 `0.8.22`，2 轮交替同场测速（仅从头跑状态） |
| **PTP1B**，G2（`drx + f`）50 ns 成熟偏置态（1.16 万 kernel） | **~357 → ~228 µs/步**；联合 checkpoint **238 → 4.7 ms** | `0.8.20` → `0.8.22`（GPU 建表 + GPU 样条 + 二进制 checkpoint）；无偏 OpenMM ~206–209 µs/步 |

> 所有性能数字均绑定对应的显卡、构建版本与测试协议。当前 SERT 与 PTP1B 轨迹均不主张平衡自由能 $\Delta G$ 收敛。

倍率取决于比的是什么。对 5 万原子蛋白上的轻 CV（PTP1B G2），无偏 OpenMM 本身就要 207 µs/步，相对 CPU 端后端的上限只有约 2.3×；对水合这类重 CV，差距由 CV 本身决定，不受 MD 地板限制。各杠杆的上限与拆账见 [`docs/ACCELERATION_ROADMAP_2026-12-06.md`](docs/ACCELERATION_ROADMAP_2026-12-06.md)。

---

## 快速开始

目前从源码直接运行。参考环境：Python 3.12、OpenMM 8.5.2、`openmm-torch` 1.5.1（TorchForce 路径）、PyTorch（CUDA）及 PyZMQ。无论哪条后端，每次运行都需要把 `molink` 运行层加入 `PYTHONPATH`（没有回退）；编译原生 CUDA 模块还需指定 molink SDK（`MOLINK_SDK_INCLUDE`）。

```bash
# 快速 CPU 协议测试（无需 GPU、无需导入 PyTorch）
export PYTHONPATH=src:/path/to/molink
python -m pytest tests/protocol -p no:cacheprovider
```

在已激活的 OpenMM conda 环境中编译原生 CUDA 模块（`ost_geom_bias`）：

```bash
export MOLINK_SDK_INCLUDE=/path/to/molink/sdk/include
bash src/om_sampling/backends/molink/build.sh
```

高层入口为 `om_sampling.runtime.api.Job`，统一管理配置校验、续跑身份记录（`identity.json`、`run.json`）与联合 checkpoint。最小作业——对一个距离加谐振子约束，由 Python 字典构建、在 CPU 上运行：

```python
import openmm as mm
from om_sampling.runtime.api import Job
from om_sampling.spec import config_from_dict

cfg = config_from_dict({
    "cvs": [{"name": "d", "kind": "distance", "atoms": [0, 1], "pbc": False}],
    "biases": [{"name": "us", "kind": "harmonic", "cvs": ["d"], "kappa": 100, "at": 0.4}],
    "run": {"steps": 100, "segment_steps": 10, "checkpoint_every": 2, "platform": "Reference",
            "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.001, "seed": 31415},
})
system = mm.System()
system.addParticle(0)          # 固定锚点
system.addParticle(1)
conf = mm.CustomExternalForce("20*(x*x+y*y+z*z)")
conf.addParticle(1, [])
system.addForce(conf)

Job.from_config(cfg, system=system, positions=[[0, 0, 0], [.4, 0, 0]], outdir="runs/us", run_id="us").run()
```

用 `PYTHONPATH=src:/path/to/molink python your_script.py` 运行。重复同一命令会从最新 checkpoint 续跑；调大 `steps` 可在已完成的运行上延长。同一份配置也可写成 YAML，从命令行启动：

```bash
PYTHONPATH=src:/path/to/molink:examples/user_system python -m om_sampling.runtime.api \
    examples/user_system/user_system.yaml --outdir runs/user_system --steps 100
```

可运行示例：

| 示例 | 内容 |
|---|---|
| [`harmonic_distance`](examples/harmonic_distance/run.py) | 由 Python 字典构建 `Job`；checkpoint 续跑 |
| [`user_system`](examples/user_system/) | 通过配置加载器接入自己的 `System`；YAML + 命令行 |
| [`sidecar_restart`](examples/sidecar_restart/run.py) | Sidecar 驱动的约束中心变化；MD 与 Sidecar 状态一同恢复 |
| [`ala2_phi_psi`](examples/ala2_phi_psi/umbrella.py) | 伞形窗口，每个窗口一个独立 `Job` |
| [`wtmetad_single_walker`](examples/wtmetad_single_walker/wtmetad.py) | 丙氨酸二肽 well-tempered MetaD；`--walkers K` 为多 walker 共享一个 Sidecar |
| [`analytic_models`](examples/analytic_models/run.py) | 用于方法验证的解析势能面 |

示例 YAML 配置见 [`configs/`](configs/)。单位为 nm、kJ/mol、kJ/mol/nm。

测试分组与运行入口：`tests/run_matrix.sh {cpu|plumed|gpu|crash|all}`（分组说明见 [`docs/VALIDATION.md`](docs/VALIDATION.md)）。

---

## 文档索引

| 主题 | 文档 |
|---|---|
| 技术报告（实测结果，模块 0.8.22） | [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) |
| Spilopelia 2.0 总体架构与实施计划 | [`docs/SPILOPELIA_2.0_PLAN_2026-12-06.md`](docs/SPILOPELIA_2.0_PLAN_2026-12-06.md) |
| 整体加速路线：各杠杆的上限与顺序 | [`docs/ACCELERATION_ROADMAP_2026-12-06.md`](docs/ACCELERATION_ROADMAP_2026-12-06.md) |
| 交付顺序（预印本 → v1.1 → v2.0 → v3.0） | [`docs/ROADMAP_v2_2026-11-29.md`](docs/ROADMAP_v2_2026-11-29.md) |
| 总体架构与设计基准（v0.3） | [`OpenMM_ES_Plan_v0.3.md`](OpenMM_ES_Plan_v0.3.md) |
| 物理合同（CV/偏置语义、生效时序、多 walker） | [`docs/physics_contract.md`](docs/physics_contract.md) |
| MD ↔ Sidecar 通信协议（`esc.v2`） | [`docs/protocol.md`](docs/protocol.md) |
| RMSD 与 PATHMSD 规范 | [`docs/rmsd_path.md`](docs/rmsd_path.md) |
| 验证矩阵与测试分组 | [`docs/VALIDATION.md`](docs/VALIDATION.md) |
| GPU CV Atlas（194 类候选 CV、12 类 GPU 原语） | [`spilopelia_GPU_CV_Atlas_2026-11-10.md`](spilopelia_GPU_CV_Atlas_2026-11-10.md) |

---

## 路线图：迈向 Spilopelia 2.0

除标注"已完成"或"已开始"的条目外，本节全部是**规划，尚未实现**。完整设计、验收标准与 Go/No-Go 门控见 [`docs/SPILOPELIA_2.0_PLAN_2026-12-06.md`](docs/SPILOPELIA_2.0_PLAN_2026-12-06.md)。

在主展示负载 PTP1B G2 上，原生路径为 225 µs/步，无偏 OpenMM 为 207 µs/步。剩余 18 µs/步决定了轻 CV 的单步开销最多再挤约 1.08×，所以 2.0 不再围绕它优化，转向五大支柱：

| 支柱 | 目标 |
|---|---|
| **1. 引擎吞吐** | 一键 4 fs 氢质量重分配（估算 ×2 ns/day；已完成：`run.hydrogen_mass_amu`）；自动多时间步长，仅服务重 CV |
| **2. Grid-Free 高维 GPU-OPES** | 在 GPU 上直接对 OPES kernel 求值，1 维到 8 维以上、周期与非周期混合，不再重建 1D/2D 样条表（已开始：`lowrank_opes` 两条力路径均可用；模块 0.8.27 支持最高 8 维的核求和 OPES，角度也可以，已是默认） |
| **3. 零重启自适应加权系综（AWE）** | 通过常驻 worker 与 Sidecar 在内存中克隆 walker 状态（`TRANSPLANT_STATE`，目标 < 5 ms），用于稀有事件速率 |
| **4. 闭环慢变量发现** | 原生高维物理特征 → 在线 TICA 或冻结的 DeepTICA 模型 → 热切换偏置，全部在单个 `Job` 内完成 |
| **5. 跨节点弹性 Sidecar 算力池** | 不同型号 GPU 通过 `tcp://` 加入和退出运行中的 Sidecar，慢 walker 不阻塞其余 walker |

两项更重的生物学 CV（水桥图、可微空腔场）与支柱 1 一同排期。从 M0（v1.1 收口）到 M4，每个里程碑都写有验收门。

明确不做：通用自动微分、在本仓库内训练模型（权重来自 `mlcolvar` 或 PyTorch）、整步 CUDA Graph 捕获、修改 OpenMM 自身的邻居表或约束内核。

## 项目状态

运行层与双力后端均已可用并通过回归测试，当前默认原生模块为 **`0.8.30`**（2026-12-23 换入，已跑全量回归）。涵盖 DHFR、SERT OPES 与 PTP1B 复杂度阶梯、kernel 改版、成熟态边界优化及 900 ns 三组采样的预印本正在收口发布中。

## 开源协议

MIT — 详见 [LICENSE](LICENSE)。
