# Spilopelia（珠颈斑鸠）

<p align="left">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

面向 **OpenMM** 的 GPU 原生增强采样运行时，将集体变量（CV）与偏置力计算**留在 GPU 内部**。在高端 GPU 上，无偏 MD 积分本身已经极快，传统在 CPU 端计算 CV 和偏置力（如主机端插件）的做法会成为主要瓶颈。Spilopelia 将 CV 与偏置评估移入 OpenMM 模拟循环内部，并提供两条可互换的力后端：

- **PyTorch / TorchForce 后端**（可微数值参考与默认路径）；
- **原生 CUDA 后端**——C-ABI 模块 `ost_geom_bias`（当前版本 **`0.8.22`**），通过 `MOLINKForce` 在 OpenMM CUDA 上下文内直接执行，支持可选异步旁路流重叠（`run.molink_async`）。

两条后端共用同一套采样运行层、偏置更新时序与联合 checkpoint/恢复合同。独立的 ZeroMQ **Sidecar** 进程负责历史依赖偏置更新、统计量与多 walker 协调，其状态与 OpenMM 状态一同写入联合 checkpoint，保证精确续跑。PLUMED 仅作为独立的数值与性能对照基准，生产运行不依赖它。

*Spilopelia* 是珠颈斑鸠属的拉丁学名——与鸽子（PLUMED）同科，但飞得更快。Python 包名为 `om_sampling`（`src/om_sampling/`）。

> 📄 **技术报告**：[`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md)（2026-12-06，`ost_geom_bias` 0.8.22 实测结果）。

---

## 已实现能力

### 偏置与增强采样方法（双后端共用运行层）

| 方法 | 说明 |
|---|---|
| **静态偏置** | 网格插值表、谐振子约束、上下墙（upper/lower wall） |
| **Well-Tempered MetaD** | 周期与非周期查表偏置，沉积生效时序与 PLUMED 对齐 |
| **OPES_METAD** | 固定核宽，支持单 walker 与多 walker（`WALKERS_MPI` 语义）、分块增量缓存表；原生端支持 GPU 建表与二维双三次样条拟合（`0.8.22`） |
| **Composite 组合偏置** | 多个独立查表偏置分量（OPES / MetaD）组合，支持分量定时冻结与多 walker |
| **eABF + CZAR** | 一维与二维子采样扩展系综 ABF 及 CZAR 自由能估计器 |
| **Restrained String** | 每个 walker 对应一个路径点，共用单一 Sidecar |
| **多 walker** | 单传输通道共享 Sidecar，支持不同 walker 使用独立初始结构与 GPU 分配 |
| **PBMetaD** | $N$ 张一维表，原生 MOLINK 端内置 log-sum-exp 组合器 |
| **OPES_METAD_EXPLORE、VES、OPES_EXPANDED** | 第一版（单 walker；OPES_EXPANDED 支持伞线 ECV），已完成确定性状态/力/恢复验收 |

偏置表以 OpenMM `Continuous*` 样条表下发（`0.8.22` 中二维非周期 OPES 可直接由原生模块在 GPU 上按 kernel 构建并拟合样条）。联合 checkpoint 默认在后台线程异步写盘，表与 kernel 等数值数组采用 `.npz` 二进制存储。续跑身份校验使用 `run_id`、序列号与单调版本号（不使用内容哈希）。

### 原生 CUDA CV 家族（`ost_geom_bias` 0.8.22）

- **基础几何与组坐标**：`distance`、`angle`、`torsion`、`position`、组质心/中心 `COM` / `CENTER`（链式最小镜像重构）
- **派生与组合**：嵌套 `COMBINE`、`trig`（带偏置角的 $\cos/\sin$ 周期嵌入）、`cvpath`（CV 空间路径）
- **成对与接触**：`coordination`、`contacts`、`drmsd`（成对距离 RMSD）
- **参考结构与路径**：`RMSD`（`OPTIMAL` / `SIMPLE`，支持不同对齐/位移权重）、`ALPHARMSD` / `ANTIBETARMSD`（`DRMSD`、`OPTIMAL`、`SIMPLE`）、`gyrate`、`PATHMSD`（共享参考帧 MSD 的 $s$ 与 $z$）
- **溶剂与局域序参量**：`hydration`（可选 OpenMM 邻居表模式）、Steinhardt 序参量 `q4` / `q6` / `local_q4` / `local_q6`（单次成对定点原子力归约）

### 执行架构特性

共享 pair / MSD / group 原语、固定顺序确定性力归约、PATHMSD 帧复用、OpenMM 邻居对接口（hydration 与 Steinhardt 列表模式）、单作业单 `MOLINKForce` 合并与跨 CV pair 去重/执行计划报告（CVGraph 第一版）、模块内分支流，以及可选异步 `MOLINKForce` 并行重叠（`run.molink_async`）。

---

## 代表性性能（CUDA mixed，NVIDIA RTX 5090）

| 体系与工作负载 | 实测结果 | 测量口径与范围 |
|---|---|---|
| **DHFR**（2.36 万原子），二维 $\phi/\psi$ WT-MetaD | **1,098 vs 579 ns/day**（`openmm-plumed` 8 线程）；循环吞吐 **1.90×** | 含 Sidecar、换表与后台 checkpoint 的完整 `Job` 中位数 840 ns/day |
| **DHFR**，PATHMSD（5 / 20 参考帧） | 附加开销 **+0.043–0.083 ms/步**；比最快实测 PLUMED 低 **2.6–3.8×** | 静态偏置，10 轮配对测量 |
| **DHFR**，水合 Hydration（$W=7023, L=256$） | 全对 `+0.142` → 邻居表 `+0.058` ms/步（整步约 1.42×） | 邻居表默认关闭（$L=25$ 小组更慢） |
| **SERT**（11.15 万原子），二维 OPES_METAD | **254 vs 135**（`TorchForce`）与 **1.8 ns/day**（`openmm-plumed` 16 线程） | 无偏 MD 335 ns/day；2 × 50 ns 轨迹（$\Delta F$ 未收敛） |
| **PTP1B**（4.86 万原子），C1–C5 复杂度阶梯（2–29 个 CV） | MOLINK **0.226–0.315** vs PLUMED **0.404–0.768**（C1–C4）与 TorchForce **0.648–1.409** ms/步 | 无偏 OpenMM 0.209 ms/步；模块 `0.8.15` 三轮中位数（`0.8.19` + 异步 C5 profiled：0.199 ms/步） |
| **PTP1B**，完整自适应 OPES 作业（55k 步） | C3 + OPES：**243.0 vs 708 µs/步（2.92×）**；composite：**272.8 vs 473 µs/步（1.73×）** | `run.molink_async`，模块 `0.8.19`，3 轮交替对比 `openmm-plumed`（1 线程） |
| **PTP1B**，G2（`drx + f`）二维 OPES（从头跑 200k 步） | **225 vs 475 µs/步（2.11×）** vs `openmm-plumed`（1 线程） | `run.molink_async`，模块 `0.8.22`，2 轮交替同场测速（仅从头跑状态） |
| **PTP1B**，G2（`drx + f`）50 ns 成熟偏置态（1.16 万 kernel） | **~357 → ~228 µs/步**；联合 checkpoint **238 → 4.7 ms** | `0.8.20` → `0.8.22`（GPU 建表 + GPU 样条 + 二进制 checkpoint）；无偏 OpenMM ~206–209 µs/步 |

> 所有性能数字均绑定对应的显卡、构建版本与测试协议。当前 SERT 与 PTP1B 轨迹均不主张平衡自由能 $\Delta G$ 收敛。

---

## 快速开始

目前从源码直接运行。参考环境：Python 3.12、OpenMM 8.5.2、`openmm-torch` 1.5.1（TorchForce 路径）、PyTorch（CUDA）及 PyZMQ。使用原生 CUDA 路径需将 `molink` 运行层加入 `PYTHONPATH`，并在编译时指定 `MOLINK_SDK_INCLUDE`。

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

高层入口为 `om_sampling.runtime.api.Job`，统一管理配置校验、续跑身份记录（`identity.json`、`run.json`）与联合 checkpoint。可运行示例见 [`examples/`](examples/)（`harmonic_distance`、`wtmetad_single_walker`、`sidecar_restart`、`user_system`），示例 YAML 配置见 [`configs/`](configs/)。

测试分组与运行入口：`tests/run_matrix.sh {cpu|plumed|gpu|crash|all}`（分组说明见 [`docs/VALIDATION.md`](docs/VALIDATION.md)）。

---

## 文档索引

| 主题 | 文档 |
|---|---|
| **技术报告（实测结果汇总）** | [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) |
| 总体架构与设计基准（v0.3） | [`OpenMM_ES_Plan_v0.3.md`](OpenMM_ES_Plan_v0.3.md) |
| 物理合同（CV/偏置语义、生效时序、多 walker） | [`docs/physics_contract.md`](docs/physics_contract.md) |
| MD ↔ Sidecar 通信协议（`esc.v2`） | [`docs/protocol.md`](docs/protocol.md) |
| RMSD 与 PATHMSD 规范 | [`docs/rmsd_path.md`](docs/rmsd_path.md) |
| 验证矩阵与测试分组 | [`docs/VALIDATION.md`](docs/VALIDATION.md) |
| 中长期规划（v1.1 → v2.0 → v3.0） | [`docs/ROADMAP_v2_2026-11-29.md`](docs/ROADMAP_v2_2026-11-29.md) |
| GPU CV Atlas（194 类候选 CV、12 类 GPU 原语） | [`spilopelia_GPU_CV_Atlas_2026-11-10.md`](spilopelia_GPU_CV_Atlas_2026-11-10.md) |

---

## 项目状态

运行层与双力后端均已可用并通过回归测试，当前默认原生模块为 **`0.8.22`**。涵盖 DHFR、SERT OPES 与 PTP1B 复杂度阶梯、kernel 改版、成熟态边界优化及 900 ns 三组采样的预印本正在收口发布中。

## 开源协议

MIT — 详见 [LICENSE](LICENSE)。
