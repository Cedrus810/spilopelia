# 2026-11-01 · 口袋水合数 CV（`kind: hydration`）实现与验收，181（2080 Ti）

需求：ABFE_IBS 会话 abfe-ibs-66（跨会话消息，2026-11-01）；对方转述用户原话"你要的cv是啥 你告诉 openmm-ES 那个窗口叫他写去"（本会话未见原文）。
定义与取舍：`docs/cv_hydration.md`，contract §1.4。验收 1–3 是对方建议的标准（不是用户决定，也不是 Claude 发明的阈值）。

## 验收 2（单元）：`tests/torch_backend/test_hydration.py`，`tests/torch_backend` 全组 47 passed（`tests.log`）

- 值 vs 独立 numpy 参考（eager / scripted / frozen，三斜盒，原子随机平移晶格矢量）在 1e4 eps64 下限内；与未平移帧相同（镜像不变）。
- 坐标梯度 vs 有限差分（test_pairs 的 Richardson 判据，h = 1e-4 / 5e-5）。
- 一个水同时在三个配体原子 0.1 nm 内只计 1；窗口宽 2e-4 nm 时等于硬计数（随机帧，避开阈值 ±1e-3 的帧）。
- spec 报错：两组相交、r_on ≥ r_off、缺参数、组数不对。
- GPU：frozen 模块无 scalar readback；CUDA Graph 捕获后重放与 eager 一致，换坐标后重放读到新坐标；float32 与 float64 参考差 < 1e-3（由坐标舍入推出的界 ~4e-4，见测试注释）。

## 验收 1：已存帧上的光滑 N vs 硬计数（`accept1_frames.py` → `accept1_frames.log/.json`）

HSP90 ligand-25 rep1/2/3 × vanishing{,_2,_3} 的 dual_window_3 坐标，共 3600 帧；HydrationBlock（float64 CPU）与对方的硬计数逐帧比较。
原子身份从各 rep 的 topology.cif 取（LIG 重原子 25 个 [3345..3369]，水氧 16,549 个 [3395..53039]）；从同一批帧重算的硬计数与对方文件 3600 帧全部相同（帧与原子映射核实）。

| 窗口 (r_on, r_off) nm | 相关（合并） | 每段相关范围 | 平均偏差（软 − 硬） | 平均 |偏差| | 最大 |偏差| |
|---|---|---|---|---|---|
| **(0.325, 0.375)，建议默认** | **0.992** | 0.977–0.991 | **+0.12** | 0.37 | 2.3 |
| (0.33, 0.37) | 0.994 | 0.982–0.993 | +0.08 | 0.32 | 1.9 |
| (0.30, 0.40) | 0.984 | 0.947–0.982 | +0.49 | 0.65 | 3.7 |

建议标准（相关 ≥ 0.95、平均偏差 ≤ 1 个水）：前两个窗口每段都满足；(0.30, 0.40) 在 rep3 s2 相关 0.947，不满足。

## 验收 2（真实 System）与 3：`accept3_system.py` → `accept3_rep3_s5.log/.json`（冒烟一次）

体系：对方的 loader `w3_system:make_system`（只读调用），rep3、state 5（λ_vdw 0.20），53,150 原子，立方盒 8.1124 nm；CUDA mixed，
LangevinMiddle 300 K / 2 ps⁻¹ / 2 fs。CV 用 (0.325, 0.375)。

**正确性 / 共存**：路径 A TorchForce（谐振，force group 2）在 graphs 开 / 关 / double 三个 Context 上比较 group 2 能量与力：
P0 graphs 开 vs 关 rel dF 1.5e-7、P1（200 步后）完全相同；mixed vs double rel dF ≤ 4.0e-6。总能量有限，200 步正常。
边界读数（float64 CUDA）= numpy 参考（差 2e-15）：P0 N = 8.025（硬计数 8），P1 N = 12.009（硬计数 12）。路径 B 表的 CV 值（mixed）8.024760 vs 读数 8.024742。
**疏漏**：对方 System 里已有力在 group 2（group 2 能量 −221 / −249，而谐振项应为 7.9 / ~0），所以上面比较的是 group 2 整体；
"graph 重放读新输入"的结论仍成立（我们的力在其中），但我们 TorchForce 自身的能量没有在真实 System 里单独核对（由单元测试与读数 = 参考覆盖）。没有为此重跑。
api 接线不设 force group（默认 0），与对方 group 1 的 CustomCVForce 不冲突。

**开销**（5 轮 × 1000 步，轮换，配对 base，bootstrap 95 %；冒烟级，2080 Ti，不是目标卡）：

| 配置 | ms/步（中位） | 额外开销 [95 %] | ns/day |
|---|---|---|---|
| base | 0.647 | — | 267 |
| 路径 A，hydration 谐振（graphs 开） | 1.679 | +1.030 [1.026, 1.034] | 103 |
| 路径 B，OPES 表（graphs 开） | 1.717 | +1.069 [1.065, 1.073] | 101 |

边界读数（getState 全坐标 + float64 CUDA CV）中位 2.95 ms/次；pace 500 时摊到 ~0.006 ms/步。
4.1e5 对每步全算，未做任何性能优化；开销分解（插件下限 vs 本 CV 的图）没有测。

## 没做

- 目标卡（4080 SUPER / 4090 / 5090）上的开销；开销分解与优化（归性能修复计划，需另行批准）。
- api.Job 全流程（Sidecar + OPES）冒烟：由请求方在 181 上做。
- 没有 PLUMED 对照（无对应 action）。
