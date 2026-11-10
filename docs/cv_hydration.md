# 口袋水合数 CV（`kind: hydration`）— 2026-11-01

## 来源

- 需求来自 ABFE_IBS 会话 abfe-ibs-66（2026-11-01，跨会话消息）：HSP90 ligand 25 复合物腿 vdW 窗口 3，在 λ_vdw = 0.40 / 0.20
  两个固定态上沿口袋水合数跑 1D OPES_METAD，比较 rep3（口袋偏干）和 rep1 的 F(N)。
- 对方转述的用户原话（2026-11-01，对 abfe-ibs-66 说的；**本会话里没有用户原文，未核实**）："你要的cv是啥 你告诉 openmm-ES 那个窗口叫他写去"。
- 对方给的目标语义（对方的需求，不是用户决定）：硬定义 N = 到任一配体重原子最短距离 < 0.35 nm（最小镜像）的水氧个数；要光滑可微版本，
  不能用普通 COORDINATION 求和（一个水靠近多个配体原子会被重复计数）；"具体形式你定"。验收建议 1–3 见 `experiments/2026-11-01_hydration_cv/RESULTS.md`。
- 对方 2026-11-01 回复同意下面的两点选择（紧支撑 quintic、1 − Π(1 − S) 饱和）。

## 定义（Claude 的选择，已实现；contract §1.4）

N = Σ_i [1 − Π_j (1 − S(r_ij))]，i 取溶剂原子（水氧），j 取溶质原子（配体重原子），r_ij 为最小镜像距离（`pbc: true`）。

S(r) = 1（r ≤ r_on），0（r ≥ r_off），之间用 pair CV 的 quintic smoothstep（r² 上，contract §1.1）：
t = clamp((r² − r_on²)/(r_off² − r_on²), 0, 1)，1 − S = t³(10 − 15t + 6t²)。

为什么这样定：
- 每个溶剂原子的贡献 ≤ 1：被几个溶质原子同时包围也只计一次，r_off − r_on → 0 时等于"距任一溶质原子 < (r_on + r_off)/2 附近阈值"的硬计数
  （阈值在 r² 的中点，r_on = 0.325、r_off = 0.375 时为 0.3509 nm）。
- 紧支撑：r ≥ r_off 时严格为 0（值和导数），远处的水不贡献；离线验收只需 0.8 nm 水壳就能精确算。
- C²：值、一阶、二阶导在 r_on、r_off 处连续（同 §1.1 的 taper）。没有 soft-min 的温度参数。
- 不用 `torch.prod`：它的 backward 有一次读回主机的零计数（同步，破坏 CUDA Graph 捕获）；改为 exp(Σ log q)，q 下限 1e-30
  （hydration.py docstring 给出了误差界）。

## 实现与限制

- `spec/cv.py`（`_init_hydration`）、`cv/selection.py`（两组须不相交）、`cv/reference.py`（numpy 参考，`np.prod` 直接写）、
  `backends/torch/hydration.py`（`HydrationBlock`）、`backends/torch/cvset.py`（接线）。测试 `tests/torch_backend/test_hydration.py`。
- 每次调用计算全部 W × L 对（HSP90-25：16,549 × 25 = 4.1e5），形状固定，没有邻居表（与 §1.1 相同的取舍）。
- 选原子只接受索引列表（现有语法没有"所有水氧"这类选择）；配置由调用方从 Topology 生成索引。
- 没有 PLUMED 对应物，没有 `plumed driver` 对照；没有原生 `native_mirror` 实现。
- MOLINK 腿（2026-11-10，模块 0.5.0，cv_kind 10）：同一定义，乘积精确（warp 前缀积 / 后缀积，不用 log、不设下限），每个 CV 溶质 ≤ 256；contract §7，`experiments/2026-11-10_molink_hydration/RESULTS.md`。

## 未确认（Claude 推断）

- 默认窗口 r_on = 0.325、r_off = 0.375 是按对方"宽度约 0.05 nm"取的；在已存帧上平均偏差 +0.12 个水（S 的中点 0.3509 > 0.35
  是来源之一）。窗口宽度对 OPES 的影响（σ、收敛）没有研究。
