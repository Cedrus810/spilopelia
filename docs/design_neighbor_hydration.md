# 水合数 CV 的邻居筛选方案（提案，2026-11-02）

状态：**方案文档，未开工，没有代码改动。** 只针对 `kind: hydration`（`backends/torch/hydration.py`）；pair CV（coordination / contacts）以后另议。
依据：设计稿 `OpenMM_ES_Plan_v0.3.md` §4.3、§10 Phase 4 设计约束（cutoff 与邻居表、CUDA Graphs 要求形状固定）；
性能修复设计 `docs/design_performance_repair_2026-11-01.md` §3 P9、§5 R6；contract §1.1、§1.2、§1.4；`docs/cv_hydration.md`。

## 用户原话（2026-11-02，本会话）

- "还有 其实是 邻居列表啥的东西？ 其实可以挖一挖？"
- "可以挖一挖。。。 邻居表 是可以 ***次更新一下的"（原文如此，"***" 处没有给出数字）

## 已核实的事实

| 事实 | 出处 |
|---|---|
| 水合数每次调用算全部 W × L 对（HSP90-25：16,549 × 25 = 4.1e5），形状固定，没有邻居表 | `hydration.py` docstring；`docs/cv_hydration.md` |
| 2080 Ti、53,150 原子的生产 System：base 0.647 ms/步，路径 A +1.030 [1.026, 1.034]，路径 B +1.069 ms/步；其中插件下限和本 CV 的图各占多少**没测** | `experiments/2026-11-01_hydration_cv/RESULTS.md` |
| 同类参照（RTX 5080，DHFR）：平凡 TorchForce +0.148 ms/步 | `experiments/2026-11-01_perf_S0/RESULTS.md` |
| TorchForce 1.5.1 的 Python API 没有 `updateParametersInContext`、没有 `setModule`；全局参数只能是标量 | 2026-11-02 读 openmm_dev 的 `openmmtorch.py`；设计稿 §1.1 |
| 会读回主机的操作（`.item()`、按张量值分支、`torch.prod` 的 backward、`linalg.eigh`）会破坏 CUDA Graphs 捕获 | contract §1.2；`hydration.py` docstring |
| openmm-torch 对模块做 `torch.jit.freeze`，会去掉 `.detach()` | contract §1.2 |
| 现有保证：strict 运行与崩溃续跑逐位一致；续跑只经 `createCheckpoint` / `loadCheckpoint` | contract §3–§5；设计稿 §14 |
| 设计要求：邻居表须证明 skin、位移监测、失效、固定容量溢出处理、冻结图捕获、续跑一致；只在段边界重建不足以保证段内不漏 pair；不得改 CV 定义冒充等价优化 | 性能修复设计 §5 R6 |
| S(r) 在 r ≥ r_off 时值和导数严格为 0（紧支撑），所以精确剪枝成立 | contract §1.4 |

由此直接得到的约束：在 TorchForce 里，"每 N 步更新一次邻居表"只有两种做法：
(1) 每 N 步重建 Context（`reinitialize`）；
(2) 表作为模块内部的可变 buffer，在 forward 里自己更新。
第 (2) 种不能按张量值分支（会读回主机），所以"这一步要不要重建"只能用 mask 表达，重建的计算每次调用都会执行。

## 未确认（Claude 推断与提案，用户说"加"之前不算定案）

### 三个候选

**A1：每 N 步 `Context.reinitialize(preserveState=True)`，换上带新邻居表的模块。** 会重新加载 TorchScript、重新捕获 CUDA Graph，代价未测（推断：53k 原子下每次远超 1 ms）；对 DeterministicForces 轨迹的影响未知（设计稿 §14 记过 `setPositions` 会改变轨迹）。不推荐，除非实测代价很小。

**A2：用户提的"每 N 次更新"，在模块内做成轮转刷新（Verlet 表 + skin）。** 模块持有每个水的标记 buffer 和调用计数；每次调用重查 W/N 个水（到任一溶质原子 < r_off + skin 就标记），再用固定容量 K 的 `topk` 把标记的水压成 K 个，只算 K × L 对。每个水每 N 次调用重查一次。
- 每次调用的代价：(W/N)·L + topk(W) + K·L。
- 正确的前提：在 N 次调用内，水相对溶质的位移 < skin。skin 要从轨迹实测的位移分布推出，不拍数字。
- 问题：
  - 标记 buffer 在 C++ 持有的模块里，不进 OpenMM checkpoint。续跑后的标记状态与不中断运行不同，选中的集合不同，求和顺序就不同，**逐位续跑保证会丢**，除非把求和做成与选择无关的固定顺序（见 B 的做法）。
  - "调用"不等于"步"：getState 取能量、路径 B 内层 context 也会调用，计数和步数对不上。
  - 段内漏 pair 无法在图内报错（不能读回主机）。
  - `freeze` 后可变 buffer 是否保留、图重放时原地更新是否持久，都没验证。

**B（推荐）：每步无状态预筛（球形预筛 + 固定容量），不需要每 N 步更新。** 每次调用：
1. 求溶质中心 c 和溶质半径 R = max_j |s_j − c|（最小镜像，L 个原子）；
2. 求每个水到 c 的距离（W 个，O(W)，不是 O(W·L)）；
3. 三角不等式：若水 i 到某个溶质原子 j 的距离 < r_off，则 |w_i − c| < r_off + R。所以"到 c 的距离 < r_off + R"的水是所有有贡献的水的超集，**精确，不需要 skin，没有段内漏 pair 的问题**；
4. 用固定容量 K 的 `topk`（按距离取最近 K 个）取出候选，只算 K × L 对；
5. 各水的贡献按水的原始编号散回长度为 W 的向量（编号唯一，确定性），再对 W 求和。和的归约顺序固定，与选到哪些水无关，所以同样的坐标给出逐位相同的值；模块无状态，续跑逐位一致自动成立。

每次调用的代价：W 个距离 + topk(W) + K·L（K = 512 时约 1.3e4 对，旧做法是 4.1e5 对）。比 A2 便宜，因为预筛是 O(W) 而不是 O((W/N)·L)。实际能省多少不知道：插件下限不变，topk 和散回也有成本，要测。

**B 剩下的风险：溢出。** 球内的水超过 K 时，最远的会被丢掉，结果悄悄出错。
- K 的依据（推断，待用已存帧核实）：水氧之间的最短距离约 0.25 nm，半径 R + r_off 的球内能放下的水氧个数有堆积上界。例如半径 1.1 nm 时，0.74 × V / (π/6 · 0.25³) ≈ 506。K 应取到这个上界以上。K 用哪个 R 来算，需要定：R 是逐步算的，配体伸展时会变大。
- 也可以在段边界的 float64 读数里顺便数一下球内的水，超过 K 就停止运行。这是一个"门"（全局规则 §8）：它防的是"溢出 → 力悄悄出错"；误拦一次的代价是停一次、改大 K 重跑；它只查边界、查不到段内。**加不加由用户决定。**

### 验证计划（B）

- **V-B0（先测）**：在同一张卡、同一 System 上，把 +1.03 ms 拆成插件下限（平凡 TorchForce）和水合数的图。下限若占大头，B 的收益上限就小（性能修复设计 §5 R5 的 1/(1−f) 规则）。
- **V-B1（CPU，已存的 3600 帧）**：B 与现有全量 `HydrationBlock` 的值和坐标梯度比较，差在舍入级（阈值按 contract §1.4 现有测试的推法）；统计每帧球内的水数与 R 的分布，用来定 K；加上贴着 r_off + R 边界的人造反例。
- **V-B2（GPU）**：冻结模块无 scalar readback；CUDA Graph 开 / 关一致，重放读到新坐标（沿用 `test_hydration.py` 的做法）；确认 `topk` 不读回主机（未验证）。
- **V-B3**：路径 B OPES strict 运行与崩溃续跑逐位一致（沿用 `tests/opes` 的做法）。
- **V-B4（目标卡）**：积分层配对计时，新旧实现在同一 System 上比较，按性能修复设计 §6 的门 P 判断是否采用。

### 需要用户决定

1. 走 B（每步无状态预筛），还是按原话走 A2（每 N 次轮转更新）。
2. 溢出：只靠 K 的上界论证，还是再加边界检查（门）。
3. V-B0 在哪张卡上测。
