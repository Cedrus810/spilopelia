# openmm-ES 交接（2026-11-03 下午，系统重启前）

## 必读（开工前全部读完）

| 文件 | 为什么要读 |
|---|---|
| `CLAUDE.md`（项目） | 环境、测试表、生产环境 `openmm_dev` 不许动、必读文档列表 |
| `docs/HANDOVER_2026-11-03.md` | 上午的交接：11-02 的工作、MOLINK 模块的来龙去脉、踩过的坑。本文只写在它之后发生的事 |
| `OpenMM_ES_Plan_v0.3.md`（全文） | 唯一的设计基准；新方法看 §7.6 的路线 |
| `docs/STATUS.md`：表格里 2026-11-02 起的几行，以及待办第 2 条 | 今天两项工作的结论都在这里 |
| `docs/design_abf_2d.md` + `docs/physics_contract.md` §5.2 | 二维 eABF 的设计、用户决定 B1–B6、现行约定 |
| `experiments/2026-11-03_eabf_2d/RESULTS.md` | 二维 eABF 改了哪些文件、B-V1–B-V5 的证据、没做的事 |
| `experiments/2026-11-03_molink_abi_align/RESULTS.md` | φ/ψ 模块对齐 MOLINK 装载器（0.2.0）、第一次在 OpenMM 里端到端对拍 |
| `/home/ruigengji/molink/docs/ABI_MODULE_LOADER_DESIGN.md`（§2.3 缓冲区、§2.4 create JSON、§2.5 create 失败原因、§2.9 表格） | MOLINK 那条腿的现行接口；改模块之前读 |

## 当前状态

- **没有我这边在跑的进程**（PID 632614、700069、753781 都已结束）；GPU 上没有进程；`/dev/shm` 下没有 `om_es-*` 目录。都是 2026-11-03 重启前查的。
- **核心冻结已解除**（用户原话见下）。memory 里记着：以后要改动现有行为之前，先在 180 / 181 / 183 上查有没有别的会话在用 openmm-ES。
- **commit 草稿**，用户自己提交，顺序 A → B → C → D → E：
  - A、B：`.commit_drafts/2026-11-02_1625_sidecar_opes_table_trajectory.md`
  - C：`.commit_drafts/2026-11-03_1456_molink_abi_torsion_module.md`
  - D：`.commit_drafts/2026-11-03_1618_molink_abi_align.md`
  - E：`.commit_drafts/2026-11-03_1830_eabf_2d.md`（含本交接）
  - 会话开始时 git 状态显示干净，所以 A–C 可能已经提交了。我没跑 git，没法核实。
  - `docs/STATUS.md` 被多个窗口改过，提交前要 `git diff`。

## 用户原话（本窗口，2026-11-03，逐字）

- "好了  我们继续"
- "可以 对面停了" → 开始按 molink 的装载器接口对齐 φ/ψ 模块
- "可以  写一个 commit 草稿" → D
- "然后 好像我们没有 其他的增强采样再跑 然后  加一加方法 （反正 现在应该可以动了" → 解除核心冻结；加新方法
- "做" → 写二维 eABF 的设计稿
- "跑起来   然后 跑起来之前  我们这些新方法 都是可以直连 molink 的是吧" → 我回答"不是"（理由见下），没有开工，先问
- "好的 继续开工" → 按 B1–B6 的建议实现二维 eABF，只走 TorchForce 路径 B
- "我准备重启对面跑完 我就要重启（是的系统维护行为 我要滚系统"
- "可以" → 写 commit 草稿 E 和本交接

## molink 窗口转述的用户决定（本窗口没见原文）

- "加一个嘛" → create 失败原因用可选导出符号 `molink_module_create_error()`（装载器设计稿 §2.5）
- "可以" → MOLINKForce 加表格功能（§2.9），给路径 B 的 bias 网格用

## 今天下午做完的事

| 内容 | 结果 | 证据 |
|---|---|---|
| φ/ψ 模块对齐 MOLINK 通用装载器（0.2.0，新目录；11-02 的 `.so` 没动） | 原子从 `config.torsions` 读，create 时用 `n_atoms` 查越界；检查 `molink_abi_module` 格式版本 = 1；`per_particle` 必须为空；导出 `molink_module_create_error`。ctypes 冒烟：和 11-02 的核心逐位相同，17 条错误路径都核对了报错信息。**第一次在 OpenMM 里端到端跑**（Python，molink 的 SWIG `molinkforce`，CUDA mixed 和 double）：和 TorchForce double 比，能量差 2.24e-3 kJ/mol、力差 0.0443 kJ/mol/nm（与 TorchForce 自己 mixed vs double 的噪声同量级）；和 ctypes 逐位相同；create 失败原因能传到装载器的报错里 | `experiments/2026-11-03_molink_abi_align/` |
| 二维 eABF / CZAR | 设计稿 → 用户定 B1–B6 → 实现。B-V1 估计量（计数相同，其余 ≤ 7.7e-12）；B-V2 积分器（二阶，旋度场 → 0，一维 = 累加和，确定性，64×64 约 4 ms）；B-V3 力（E 4.5e-13，F 1.2e-12）；B-V4 strict 和 lag-1 参考逐位相同、崩溃续跑逐位相同、**一维运行改动前后逐位相同**；B-V5 ala2 φ/ψ GPU 冒烟。`tests/eabf` + `tests/spec` 95 passed | `experiments/2026-11-03_eabf_2d/RESULTS.md` |

## 进行中 / 等别人

- **B-V6（二维 FES 检查）没跑。** 建议做法：MullerBrown2D，CV = (x, y)，多个副本放在 183 上；先跑一小段测出单步耗时，再交计划表（长任务，要用户说"跑"）。用户还没回答"要不要先测单步耗时"。
- **"新方法能不能直连 molink"：不能。** 我给用户的理由（都只读核对过 molink 文档）：装载器设计稿 §2.1 写明不做段循环、Sidecar、路径 B 表格、多 walker；§3.8 写明路径 B 表格以后单独设计。后来 molink 加了表格功能（§2.9），但插值、出界、周期轴都要模块自己实现，CV 也要先做成 abi 模块，所以离直连还有距离。molink 那条腿的路径 B 怎么做，还没人设计。
- **molink 的同卡性能对照**（对方报告，未核实；`/home/ruigengji/molink/experiments/2026-11-03_perf_overview/RESULTS.md`）：181 / 2080 Ti / DHFR mixed，同一进程 7 个 Context，交替计时。每步额外开销：原生 CustomCVForce +0.041 ms；TorchForce 路径 A φ/ψ +0.464 ms；空 TorchForce +0.278 ms；MOLINKForce（我们的 0.2.0 模块）+0.013 ms。他们自己写的局限：只跑了一次、只在 2080 Ti 上、只测了 DHFR；性能结论要在 4090 / 5090 上测（CLAUDE.md）。本窗口没有回复这条消息。
- **molink 报告**：在带 `MOLINKForce("abi.module")` 的 CUDA Context 上调 `LocalEnergyMinimizer.minimize` 会报 "does not support all required kernels"，原因没查，对方要求不要当成已知结论。`api.Job` 现在不接 MOLINKForce，所以暂时碰不到。
  - **2026-11-04 更新（molink-c0 报告，未核实）**：原因是 OpenMM 8.5 在 GPU 上算出的能量 ≥ FLT_MAX 时，会用同一个 System 另建一个 CPU Context 来算；当时 abi.module 没有 CPU 实现，所以报错。只有初始能量溢出 float 的结构才会走这条路。molink 已给 abi.module 加了 CPU / Reference 平台上的"宿主中转"实现（他们的设计稿 §2.10），我们的模块不用改。我们的 φ/ψ 模块没有在这条路径上专门跑过。

## 下一步（按我的建议排序，都要用户点头）

1. B-V6：先测单步耗时，再交计划表。
2. 二维 eABF 之后，设计稿 §7.6 P3 / P4 还没做的方法：FFS 和 swarms string（都需要 orchestrator）；CFF、spectral ABF、FUNN（建立在二维 ②-a 之上）；OPES 的多 walker、adaptive σ、EXPLORE。
3. MOLINK 那条腿：需要的话，第二个 CV 模块，或者设计路径 B 等价的通道（要和 molink 一起，用户定）。

## 踩过的坑（今天下午）

- **`tests/conftest.py` 会把 `<root>/src` 插到 `sys.path` 最前面。** 想用另一棵源码树跑测试代码时，PYTHONPATH 不管用，要在 import conftest 之后再 `sys.path.insert(0, 那棵树)`，并且核对 `om_sampling.__file__`。二维 eABF 的一维对照第一次就因为这个作废了。Sidecar 子进程会跟着 MD 端加载的包走（`sidecar/process.py` 按自己的文件位置设 PYTHONPATH）。
- **周期轴上恰好落在 bin 边上的值，舍入方向和实现有关。** PLUMED 的包回（mid + `Tools::pbc`）和 `np.mod` 会把 −π + 7·(2π/20) 分到相邻两格。写独立参考时别指望这种点逐位一致；恰在边上的检查用非周期轴做。
- **在原地重编别人 dlopen 的 `.so` 之前**，先 `grep -l <路径> /proc/[0-9]*/maps` 确认没有进程映射着它。

## 未确认（Claude 推断）

- 二维时只把 bias 力场的保守部分施加在 λ 上，不影响 CZAR 的无偏性。推理是 CZAR 只要求 bias 是 λ 的函数；没有核对原文，等 B-V6 给实证。
- 丢掉旋度部分对 ABF 拉平 λ 分布的效率影响小。没有证据。
