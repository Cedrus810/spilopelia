# MOLINK 腿：CV / bias 写成 C ABI 模块，由 MOLINKForce 执行（设计，2026-11-05）

**状态**：方向由用户定了（见第 0 节）。**M1 已完成（2026-11-05，正确性；`experiments/2026-11-05_molink_m1/RESULTS.md`）**：`ost_geom_bias` 模块、`PathAMolink`、`run.force_backend`（K1 按建议实现）。同卡计时没做。**M2 已完成（2026-11-05，正确性；`experiments/2026-11-05_molink_m2/RESULTS.md`）**：K2 = (a)（用户"走 a"），`PathBMolink`（metad / opes_metad）、`PathBEABFMolink`（eABF 1D / 2D），模块 0.2.0；每步时间没测。**M3 第一个 CV（coordination / contacts）已完成（2026-11-07，正确性 + 5090 计时；`experiments/2026-11-07_molink_coordination/RESULTS.md`）**：模块 0.3.0，5090 上 1e5 对每步 +0.019 ms，和原生 CustomCVForce 同级；同时修了模块每个 Context 多占约 1.2 GB 显存的问题。**ALPHARMSD / ANTIBETARMSD（type drmsd）同日完成**（5090：ALPHARMSD +0.049 ms/步，ANTIBETARMSD 11,628 段 +0.139）；optimal / simple 未做（和 RMSD 一起）。RMSD 用户要换算法（2026-11-07："rmsd 我们要换算法。。。（这个不着急"）。第 1–2 节是事实和架构；第 3 节是路线，M1 不需要用户另作决定，直接开工；第 5 节列出需要用户定的事。
设计稿 `OpenMM_ES_Plan_v0.3.md` 已同步修订：§0.1.1 加了记录，§7 加了 MOLINK 腿，§13 里"不为最简单的几何 CV 自研 CUDA 插件"一条作废。

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| `OpenMM_ES_Plan_v0.3.md`（全文，特别是 §0.1.1 最后一条、§4、§7、§13） | 设计基准和这次的修订 |
| `docs/physics_contract.md` §1–§5 | CV / bias / 时序的约定；MOLINK 腿必须和它一致 |
| `/home/ruigengji/molink/docs/ABI_MODULE_LOADER_DESIGN.md` §2.3–§2.10 | 模块接口：标准缓冲区、create JSON、create 失败原因、表格、CPU 中转 |
| `experiments/2026-11-03_molink_abi_align/RESULTS.md` | 第一个模块（φ/ψ）的写法、错误路径和对拍 |
| `experiments/2026-11-04_molink_vs_torch_5090/RESULTS.md` | 性能依据（只有 φ/ψ） |

## 0. 用户原话

- 2026-11-02："我们先做 试验。。。 当然 可以这么加。。。"（当时 §13 不改）；"你可以写一个 新的 so是吧 （？  因为项目是热的。。。然后再合并so？）"；"abi.h 外层 写一些"
- 2026-11-05："根据当前结果 我认为 MOLINKForce 已经开始大搞特搞起来了 同意吗"（我起初误标为 11-04，2026-11-05 更正）
- 2026-11-05："你可以转起来。。。。明确 MOLINK 做起来 多个方法 都做起来"
- molink 窗口转述（本窗口没见原文）：2026-11-02 "cv 应该丢给 openmm-ES 因为 molink 是 各种乱七八糟 玩意儿的  基础底座"——CV / bias 模块由 openmm-ES 写，molink 只做运行时。

## 1. 事实（已核实）

| 事实 | 出处 |
|---|---|
| 5090、DHFR mixed，φ/ψ umbrella 每步额外开销：MOLINK +0.0035 ms，TorchForce 路径 A +0.246 ms，openmm-plumed +0.15–0.17 ms，原生 CustomCVForce +0.017 ms；同一组坐标上三边 bias 能量差 ≤ 7.7e-4 kJ/mol | `experiments/2026-11-04_molink_vs_torch_5090/RESULTS.md` |
| TorchForce 的额外开销里 +0.161 ms 是插件自身的固定开销（空模块），在 TorchForce 里去不掉 | 同上；`experiments/2026-11-02_torchforce_floor/` |
| 模块接口：坐标 / 力是 float32、system 序、未折回；能量 double；全局参数在 host 只读缓冲区里按值传给 kernel；周期体系另发 host 的 `box`（double[9]）；表格是一块 device 只读 double 数组，插值由模块自己做 | molink 装载器设计稿 §2.3、§2.4、§2.9 |
| `PathABias(..., add_to_system=False)` 只建 float64 读数图、不往 System 里加力；runner 的读数、全局参数（`setParameter`）、checkpoint 都不依赖力是哪个 Force | `runtime/openmm_torchforce.py` :94–:170 |
| MOLINKForce 在 CPU / Reference 平台上有"宿主中转"实现（坐标拷到 GPU 算，力拷回），minimize 走兜底时不再报错 | molink 设计稿 §2.10（对方报告，本窗口没复跑） |

- molink-a3（2026-11-05，对方报告）：这个窗口负责 MOLINKForce 插件和装载器，插件有改动去找它；K2 (a)（宿主算样条系数放进表、模块只求值）在表格约定（§2.9）之内，插件不用改；`ldr-20261104T163859` 构建仍然有效；11-04 新编的 `build/arch-sm120-20261104`、`build/arch-sm89-20261104` 只编过、没在 5090 / 4090 上测过，先别用。

## 2. 架构

- **两条腿，同一份配置。** 用户写的 CV / bias 配置不变；`run:` 里新加一个可选键选力的后端，默认仍是 TorchForce（决定 K1）。
- **方法层不动。** Sidecar、协议 esc.v2、段边界时序（D1）、checkpoint 与续跑、多 walker，都不关心力是谁算的。CV 读数仍用 `PathABias` 的 float64 读数图（`add_to_system=False`），所以 colvar、Sidecar 样本、string 的度规都和 TorchForce 腿完全相同。
- **模块放哪。** 源码放 `src/om_sampling/backends/molink/`（`.cu` + `manifest.yaml` + `build.sh`）；`.so` 编译到项目内的构建目录，不装进环境；Python 侧的组装器放 `runtime/molink_force.py`（`PathAMolink`、以后的 `PathBMolink`）。
- **全局参数名、顺序和 TorchForce 腿相同**（`<bias>_<kappa|at>_<cv>`），所以 umbrella 窗口、schedule（MOVINGRESTRAINT）、string 的中心下发都不用改。
- **精度**：坐标是 float32（ABI 约定），double 精度下也只有 float32 级。对拍按 mixed 精度的噪声尺度来定容差。

## 3. 路线（每一步：模块 + 对拍 + 同卡计时）

| 步 | 内容 | 覆盖的方法 | 需要用户另定？ |
|---|---|---|---|
| **M1** | 通用几何模块：CV = distance / angle / torsion / position（点 = 单个原子；周期体系的 CV 用 `box` 做最小镜像，和 contract §1 一致）；bias = harmonic / upper_wall / lower_wall（PLUMED RESTRAINT / UPPER_WALLS / LOWER_WALLS，exp / eps / offset 是常数，kappa / at 是全局参数）；`PathAMolink` 组装器；`run.force_backend` | umbrella（多窗口）、walls、MOVINGRESTRAINT 式的 schedule、restrained string（中心是全局参数） | 不需要（K1 的键名我先按建议写，你可以改） |
| M1b | 点 = 原子组（质心 / 几何中心）、COMBINE | 同上，更多 CV | 不需要 |
| **M2**（K2 = (a)，可行性已证：`experiments/2026-11-05_molink_m2_spline/RESULTS.md`） | 路径 B：模块里做 CV + 表格插值（1–3 维）；Python 侧 `PathBMolink`，表经 molink 的 `addTable` / `setTableValues` / `updateParametersInContext` 在段边界提交（lag 1 不变） | MetaD、WT-MetaD、OPES、eABF（1D / 2D，λ 虚拟粒子照旧）、多 walker | **要（K2：插值语义）** |
| M3 | 计算量大的 CV：coordination（上万对）、RMSD / PATHMSD、ALPHARMSD；每个都和 TorchForce、openmm-plumed 同卡计时 | 所有方法的更多 CV | 顺序要你定（K3），默认 coordination → RMSD → ALPHARMSD ；**coordination / contacts 2026-11-07 完成** |
| M4 | api 打通（`api.Job` 选后端，identity 里记后端）、文档、5090 上的性能账本 | 全部 | 不需要 |

### 每个模块的验证模板

1. 解析梯度 vs 有限差分（CPU，double）；
2. 和 numpy 参考（`cv/reference.py`、`bias/reference.py`）比 CV、能量、力；
3. 和 TorchForce 腿在同一组坐标上对拍（mixed / double；容差 = TorchForce 自己 mixed vs double 噪声的几倍，写明推法）；
4. 错误路径：每一条都核对报错信息，不只看返回码；
5. runner：strict 运行与崩溃续跑逐位一致（模块单线程、按固定顺序求和，应当是确定性的；要实测）；
6. 同卡、同一次运行的计时（base / 原生 / TorchForce / MOLINK / openmm-plumed），只有在 5090 / 4090 上的数才能下性能结论。

## 4. 不做 / 不变

- ML-CV（TorchScript 导出的模型）仍走 TorchForce，不改写成 CUDA。
- 不改 molink 的运行时和 `abi.h`；需要的接口变化交给 molink 去做。
- 不删 TorchForce 腿，它仍是默认实现和所有对拍的参照。

## 5. 需要用户定的

| # | 问题 | 建议 |
|---|---|---|
| K1 | 选后端的键 | `run.force_backend: torch`（默认）/ `molink`；`molink` 时缺模块的 CV 种类直接报错，不悄悄退回 TorchForce |
| K2 | 路径 B 的表格插值语义（M2 开工前要定）。**用户 2026-11-05 定："走 a"** | (a) 和 OpenMM `Continuous*DFunction` 的样条完全一致：宿主按 OpenMM 的算法算样条系数，模块只做求值；两条腿的力在舍入级一致，现有的 MetaD / OPES / eABF 验证结果可以直接沿用。(b) 自己定义插值（例如三次 B 样条），要重新做一遍 FES 层面的验证。**建议 (a)** |
| K3 | M3 的 CV 顺序 | coordination（上万对）→ RMSD / PATHMSD → ALPHARMSD |

## 未确认（Claude 推断）

- 计算量大的 CV 上 MOLINK 是否同样领先：φ/ψ 的优势主要来自绕开 TorchForce 的插件底价；CV 本身变重以后，优势取决于手写 kernel 的质量，没有数据。
- 模块是否确定性：单线程、固定顺序求和的 φ/ψ 模块对同一输入逐位相同（11-02 实测）；多线程归约的模块（M3 的 coordination 之类）要专门设计成确定性的，否则 strict 续跑的逐位保证会丢。
- K2 (a) 的可行性：OpenMM 的样条系数算法要读源码确认，宿主算系数再上传，每次提交的耗时没测。
  - **2026-11-05 晚补测（181，已核实，不再是推断）**：101×101 表一次提交 21.8 → 5.8 ms（改传 ndarray）→ 3.8 ms（2D 系数用 `ost_spline2d_mt`，与 OpenMM `create2DSpline` 逐位相同），TorchForce 路径 B 同表 5.8 ms。见 `experiments/2026-11-05_molink_table_commit/`、`experiments/2026-11-05_spline_mt/`。
