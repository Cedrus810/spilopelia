# 2026-11-02 · φ/ψ umbrella 的独立 CUDA 模块（MOLINKForce 那条腿的 CV，核心部分）

用户："是的"（回答"要我现在先写这部分（kernel 和对拍）吗？"）。背景：molink 窗口转述的用户决定——CV 归 openmm-ES，以 abi.h 模块（.so）接入
（本窗口没见到原文）；全局参数走运行时每步填的只读 host 缓冲区（molink `docs/MERGE_KOKKOS_PLAN.md` §3.8）。
第一步只写了计算核心；**abi.h 外层随后按用户 "abi.h 外层 写一些" 写了（见下节）**。缓冲区名和 manifest 键是暂定的：MOLINK 的通用 C-ABI 装载器还没设计。
纯新增，只有本目录；`src/` 没动。设计稿 §13 的冲突按用户 2026-11-02 "我们先做 试验。。。 当然 可以这么加。。。" 当作实验。

## 文件

- `torsion_umbrella.cu`：导出 `ost_torsion_umbrella_enqueue(pos, n_atoms, atoms_host, n_cv, globals_host, forces, energy, cv_out, stream)`。
  - 约定（取自 MOLINK 现有 C-ABI 后端 `AbiToolSCuda.cpp`）：坐标是设备上 system 序、未包回盒子的 float[3N]；力输出 float[3N]（每次先清零）；能量是设备上的 double。
  - 全局参数 `[kappa_0.., at_0..]` 是 host 上的 double，作为 kernel 参数按值传入（不往设备拷，不做 host 同步）；只在调用方给的流上做事：一次 memset、一次 kernel。
  - 语义与 openmm-ES 的 CVSet torsion + harmonic 相同；周期差按 numpy remainder 写；力用 Blondel–Karplus 解析梯度；全部用 double 算，单线程按 CV 顺序累加。
- `grad_check.py` / `.log`：解析梯度 vs 中心有限差分，200 个随机二面角，最大相对差 3.2e-10。
- `build.sh`：openmm_dev 的 nvcc 12.9，host 编译器用 conda g++ 14.3，编 sm_75/86/89/120（另带 compute_120 PTX）；产物 `libost_torsion_umbrella.so` 只依赖 cudart 和 libstdc++。
- `parity.py` / `parity.json`：用 ctypes 调用；torch 只用来分配显存和取 stream。

## 对拍（181，2080 Ti；基准 `experiments/2026-11-02_molink_parity_baseline`，DHFR 路径 A φ/ψ，20 帧 × 2 组全局参数）

输入照 MOLINK 的给法：把帧转成 float32、system 序。

| 量 | 本模块 vs 参考 | TorchForce 自己 mixed vs double（噪声尺度） |
|---|---|---|
| CV vs numpy float64 | 4.3e-6 rad | — |
| 能量 vs TorchForce double | 2.24e-3 kJ/mol | 2.27e-3 kJ/mol |
| 力 vs TorchForce double | 0.044 kJ/mol/nm | 0.045 kJ/mol/nm（最大 \|F\| 8437） |
| 力 vs TorchForce mixed | 0.00195 kJ/mol/nm（8437 处 float32 的 2 ulp） | — |
| CV 原子以外的力 | 全部为 0 | |
| 同一输入重复调用 | 逐位相同 | |

读法：两条腿看到的是同一份 float32 坐标，误差来源相同；和 double 参考的差都由 float32 坐标决定，与 TorchForce mixed 是同一量级。
这里不设通过 / 不通过的阈值。

## 没做

- 在 MOLINKForce 里、OpenMM context 里的端到端运行（等 MOLINK 的通用装载器）。
- `bench_module.py`（模块层计时）写了但没跑：运行时被用户中断。
- 每步开销、CUDA Graphs 捕获下的行为、sm_120 上实际运行（只编了，没跑）。
- 更多 CV、路径 B 的表。

## abi.h 外层（`ost_torsion_abi.cu`，MOLINK ABI 0.1；用户 "abi.h 外层 写一些"）

- 结构和检查照 molink 的 Tool S 例子（`sdk/examples/tool_s/tool_s_cuda.cu`）：`create` 校验 ABI 版本和 variant，读 manifest；`bind_buffers`
  逐槽校验位置、读写权限、字节数（规则 B1：绑定在下一次 enqueue 时用掉）；`enqueue` 等待 wait 事件，按值把 globals 交给核心，用完清掉绑定；
  `describe` / `select_variant` / `last_error`；`validate` 与 Tool S 一样返回 UNSUPPORTED。abi.h 从 `molink/sdk/include` 读（没有复制）。
- **暂定接口**（全部集中在 `kSlot*` 和 `parse_config`，等 MOLINK 的装载器再对齐）：缓冲区 `positions`（device float[3N] 读）、`forces`（device float[3N] 写）、
  `energy`（device double 写）、`globals`（host double[2·n_cv] 读，顺序 [kappa_0.., at_0..]，按 MERGE_KOKKOS_PLAN.md §3.8）、可选 `cv_values`（device double[n_cv] 写）；
  manifest 键 `torsions`（[[a,b,c,d], ...]，1–16 组）和 `globals`（槽名，个数 = 2·n_cv）。只解析这两个键，不是通用 JSON 解析器。
- `manifest.yaml`：照 Tool S 的格式，含 physics / buffers / side_effects（determinism: bitwise，cuda_graph_invalidation: on_globals_change）。
- `.so` 导出 abi.h 的全部 9 个函数和核心函数。

冒烟（`abi_smoke.py` / `abi_smoke.json`，181，2080 Ti；ctypes 扮演运行时，manifest.yaml 序列化成 JSON 交给 create）：
- 20 帧 × 2 组参数，每次先填 globals、绑定再 enqueue：与直接调核心**逐位相同**；对基准的数字与 `parity.py` 相同
  （能量 vs TorchForce double 2.24e-3 kJ/mol，力 0.044 kJ/mol/nm，力 vs TorchForce mixed 0.00195）。
- 10 条错误路径都按预期返回：不绑定就 enqueue、绑定用过一次后再 enqueue（CONTRACT）；globals 字节数不对、坐标放在 host、缺 globals、
  原子编号超出 N（bind 时报 "torsion atom 23563 >= 23558 atoms in 'positions'"）、ABI 版本不对、manifest 缺 torsions、globals 个数不对（INVALID_ARG）；
  未知 variant（UNSUPPORTED）。
- CUDA Graph：把 bind + enqueue 捕获进 graph，捕获后把 globals 改成 P1 再重放，能量仍是 P0 的值（0.94827 vs P0 0.94834，P1 791.0）：
  与 manifest 里 `cuda_graph_invalidation: on_globals_change` 一致。运行时若捕获模块，参数变了要重新捕获。
