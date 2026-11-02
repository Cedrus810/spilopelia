# 2026-11-02 · TorchForce 固定开销的源码定位（只读，没有运行）

用户 2026-11-02："你读源代码 先定位这个问题 然后邻居表哪个问题先挂起来"。起因：MOLINK 窗口问这 0.161 ms 花在哪
（10-28 账本记的是"同步来源尚未定位"）。

## 读的是哪份源码

- 装的包：openmm_dev 里 `openmm-torch-1.5.1-cuda129py312hcf9c1bd_8`（conda-forge，`conda-meta`）。
- conda-forge feedstock 的 recipe：`git_rev: "v1.5.1"`，recipe 目录只有 `bld.bat / build.sh / meta.yaml / run_test.py`，没有补丁文件
  （`feedstock/meta.yaml`，取自 feedstock main 分支；build 8 当时的 recipe 未单独核对）。
- 源码：openmm-torch tag `v1.5.1`，下载到 `upstream_v1.5.1/`（只读）。装的 `libOpenMMTorchCUDA.so` 里有同样的报错字符串
  "Failed to synchronize the CUDA context"，并导入 `cuCtxSynchronize` 与 `at::Tensor::item<double>()`（`nm -D` / `strings`）。
- master 分支（`upstream_master/CudaTorchKernels.cpp`）与 v1.5.1 的 TorchForce 路径相同（diff 只多了一空行和新的
  `CudaCalcPythonTorchForceKernel`）：**上游没有改掉这些同步**。PythonTorchForce 那条路用的是 OpenMM 流上的异步 D2D 拷贝，没有 `cuCtxSynchronize`。

## 每次 TorchForce 力计算（`CudaCalcTorchForceKernel::execute`，`upstream_v1.5.1/platforms/cuda/src/CudaTorchKernels.cpp`）

| 行 | 操作 | 作用 |
|---|---|---|
| 226 / 283 | `cuCtxPushCurrent(primaryContext)` / `cuCtxPopCurrent` | 切到 PyTorch 用的 primary context，再切回 |
| 152 | `copyInputs` kernel（OpenMM 上下文） | 把 posq 按原子序抄进 `posTensor`、盒子抄进 `boxTensor`（整份坐标） |
| **153** | **`cuCtxSynchronize()`** | 注释："Synchronize before switching to the PyTorch context" |
| 159–166 | 每个全局参数 `globalTensors[name][0] = context.getParameter(name)` | 每步每个参数一次主机 → 设备的小写入 |
| 230 / 269 | 执行模块（graphs 关）或 `graphs[includeForces].replay()`（graphs 开，放在 OpenMM 的当前流上） | 图内含前向、对坐标的反向、`posTensor.grad().clone()`（整份 N×3 拷贝）和 `grad().zero_()` |
| **176** | **`cuCtxSynchronize()`** | 注释："Synchronize before switching to the OpenMM context" |
| 183 | `addForces` kernel（OpenMM 上下文） | 力乘 2^32 转定点加进 OpenMM 力缓冲 |
| **184** | **`cuCtxSynchronize()`** | 注释："Synchronize before switching to the PyTorch context" |
| 276 | 每个 energy-parameter derivative 一次 `.item<double>()` | 我们没有用 `addEnergyParameterDerivative`，不触发 |
| **280** | **`energyTensor.item<double>()`** | 无条件执行（与 `includeEnergy` 无关）：一次 D2H + 流同步。注释："This implicitly synchronizes the PyTorch context" |

`TorchForceImpl::calcForcesAndEnergy`（`openmmapi/src/TorchForceImpl.cpp:56`）在 force group 匹配时每次都调 `execute`。

**与 nsys 对照**（`2026-10-28_perf_ledger/RESULTS.md`，fulda 5090，DHFR，路径 A φ/ψ，graphs 开）：每步 `cuCtxSynchronize` 3 次、
`cudaStreamSynchronize` 1 次、额外 D2H 1 次，base 和原生 φ/ψ 都是 0。源码里每次调用正好是 3 次 `cuCtxSynchronize`（153、176、184）
加 1 次 `.item()`（280，= 1 次 D2H + 1 次流同步），种类和次数逐项对上。

**为什么要同步**：两个 CUDA context。OpenMM 8.5.2 的 `libOpenMMCUDA.so` 导入了 `cuCtxCreate_v2`，没有导入任何 primary-context API
（`nm -D`），即 OpenMM 用自己建的 context；插件让 PyTorch 跑在 primary context 上（第 56、76 行注释），在两个 context 之间切换时，
用整卡同步保证先后顺序。

## 结论与没确认的部分

- **已定位**：TorchForce 每次力计算有 4 个让主机等 GPU 的点：`CudaTorchKernels.cpp:153、176、184` 的 `cuCtxSynchronize`，以及
  `:280` 无条件的 `energyTensor.item<double>()`。另外每次调用插件自己做一次整份坐标拷贝（`copyInputs`）和一次整份梯度 clone。
  这些在插件里，我们的模块再怎么压都去不掉。
- **没量化**：0.161 ms（平凡 TorchForce）里同步造成的空等占多少，没有测。10-28 的 nsys 是在路径 A φ/ψ 上做的（多出的 365 µs 里约 225 µs 是 GPU 空等），
  不是在平凡 TorchForce 上做的。能区分的检查是：同一张卡上用改过的插件做配对计时。
- **哪些同步可以去掉（推断，未验证）**：
  - `:280` 的 `.item()`：只在 `includeEnergy` 时需要；只要力的步数也会执行。
  - `:184`：`addForces` 之后 PyTorch 不再读 OpenMM 的缓冲，能量张量在 `:176` 之前就已算完；看起来只保护了 context 切换本身。
  - `:153`、`:176`：可以改成跨 context 的事件依赖（`cuEventRecord` + `cuStreamWaitEvent`），而不是让主机等整张卡；CUDA 是否允许跨 context
    等待事件，要查 driver API 文档后才能定。
  - 任何改动都意味着在项目目录里从源码构建一个改过的 openmm-torch、显式加载（openmm_dev 不动，生产环境），按性能修复设计 §5 R5。
- 这对"要不要去掉 torch"的含义：这份固定开销来自插件的跨 context 同步方式，不是 PyTorch 计算本身；改插件和离开 TorchForce 是两条不同的路，哪条值得，要等改过的插件实测之后才知道。

## 补丁 P 的冒烟（181，2080 Ti，2026-11-02 15:14–15:19；用户："现在 只有181 180 有空卡 你自己做"）

构建（`build.sh` / `build.log`）：openmm_dev 的 conda g++ 14.3、`-std=c++20 -O3`，只编 CUDA 平台插件 `libOpenMMTorchCUDA.so`
（3 个源文件；`CudaTorchKernelSources.cpp` 由 `gen_sources.py` 按 `EncodeCUDAFiles.cmake` 生成）；链接 openmm_dev 的 libtorch 2.12、
OpenMM 8.5.2、已装的 `libOpenMMTorch.so`。**不装进环境**：`plugins_{U,P}/` 是 openmm_dev 插件目录的符号链接，只把 torch CUDA 插件换掉，
用 `OPENMM_PLUGIN_DIR` 选用；`/proc/self/maps` 证实各进程加载的是对应的那份（`run_181.log`）。

- I = conda-forge 原装；U = 同一份 v1.5.1 源码我们自己编（对照：区分"补丁"与"换了编译"）；
- P = `patch_P.py`：`:280` 的 `.item()` 只在 `includeEnergy` 时执行；去掉 `:184` 的 `cuCtxSynchronize`。

**正确性**（`check_traj.py`，`traj_compare.log`）：DHFR、路径 A φ/ψ（graphs 开）、`DeterministicForces`、固定起点和种子，2000 步后
坐标 I = U = P **逐位相同**，全部有限。脚本里按类型名设 force group 没生效（`getForces()` 返回基类），所以 E1 = 0、组力的比较作废；
坐标比较不受影响。

**计时**（`ledger_{I,U,P}/`，10-28 的 `ledger_protein.py` 原样，DHFR，mixed，graphs 开，5 轮 × 2000 步，进程内配对 base，bootstrap 95 %；
GPU 当时空闲，负载 ~1）：

| 构建 | base ms/步 | 平凡 TorchForce 额外 | 路径 A φ/ψ 额外 |
|---|---|---|---|
| I 原装 | 0.2860 | +0.2790 [0.2778, 0.2802] | +0.4619 [0.4608, 0.4630] |
| U 自编 | 0.2863 | +0.2810 [0.2791, 0.2837] | +0.4631 [0.4620, 0.4638] |
| P 补丁 | 0.2884 | **+0.2676 [0.2664, 0.2689]** | +0.4520 [0.4501, 0.4547] |

读法：U 与 I 相差 0.002 ms（区间重叠），自编没有引入差别。P 比 U 少 0.013 ms（平凡）/ 0.011 ms（φ/ψ），区间不重叠，
**只是这层底价的约 5 %**。也就是说 `:280` 的读回和 `:184` 的同步都不是大头；剩下的在 `:153` / `:176` 两次同步以及 context 切换、
graph 启动、整份坐标与梯度拷贝里，各占多少没有拆开。2080 Ti 上的底价（+0.28）比 5090（+0.161）大，卡不同，不相减。
三个进程是先后跑的，没有交替；差别 0.013 ms 远大于 I 与 U 之间的 0.002，但这不能替代交替轮换的正式计时。
