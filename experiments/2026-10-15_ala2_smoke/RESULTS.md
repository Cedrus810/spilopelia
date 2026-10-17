# ala2 冒烟测试：Phase 0 路径 A + 路径 B（G0 可行性），2026-10-15

- **机器与环境**：181（2080 Ti），openmm_dev（OpenMM 8.5.2、torch 2.12.0、openmm-torch 1.5.1），CUDA 平台。
- **体系**：openmmtools 自带的 `alanine-dipeptide-explicit`，2269 个原子，PME 截断 0.9 nm，HBonds 约束，LangevinMiddle 积分器，步长 2 fs。
- **文件**：脚本 `smoke.py`，日志 `smoke.log`。
- **性质**：这是冒烟测试，**不是正式的 G0**。容差还没按 v0.3 §11 从噪声推出来；只测了 1 维、1 个构象；下面的差异只做报告，不判通过与否。

## 结论

| 项 | 结果 |
|---|---|
| positions 的 dtype / device | mixed 精度下是 **float32**，double 精度下是 float64，都在 CUDA 上 |
| positions 的行数 | 2269，即全部原子（印证了 1.5.1 没有 `setParticles`） |
| global parameter | 按 `addGlobalParameter` 的顺序作为 Tensor 参数传给 `forward`；`setParameter` 改了能生效 |
| box | 开启 PBC 后传进来的是 3×3 张量，单位 nm（trace 和 inpcrd 一致） |
| 路径 A 与原生 `CustomTorsionForce` 比较 | 能量差 0；力的最大偏差 5.7e-6 kJ/mol/nm（力的量级约 23）；只有 4 个 φ 原子上有力 |
| 路径 A + `useCUDAGraphs` | `setParameter` 改了仍然生效，跑 50 步后 torch 和原生的能量一致 |
| **路径 B：`TorchForce` 作为 `CustomCVForce` 的 CV，配 `Continuous1DFunction` 表** | **能建 Context，也能积分** |
| 路径 B：CV 值 | 和 numpy float64 结果差 1.6e-7 rad（float32 的量级） |
| 路径 B：能量和力（与原生 A(1−cos) 比较） | 能量差 3.9e-7；力的最大偏差 4.8e-5（量级约 3.4），主要是 361 点样条插值的误差 |
| 路径 B：有限差分 | 步长 h=1e-4 nm、mixed 精度下最大偏差 5.5e-4。这个数字里包含 FD 本身的噪声，正式 G0 要先测出噪声再定容差 |
| 路径 B：段边界提交 | `setFunctionParameters` + `updateParametersInContext` **耗时 0.27 ms**（1 维、361 点）；提交后的下一次计算就用上了新网格，跑 100 步后仍和原生一致 |

## 2080 Ti 上的粗略耗时（仅供开发参考，不能当性能结论，见 v0.3 §12）

| 配置 | ms/step | ns/day |
|---|---|---|
| 只有 OpenMM | 0.114 | 1510 |
| + 原生 CustomTorsionForce | 0.111 | 1552 |
| + 路径 A TorchForce | **2.92** | 59 |
| + 路径 A TorchForce + CUDA Graphs | **0.263** | 657 |
| + 路径 B CustomCVForce(TorchForce)，**内层没开** CUDA Graphs | 2.73 | 63 |

- 不开 CUDA Graphs 时，TorchForce 每步大约多出 2.8 ms 的固定开销。CV 只是一个二面角，所以这部分开销应该来自调度和 kernel launch，不是计算量本身。【推断，没用 nsys 看过】
- 开了 CUDA Graphs 后，路径 A 降到 0.263 ms/step，比原来快了大约 11 倍。
- 路径 B 里内层 TorchForce 开 CUDA Graphs 后会怎样，**这次没测**，是下一步。

## 顺带发现

- 这次 `import torch` 只花了大约 13 秒，没有以前记录的 2 分钟那么慢。
- 脚本为了找数据路径 import 了 openmmtools，结果连带触发了 pymbar / JAX 的警告。以后直接写死数据路径就行。

## 冒烟 2：路径 B 内层 TorchForce 开 CUDA Graphs（`smoke2_pathB_graphs.py`、`smoke2.log`）

| 项 | 1D φ | 2D φ/ψ（121×121 网格） |
|---|---|---|
| 开 graphs 时能否建 Context、能否积分 | 能 | 能 |
| 与原生 A(1−cos) 的能量差（提交前 / 提交后 / 再跑 200 步） | 2.7e-7 / 4.3e-7 / 1.9e-6 | 9.6e-7 / 1.3e-6 / 8.0e-7 |
| `updateParametersInContext` 单次耗时 | 0.02 ms | 6.76 ms |
| ms/step，不开 graphs → 开 graphs | 2.78 → **0.271** | 5.06 → **0.421** |

- 开了 CUDA Graphs，路径 B 照样正确，提交后立刻生效。
- 每多一个 CV 就多一个 TorchForce，开 graphs 时每个大约多出 0.15 ms/step。这是 ala2 上的固定开销，不能当性能结论。
- 2D 网格提交一次要 6.76 ms，只测了一次，不知道是不是首次调用的开销。PACE=500 时摊到每一步约 0.014 ms。

## 冒烟 3：eABF 虚拟粒子（v0.3.1 §7.3 ②-a 的两个前提）。脚本 `smoke3_eabf_dummy.py`、`smoke3b_single_diag.py`，日志在 `smoke3*.log`

两种 λ 的定义：
- **single**：λ 取一个虚拟粒子的 x 坐标，用 `CustomExternalForce("x")`；
- **pair**：λ = x₂ − x₁，用 `CustomCompoundBondForce(2,"x2-x1")`。两个虚拟粒子用一根 k=0 的 HarmonicBond 连起来，这样 OpenMM 把它们当成同一个分子。

### Q1：`CustomExternalForce` 或 `CustomCompoundBondForce` 能不能作为 `CustomCVForce` 的 CV，和 TorchForce CV 放在一起用

- **pair：可以。**
  - CV 读数和坐标一致，差 1.1e-9；
  - 耦合能和解析值的差为 0；
  - 作用在 λ 粒子上的力和解析的 −dE/dλ 一致（33.188282 对 33.188283）；
  - 有限差分偏差 8.9e-2，而力本身最大 440，相对 2e-4，和冒烟 1 的相对水平相当；
  - `table(lam)` 提交后，能量和预期一致；
  - 开着 CUDA Graphs 跑 NVT 5000 步，稳定。
- **single：在 CUDA 上不能用。**
  - CV 读出的 λ 与坐标里的 λ 之差，在 5 组 CUDA 变体里**都是 3.28528–3.28529，正好等于盒长 x（3.2852863）**。说明 CUDA 平台内部把这个"单粒子分子"平移回了盒子，`CustomExternalForce` 读到的 x 是平移后的值。这个跳变在第 200 到 300 步之间出现。
  - λ 跳了一个盒长（不是 2π），耦合能随之突变，A 组（开 graphs）直接出了 NaN，其他组也被扰动。
  - 这个现象和下面这些因素都无关：开不开 CUDA Graphs（B 组）、λ 用哪种 Force 实现（C 组用 CompoundBond 也一样）、s 用 TorchForce 还是原生 CustomTorsionForce（D 组也一样）、有没有 CMMotionRemover（F 组也一样）。
  - Reference 平台只跑了 200 步，在跳变出现之前就结束了，所以**说明不了 Reference 上的情况**。

### Q2：虚拟粒子和约束、PME、barostat 会不会冲突

- **约束**：虚拟粒子不在任何约束里，体系约束总数仍是 2259；能正常积分。
- **PME**：同一组坐标下，有和没有虚拟粒子时，真实体系的能量差 1.3e-5 和 4.4e-5（总能量 −24655，相对约 1e-9）；真实原子上的力差不超过 2.2e-4；虚拟粒子受到的非键力为 0。没有冲突。
- **MonteCarloBarostat**（每 25 步尝试一次，1000 步里接受了 26 次盒子变化；κ=0，λ 粒子质量设成 1e7 amu）：
  - **pair**：盒子变化的那些步里，λ 的平均相对变化 6.2e-7，没有盒子变化的步里平均 |dλ| 是 6.1e-7。也就是说，**barostat 不影响 λ**。
  - **single**：λ 会被 barostat 缩放，同时又被平移回盒子，所以读数不能用。
- **CMMotionRemover**：它会把虚拟粒子算进整体质心里。这次没观察到会引起崩溃，但对 λ 动力学的影响没有测量。

### 结论

- ②-a 的 λ **必须用 pair 定义**（两个虚拟粒子属于同一个分子，λ 取两者坐标之差），**禁止用"单个虚拟粒子的绝对坐标"**。
- **对整个设计的提示**：CUDA 平台会把分子整体平移回盒子里，所以凡是读取绝对坐标的量都会在某一步跳一个盒长。同一个分子内部的 CV（比如 ala2 的二面角）不受影响。**TorchForce 收到的坐标是不是也是平移后的坐标还没验证。** 如果是，那么跨分子的 CV（比如配体和蛋白之间的距离）必须用 box 做最小镜像。这一条要在 Phase 0 用跨分子距离 CV 专门测一次。

## 冒烟 4：TorchForce 收到的坐标是否平移过，跨分子距离 CV 要不要最小镜像（`smoke4_cross_mol_pbc.py`、`smoke4b_per_atom_x.py`，日志 `smoke4*.log`）

设置：CA（原子 8）和离它最近的那个水分子（原子 1408–1410，O=1408）。初始坐标里把这个水整体挪了 +Lx（物理上是同一个状态），用来确定地触发一次平移。
CV 全部用 TorchForce（`setUsesPeriodicBoundaryConditions(True)`）：最小镜像距离 dmic、不做镜像的原始距离 draw、全体原子坐标求和 sx/sy/sz。
参照值来自 `getState` 的坐标（CUDA 返回的是不平移的连续坐标）。(sum_CV − sum_pos)/L 不为 0，就说明 TorchForce 看到的坐标被平移过。

| 项 | 结果 |
|---|---|
| TorchForce 收到的是不是平移后的坐标 | **是。** (sum_CV − sum_pos)/L 在运行中不断出现非零整数，而且**都是 3 的倍数**，即整个水分子被平移。CustomCVForce 内外（4b 里路径 A 单独用也一样）、graphs 开关都一样 |
| 什么时候平移 | `setPositions` 时就平移一次：4b 里被挪出去的水在第 0 步，TorchForce 看到的 x 就已经回到盒内了。运行中水分子穿过盒面后，还会继续被平移 |
| 平移单位 | OpenMM 的"分子"，按 bond 连通性划分。对照组：加了一根原生 `CustomBondForce` CA–O 键之后，溶质和这个水算成同一个分子，draw 就始终等于未平移的值 3.02；去掉这根键，第 0 步 draw 的 CV=0.41887，而坐标给出的是 3.02251（差一个盒长方向上的像），sum 差 −3 |
| 最小镜像距离（TorchScript 三斜约化形式）的正确性 | NVT graphs 开/关、NPT（MonteCarloBarostat，Lx 从 3.285 变到 3.035）三种情况，3000 步内经历多次平移：max\|dmic_CV − dmic_numpy\| 为 3.1e-7、3.7e-7、3.4e-7 nm（float32 量级）；限制能和原生带 PBC 的 CustomBondForce 之差 ≤ 1.9e-6 kJ/mol（这次）/ 4.3e-6（第一次运行） |

### 结论

- **跨分子 CV 必须在 TorchScript 里用 `boxvectors` 做最小镜像**，TorchForce 要开 `setUsesPeriodicBoundaryConditions(True)`。NPT 下也没问题，因为 box 每步都是当前值。
- 同一个分子内部的 CV（二面角、分子内距离）不需要做最小镜像。
- 给 CV 原子之间加 bond（哪怕 k=0）会改变 OpenMM 对分子的划分，也就改变平移行为。eABF 的 pair λ 正是利用了这一点；写别的 CV 时不要无意中加上。
- 有一处还没解释：冒烟 3b 里，初始在盒外的单个虚拟粒子是在第 200–300 步之间才跳的，不是在第 0 步。我没有去查原因（那里 λ 是通过 CustomExternalForce 读的，粒子初始在 x=−1.2）。
