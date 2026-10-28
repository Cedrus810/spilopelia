# 2026-10-28 · Phase 0 性能账本（端到端 ms/step），RTX 5090（fulda）

用户 2026-10-28："5090 空 你自己上"；大体系："可以。"（DHFR + Src，openmmtools 现成体系）。
设计稿 §10 Phase 0 完成判据（同一体系 T_base / T_native / T_torchA / T_torchB，注明 GPU）、§12 测量方法。

## 方法

- 脚本：`ledger.py`（ala2）、`ledger_protein.py`（DHFR / Src）；冒烟输出 `smoke/`，正式输出 `run1/`（log + json，每个
  测量值都在 json 里）。
- fulda，RTX 5090（驱动 615.71.09），openmm 8.5.2，torch 2.12.0（cu129），CUDA 平台，**mixed** 精度，LangevinMiddle
  300 K / 1 ps⁻¹ / 2 fs，PME。启动前 GPU 空闲（0 %，2 MiB），负载 ≤ 0.4。
- 所有 Context 同时建好、各自预热（ala2 1000 步，蛋白 500 步）；每轮把全部配置按打乱的顺序各跑一次（ala2 5000 步，
  蛋白 2000 步），共 10 轮。一次测量 = `step(N)` 的墙钟时间，前后各一次 `getState(getVelocities)` 同步。
- 额外开销 = 同一轮内该配置减 base，按轮配对；区间是 10 轮上的 bootstrap 95 %（2000 次重抽）。
- 体系：ala2 2,269 原子（PME 0.9 nm，HBonds）；DHFR（JAC.prmtop）23,558 原子（PME 0.9 nm，HBonds）；Src（1YI6，
  system.xml 原样）56,627 原子（PME 1.0 nm，自带约束）。

## 结果（ms/step 中位数；额外开销 = 对 base 的配对均值 [95 % 区间]）

| 配置 | ala2 2.3k | DHFR 23.6k | Src 56.6k |
|---|---|---|---|
| **base**（无 bias） | 0.0729（2369 ns/day） | 0.1414（1222） | 0.2231（774） |
| 原生 CustomCVForce，φ/ψ umbrella（T_native） | +0.0096 [0.0095, 0.0098] | +0.0162 [0.0161, 0.0163] | +0.0166 [0.0164, 0.0169] |
| **路径 A，φ/ψ umbrella，graphs 开（T_torchA）** | **+0.3213** [0.3211, 0.3214] | **+0.3210** [0.3209, 0.3211] | **+0.3176** [0.3175, 0.3177] |
| 路径 A，φ/ψ，graphs 关 | +1.378 [1.280, 1.475] | +1.208 [1.207, 1.209] | +1.188 [1.184, 1.192] |
| 原生 CustomTorsionForce + 2D 表 | +0.0095 [0.0094, 0.0097] | +0.0177 [0.0176, 0.0179] | +0.0177 [0.0173, 0.0179] |
| **路径 B，φ/ψ 2D 表，graphs 开（T_torchB）** | **+0.6186** [0.6181, 0.6191] | **+0.6191** [0.6190, 0.6193] | **+0.6294** [0.6291, 0.6297] |
| 路径 B，graphs 关 | +2.692 [2.504, 2.850] | — | — |
| ala2 7 个 CV（含 combine）+ 5 个静态 bias：原生 / 路径 A 开 / 关 | +0.0613 / +0.5715 / +2.652 | — | — |
| 路径 A，OPTIMAL RMSD（全部 CA：159 / 276 个） | — | +1.3907 [1.3906, 1.3908] | +1.4369 [1.4366, 1.4372] |
| 路径 A，ALPHARMSD（drmsd，154 / 271 段） | — | +0.3189 [0.3187, 0.3191] | +0.3436 [0.3433, 0.3439] |
| 原生 coordination（900 对） | — | +0.0074 [0.0073, 0.0075] | +0.0078 [0.0076, 0.0080] |
| 路径 A，coordination（900 对） | — | +0.2866 [0.2864, 0.2867] | +0.2831 [0.2829, 0.2832] |

相对 base：Src 上路径 A φ/ψ 是 +142 %（774 → 319 ns/day），DHFR +227 %，ala2 +440 %；原生实现 +3–13 %。

## 读法（只写数据直接支持的）

1. **路径 A 开 graphs 的额外开销在三个体系上都是约 0.32 ms/step**（0.3213 / 0.3210 / 0.3176），和体系大小几乎无关。
   换成计算量大得多的 CV，开销也基本不变：alpharmsd 154 / 271 段是 0.32 / 0.34，coordination 900 对是 0.29。
   所以在这些 CV 上，开销主要是**每次调用 TorchForce 的固定成本**，不是 CV 本身的计算量。**这 0.32 ms 花在哪里
   （kernel launch、graph replay、同步、host 往返）不知道**，要 nsys 时间线才能回答（§12 的"每步同步点数"、
   "D2H/H2D 字节数"这次没测）。
2. 路径 B 两个 CV = 两个 TorchForce，开销约 0.62 ms，约等于 2 × 0.31，与"按 TorchForce 个数计固定成本"一致。
3. CUDA Graphs 把路径 A 的开销从约 1.2 ms 降到 0.32 ms（约 3.7 倍）；关掉 graphs 时轮间抖动也大得多（ala2 区间宽 0.2 ms）。
4. 例外是 OPTIMAL RMSD：约 1.4 ms，明显超过固定成本（设计稿 §10 Phase 4 预先提到的 Jacobi kernel 数问题，这次没拆）。
5. 同样的 CV 用原生 CustomCVForce 实现，开销是 0.007–0.018 ms，比 TorchForce 小 20–40 倍；这些 CV 都能用 OpenMM
   表达式写，所以对它们原生实现都更快。TorchForce 只在原生写不出来的 CV（RMSD、SS、ML-CV）上才有用武之地，而那时要
   付至少 0.3 ms/step。
6. 与项目动机（设计稿开头："高端 GPU 上 MD 已经很快，CV/bias 成了瓶颈"）的关系：在 5090 上、2–6 万原子的体系里，
   MD 本身一步 0.14–0.22 ms，而 TorchForce 的固定成本 0.32 ms 就已经超过 MD 本身。**这个固定成本是现在的主要矛盾**。
   它是否可以压下去，要先看 nsys。

## 没做（§12 里列了但这次没测）

- nsys 时间线：每步同步点数、D2H / H2D 字节数、kernel 数；前向 / 反向分开计时（微基准）。
- 加上 Sidecar（§12 第 5 项）；`updateParametersInContext` 耗时；VRAM 峰值。
- double 精度；10 万原子以上的体系；4090。
- 都是 mixed 精度、单卡、单进程的数字。

## nsys：路径 A 的 0.32 ms 去了哪里（DHFR，mixed，fulda 5090，用户 2026-10-28 "是的"）

脚本 `profile_dhfr.py`（4 个配置各 300 步，各包一个 NVTX 范围），`nsys profile --trace=cuda,nvtx,osrt
--cuda-graph-trace=node`；报告 `nsys/dhfr_pathA.nsys-rep`，sqlite 导出 + `nsys_busy.py`（kernel 与 memcpy 区间取并集 =
GPU 忙；墙钟减忙 = GPU 空闲）→ `nsys/busy_summary.txt`。nsys 下的 ms/step 比账本略慢（路径 A 0.511 vs 0.462），
下面都是 nsys 下的每步数。

| 每步 | base | 原生 φ/ψ | 路径 A，graphs 开 | 路径 A，graphs 关 |
|---|---|---|---|---|
| 墙钟 | 146 µs | 165 µs | 511 µs | 2391 µs |
| GPU 忙（kernel + memcpy 并集） | 130 µs | 145 µs | 269 µs | 277 µs |
| GPU 空闲 | 16 µs（11 %） | 20 µs（12 %） | **242 µs（47 %）** | 2114 µs（88 %） |
| kernel 数 | 32 | — | 214 | — |
| `cuCtxSynchronize`（整卡同步） | 0 | 0 | **3 次，主机端合计 376 µs** | 3 次 |
| `cudaStreamSynchronize` / 额外 D2H | 0 / 0 | 0 / 0 | 1 / 1 | 1 / 1 |
| device 内部拷贝 | 1 | — | 13（最大 0.283 MB = 23,558 × 3 × 4 B，整份坐标或力） | — |

拆开（graphs 开，相对 base 多 365 µs）：
- **约 140 µs 是 GPU 上多出来的工作**：每步多 182 个 torch kernel（两个二面角的 CV 图 + autograd 反向；其中 44 个是
  `FillFunctor` 填充 kernel，平均 0.39 µs），加上 13 次整份坐标 / 力的 D2D 拷贝。kernel 都很小，总时长约 100 µs，
  在 graph 里串行执行。
- **约 225 µs 是 GPU 空等**：每步 3 次 `cuCtxSynchronize`（整卡同步）让主机等 GPU 做完，再接着发下一批 OpenMM
  kernel，主机发射和 GPU 执行不能重叠。这 3 次只在加了 TorchForce 时出现（base、原生都是 0）；`libOpenMMTorchCUDA.so`
  导入了 `cuCtxSynchronize`（`nm -D`）。具体是插件里哪一行调用的，没有查（没有 backtrace，本地没有 openmm-torch 源码）。
- graphs 关时 GPU 工作量几乎一样（277 µs），但空闲 2.1 ms：每个小 kernel 都由 TorchScript 解释器逐个发射，主机成了瓶颈。

所以 TorchForce 的固定成本大约是 **4 成小 kernel 串行 + 6 成整卡同步造成的 GPU 空等**。前者出在我们的 CV / bias 图里
（能把 kernel 数压掉多少还没试）；后者在 openmm-torch 插件里（环境不动，改不了，只能报告或等上游）。

## 我们的计算图能省多少（用户 2026-10-28 "可以"）

**1. 182 个 kernel 全部来自我们的模块。** `kernel_attrib.py`（181，2080 Ti；kernel 个数与卡无关）：在 Python 里复现插件
做的事（模块先上 GPU 再 `torch.jit.freeze`，float32 坐标，前向 + 对坐标 autograd），DHFR φ/ψ 每次 185 个 kernel / memcpy，
与 nsys 多出的 182 个一致（`kernel_attrib_pp.log`）。按 op：`fill_` 39（`torch.zeros` 和反向里 index_select / index_copy /
index_add 的梯度缓冲清零）、`copy_` 22（每次调用的 `.to(x.dtype)` 把 float64 buffer 转成 float32，以及 11 次 D2D）、`add_`
19、`mul` 14、`sum` 13、`index_select` 11，其余各 ≤ 9。

**2. 插件自身的下限 = 0.161 ms/step。** `ledger_protein.py --only ... torchA_trivial_g*`（fulda 5090，DHFR，10 轮 × 2000 步，
`run_trivial/`）：一个几乎不算东西的 TorchForce（能量 = 1e-3 × 原子 0 的 x）。

| 配置 | 额外开销 [95 %] |
|---|---|
| 平凡 TorchForce，graphs 开 | +0.1609 ms [0.1608, 0.1611] |
| 平凡 TorchForce，graphs 关 | +0.1721 ms [0.1718, 0.1723] |
| 路径 A φ/ψ，graphs 开 | +0.3207 ms [0.3206, 0.3208] |

所以路径 A φ/ψ 的 0.32 ms ≈ **0.16 插件固定成本**（整卡同步、拷贝、graph 启动；我们的模块再怎么压也去不掉）+
**0.16 我们的计算图**（最多能省这么多）。即使省到零，TorchForce 的 0.16 ms 也已经超过 DHFR 一步 MD（0.14 ms）。

**3. 前向 vs 反向的 kernel 数**（`kernel_split.log`）：

| CV（DHFR） | 只前向 | 前向 + 反向 | 反向占比 |
|---|---|---|---|
| φ/ψ（2 个 torsion） | 46 | 185 | 75 % |
| coordination（900 对） | 41 | 104 | 61 % |
| alpharmsd（154 段） | 36 | 102 | 65 % |

大头在 autograd 反向。能压到多少，没试；能做的方向（都没做，见回复）：前向少发 kernel（buffer 预先存成运行 dtype、少一层
gather / zeros + index_copy 拼装）会连带减少反向；或者对简单 CV 手写解析力（`setOutputsForces`），绕开 autograd。

## 小改：少发 kernel（用户 2026-10-28 "可以"）

改动（只在 `backends/torch`，不改 CV / bias 语义；改前文件 `cvset.py.before_trim`、`biasset.py.before_trim`）：
- `cvset.py`：每个 point 都是单个原子（权重 1、无 unwrap）时，P 直接从 positions 一次 gather（不走 x → xe → ×w → zeros +
  index_add）；只有 RMSD / SS 块需要局部 x 时才 gather x。distance / angle / torsion 每批一次 gather，`Q[:,1:]-Q[:,:-1]`
  得到全部键向量，mic 一次，`unbind` 取出；只有一种几何 CV 且按声明顺序时直接返回，不拼 `s`。pair CV 的 5 个 float64
  buffer 各存一份 float32，不再每步 `.to()`。
- `biasset.py`：harmonic 的周期 wrap 用构造时算好的 `safe`（另存 float32）；全部周期时不做 where；`h_slot` 是恒等时不 gather；
  没有 wall 时不建 zeros。

kernel 数 / 次算力（DHFR，`kernel_split*.log`）：φ/ψ 185 → 114 → **101**；coordination 104 → 80；alpharmsd 102 → 92。

正确性：整个矩阵在改后重跑全过 —— fulda `(gpu or crash) and not plumed` 44 passed、181 `cpu and not crash and not gpu
and not plumed` 144 passed、181 `plumed` 49 passed（共 237 = 全部收集数；`tests/_out/matrix_2026-10-28_trim_*.log`）。

性能（fulda 5090，mixed，10 轮 × 2000 步，`run_trim/`；改前取 `run1/` 同脚本 17:03 的一轮，base 0.1414 vs 0.1416）：

| 额外开销 ms/step | DHFR 改前 → 改后 | Src 改前 → 改后 |
|---|---|---|
| 路径 A φ/ψ | 0.3210 → **0.2458** | 0.3176 → **0.2427** |
| 路径 B φ/ψ 2D 表 | 0.6191 → **0.4844** | 0.6294 → **0.4945** |
| 路径 A coordination（900 对） | 0.2866 → 0.2591 | 0.2831 → 0.2648 |
| 路径 A alpharmsd | 0.3189 → 0.3110 | 0.3436 → 0.3348 |
| 路径 A OPTIMAL RMSD | 1.3907 → 1.3729 | 1.4369 → 1.4245 |
| 平凡 TorchForce（下限） | 0.1609 | 0.1661 |

φ/ψ：我们计算图那一份从 0.160 降到 0.085 ms（−47 %，与 kernel 数 −45 % 一致，约 0.9 µs / kernel）；DHFR 吞吐 374 → 446 ns/day。
路径 B 两个 CV 各省一份，合计 −0.135 ms。alpharmsd / RMSD 的大头在 SecondaryBlock / MSDBlock 内部，这次没动，收益小。
剩下的：插件下限 0.16 ms 不变；alpharmsd、RMSD、coordination 自身的计算图没压。
