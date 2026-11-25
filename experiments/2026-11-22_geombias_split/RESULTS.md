# geomBiasKernel 开销拆分（2026-11-22，fulda RTX 5090，模块 0.8.14 候选）

来由：消融 / 1120-04 的 nsys 显示 PTP1B C3 / C5 上 MOLINK 的大头是 geomBiasKernel（`<<<1, 1>>>` 单线程，72 / 140 µs）；用户 2026-11-22 "好了 我回来 了 继续"（接 Claude 问"要我接着给 geomBiasKernel 加分段计时…吗"）。
做法：不改 kernel，从 `layer_C5.yaml` 取 CV 子集做 8 个变体（`make_variants.py`），每个 nsys 3,000 步（`run_split.sh base`，`base/<变体>/kernels.txt`）。

| 变体 | 内容 | geomBiasKernel µs/步 | 增量 | 每项 |
|---|---|---|---|---|
| v1 | C1（dwpd、rwpd） | 6.5 | — | — |
| v2 | + 6 个 PDFG torsion | 39.7 | +33.2 | **5.5 µs / torsion** |
| v3 | + 12 个 trig 行 | 60.5 | +20.8 | **1.7 µs / trig 行** |
| v4（= C2） | + 2 个 Q266 χ（torsion） | 72.1 | +11.6 | 5.8 µs / torsion |
| v5（= C3） | + 796 接触、α3–α6 coordination | 71.7 | 0 | pair 在别的 kernel |
| v6 | C3 + cvpath s / z（10 帧 × 5 参数） | 138.7 | +67.0 | **33.5 µs / path** |
| v7 | C3 + pathmsd s / z | 72.4 | +0.7 | MSD 在 msdKernel |
| v8（= C5） | 全部 | 139.8 | | |

整步（wall/step 中位数）：v1 192.5 → v8 386.5 µs。

## 结论

geomBiasKernel 的时间几乎全在单线程里**串行**做的 FP64 超越函数链：每个 torsion（atan2、sqrt、除法、梯度）约 5.5 µs，每个 trig 行（前向 cos + 链式 sin）约 1.7 µs，每条 cvpath（10 帧的 D_i、exp、梯度两遍）约 33 µs；这些彼此独立（同一层内），却排在一个线程里一个接一个算。接触、pathmsd 不在这个 kernel 里，几乎不加时间。

## 0.8.15：geomBiasKernel 并行化（用户 2026-11-22 "可以"）

改法（`src/om_sampling/backends/molink/ost_geom_bias.cu`，0.8.14 源码备份 `ost_geom_bias_0.8.14.cu`，构建 `build_v3`）：一个 block 64 线程；原子加载、每个 CV 的几何、每层组合行的行函数（cos / sin / pow）及其反向因子、CVPATH（一个 warp 一条 path，lane 分帧）、按原子的力累加并行；所有求和与链式累加仍在一个线程上按 0.8.14 的顺序做。

逐位核对（fulda，`bitwise.py`，8 个变体 × 5 个扰动构型，mixed，group 能量与力）：0.8.15 与 0.8.14 **全部逐位相同**（含 trig、cvpath、接触、pathmsd、水合）。

回归：`tests/molink` 全部 20 个文件（默认路径，`OM_ES_MOLINK_MODULES=build_v3`）全过（`tests/*.log`）；这次单个文件 70–540 s，比上午慢 7–10 倍——当时测试进程 CPU 1–10%、GPU 0%、内核 `rpciod` 在忙，是 NFS 读写等待，不是模块。

nsys 拆分对比（`v3/`，3,000 步，µs/步）：

| 变体 | geomBiasKernel 0.8.14 → 0.8.15 | 整步 wall/step 中位数 0.8.14 → 0.8.15 |
|---|---|---|
| v1 C1 | 6.5 → 6.7 | 192.5 → 193.6 |
| v2 + 6 torsion | 39.7 → 16.5 | 226.5 → 203.1 |
| v3 + 12 trig | 60.5 → 26.0 | 247.7 → 213.0 |
| v4 = C2 | 72.1 → 27.6 | 259.1 → 214.6 |
| v5 = C3 | 71.7 → 27.7 | 269.7 → 226.1 |
| v6 C3 + cvpath | 138.7 → 34.8 | 338.0 → 232.4 |
| v7 C3 + pathmsd | 72.4 → 28.0 | 275.4 → 230.0 |
| v8 = C5 | 139.8 → 35.3 | 386.5 → 282.0（−27%） |

剩下的约 28 µs（C2 / C3）：一个 torsion 本身的串行链（~10 µs，6 个并行后只剩一条）、一层 trig 行（~10 µs）、线程 0 上按顺序的能量项与链式累加；要再降得放开求和顺序（不再逐位），没做。
