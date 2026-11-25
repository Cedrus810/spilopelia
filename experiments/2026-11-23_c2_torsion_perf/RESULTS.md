# geomBiasKernel 再提速：模块 0.8.16 候选（2026-11-23，181 RTX 2080 Ti）

来由：molink 11-23 的 M-D 示范（molink `experiments/2026-11-23_md2_torsion/RESULTS.md` §2b，molink 报告，本窗口没核实）显示，PTP1B C2 新增的 20 个 CV（8 个 torsion + 12 个 trig 行）在 5090 上每步附加：我们的 ost_geom_bias 0.8.15 是 +19.1 µs，KERNELCRAFT 融合是 +8.2 µs。用户 11-23 "好了 你可以做加速线路"。

## 1. 拆分（0.8.15，nsys，3,000 步）

变体（`make_variants.py`，κ = 1 冻结谐振，中心同 layer_C5）：`t8` = 8 个 torsion；`c2_20` = 8 个 torsion + 12 个 trig 行。

- `base/`：0.8.15 的 geomBiasKernel，t8 24.9 µs/步，c2_20 39.4 µs/步。另有 MOLINK 插件的 `gatherKernel` 约 20 µs、`scatterKernel` 约 5.5 µs；不加偏置的 OpenMM 里没有这两个 kernel（`base/openmm_c2`），所以它们是插件固定开销，KERNELCRAFT 走同一个 MOLINKForce，也要付。
- 整步：OpenMM base 494.6 µs，加 0.8.15 后 522.8 µs。MOLINK 三个 kernel 合计 66 µs，GPU busy 只多 34 µs，说明在 2080 Ti 上和 OpenMM 的 kernel 有重叠。

各阶段周期（诊断版 `diag/`：线程 0 在各阶段边界读 clock64，2,000 次调用平均；c2_20 合计约 74.7k 周期，对应 nsys 的 39 µs）：

| 阶段 | t8 | c2_20 |
|---|---|---|
| 载入原子 | 2.4k | 2.4k |
| CV 几何（torsion） | 15.1k | 16.1k |
| 组合层（cos / sin） | 0.9k | 9.9k |
| 反向因子 | 1.3k | 2.8k |
| **线程 0：能量项 + 链式** | 14.2k | **27.3k（36%）** |
| 按原子算力 | 12.0k | 16.1k（22%） |

## 2. 改法（`src/om_sampling/backends/molink/ost_geom_bias.cu`，0.8.16 候选；0.8.15 源码备份 `ost_geom_bias_0.8.15.cu`）

目标是与 0.8.15 逐位相同：求和顺序不变，乘加的形状不变。

1. **能量项**：每项的折回、floor、除法、幂在各自的线程上算，存下 0.8.15 里 `e += A*B`、`dEds += C*D` 的操作数（原来是加一个商的地方，D = 1）；线程 0 按项的顺序只做乘加。
2. **链式行**：每层先在各行的线程上算出乘积 dE/ds_cv·coef·pow，线程 0 再按行的顺序做 `+= 乘积 * tr`；CVPATH 行不变。
3. **按原子算力**：create 时为每个点建好 (CV, 槽位) 列表（`fa_off` / `fa_ca`，先按 CV、再按槽位升序，和 0.8.15 的扫描顺序一致），kernel 只循环自己的条目。
4. **torsion**：warp 0 算全部 CV，torsion 只算角度；warp 1 每个 lane 算一个 torsion 的完整梯度。梯度不依赖角度，所以 atan2 链和梯度里的除法分在两个 warp 上并行；表达式和 0.8.15 相同。
   第一版（v2 / v3）把角度任务和梯度任务混在同一个 warp 里，而且每个点一个任务，结果是 warp 内分支被串行化，反而更慢（c2_20 30.6 µs）。
5. **trig 行**：前向那一遍用一次 `sincos` 同时得到值和反向因子，反向那一遍跳过 trig 行。依据：sm_75 上随机抽 1e7 个 FP64 参数，`sincos` 和分开调用的 `sin`、`cos` 0 处不一致（`sincos/t.cu`）；sm_120 上没测。

GeomParams 增加约 0.4 KB（仍在 32,764 字节上限内，有 static_assert）。

## 3. 逐位核对（181，mixed，group 31 的能量和力，每个变体 5 个扰动构型）

- `bitwise.py`（11-22 的 8 个变体 v1_C1 … v8_C5，含 trig、cvpath、接触、pathmsd、水合）：0.8.16 候选的 v1 / v2 / v3 / v4 各版本与 0.8.15 **全部逐位相同**。
- `bitwise_extra.py`（新写）：上墙 / 下墙（指数 2 和 4，墙生效，能量 860–1,300 kJ/mol），以及两层嵌套 combine：**全部逐位相同**。
- 日志 `bw_0816v*.log`、`bwx_0816v*.log`，数据 `bw*_*.npz`。

## 4. 计时（181 RTX 2080 Ti，nsys 3,000 步，geomBiasKernel µs/步）

| 版本 | t8 | c2_20 |
|---|---|---|
| 0.8.15（base） | 24.9 | 39.4 |
| v1（1–3 项） | 17.6 | 27.8 |
| v3（再加 torsion 按点拆分 + sincos） | 22.3 | 30.6 |
| **v4（torsion 改成按 warp 拆分）** | **16.6** | **24.4（−38%）** |

2080 Ti 上整步 wall/step 中位数没变（v4 c2_20 和 base 都在 523–527 µs 之间）：MOLINK 的 kernel 和 OpenMM 的 kernel 重叠，geomBias 不在关键路径上。真实收益要在 5090 上测（单步约 208 µs，molink 量的 +19.1 µs 就是在那张卡上）。

## 5. 待做

- ~~`tests/molink` 全量回归~~ **完成**：v4，181，默认路径，**208 passed**，17 分 05 秒，17:44 结束，`regress_v4.log`。
- 5090 上测每步附加（与 0.8.15 和 KERNELCRAFT 同一套对照），fulda 和 molink 轮流用。
- 换进 `build/molink/` 要等用户说"可以"。

## 6. 5090 结果（molink 代跑，2026-11-23 17:52–17:53，fulda）

用户 11-23："你俩 谁交都行 我要下班 回家再说  181 马上跑别的项目"。molink 窗口用自己的 `ptp1b_c2.py` 原样重跑，只把 ost 那一路设成 `OM_ES_MOLINK_MODULES=build_v4`；`run.txt` 记录的加载路径是 `…/build_v4/libost_geom_bias.so`（本窗口读过）。结果记在 molink `experiments/2026-11-23_md2_torsion/RESULTS.md` §2c，下面是那里的数，不是本窗口自己测的。

PTP1B C2 那 20 个 CV，base 中位数 207.0 µs/步，10 轮 × 2000 步，95% bootstrap 区间，每步附加：

| 实现 | ost = 0.8.16 候选 | §2b（ost = 0.8.15） |
|---|---|---|
| **ost_geom_bias** | **+12.1 [11.9, 12.3]** | +19.1 [18.8, 19.3] |
| KERNELCRAFT 融合 | +9.3 [9.2, 9.4] | +8.2 [8.0, 8.5] |
| KERNELCRAFT 不融合 | +103.5 | +102.4 |
| OpenMM 原生 | +439.7 | +439.0 |

- 正确性全部 PASS；KERNELCRAFT 融合与 0.8.16 能量差 8.9e-16、力完全相同。
- 5090 上每步附加少 7.0 µs（−37%），和 KERNELCRAFT 融合的差距从约 11 µs 缩到约 3 µs。
- KERNELCRAFT 融合这次比 §2b 高 1.1 µs，代码和计划都没变，是两次运行之间的差别，原因没查。

