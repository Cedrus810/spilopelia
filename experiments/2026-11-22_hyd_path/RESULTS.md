# hydration / PATHMSD 的模块耗时（ost_geom_bias 0.8.11 → 0.8.12，2026-11-22）

用户：2026-11-22 "hydration和 pathmsd看看？"→ "q6 之后处理先处理这个" → "可以 继续"；J1（Jacobi → QCP）/ H1（撤回 hydration 拆分）"做"。
全部在 fulda RTX 5090、DHFR 复杂负载（31 个 CV，`--no-metad --neighbor`，nsys 3000 步跳过 500）上测；对拍用 `diag_bitwise.py`（MOLINK 力单独一个力组，
crd + 3 个扰动帧，κ × 1e4）。

## 改了什么、效果

| 构建 | 改动 | 对 0.8.10 | 结果（µs/步） |
|---|---|---|---|
| v1 | `pathKernel` 每条 path CV 一个 warp（exp / 系数在 lane 上，和在 lane 0 按帧号顺序）；hydration 拆成 `hydAtomKernel`（每溶剂原子一个 warp）+ `hydBlockKernel`（按 0.5.0 的顺序重建分块部分和） | 逐位相同（`run_check.log`） | pathKernel 12.6 → **3.1**；hydration 33+17+3 → 22.5+9.0+17+3（几乎没变） |
| v2 | hydration 列表模式跳过没有列入对的 32-溶质 tile | 逐位相同 | hydAtom 22.5 → 20.7 |
| msd 诊断变体（只编 sm_120，`msd_variants/`） | kMsdThreads 64 / 128；跳过 Jacobi（**数值错误，只用来计时**） | — | msdKernel 42.2 / 41.0 / **12.1**（0.8.10：42.8）→ Jacobi 约 30 µs |
| v3 | `jacobi4` / `rotation_q` 强制内联、展开、按名次稳定排序；msdKernel 部分和用编译期下标（栈 368 → 0 B，ssRmsdKernel 256 → 0 B） | 逐位相同（+ rmsd / gyrate / secondary 测试） | msdKernel 41.6（几乎没变：瓶颈是串行 FP64 sqrt / 除法，不是 local memory） |
| v4（0.8.12） | J1：QCP（`qcp_q0`，接近简并时回退 Jacobi；带转动项时仍 Jacobi）；H1：hydration 恢复 0.8.10 的 `hydKernel` | 只开 hyd：逐位相同；只开 path：力逐位、能量相对差 1.2e-15；全部：能量 2e-16、力 6e-16（相对） | msdKernel 42.8 → **15.8**，墙钟中位数 533 → **497.5** |
| **v5（0.8.12 定稿）** | QCP 回退阈值 1e-6 → 1e-4（见下） | 与 v4 相同：只开 hyd 逐位；只开 path 力逐位、能量 1.2e-15；全部能量 2e-16、力 6e-16（相对）（`run_check_v5.log`）；测试 rmsd 12、pathmsd 21、secondary 7、gyrate 4、hydration 12、hydration_nlist 8、cvgraph 14、api_nlist 1 passed | msdKernel **15.8**，pathKernel **3.1**，hydKernel 34.9（0.8.10 32.4，单次计时），墙钟中位数 533 → **499.9** |

hydration 拆分（v1 / v2）撤回的原因（H1）：只省约 4 µs，却要"溶剂数 × 溶质数 × 3"个 double 的临时显存（本负载约 43 MB）。事后数了一下：crd 上 r_off 内有溶质的水只有
124 / 7023 个，旧布局每 warp 最多 2 个活跃原子——原先"活跃原子在 warp 里串行"的推断不成立。hydKernel 剩下的 ~32 µs 花在哪不知道（没有 ncu）。

## QCP 的精度（`check_qcp_cpu.py`，同一算法的 numpy 版本对 numpy.linalg.eigh）

- 被接受的情形，特征向量误差约随 1/间隙² 增长，与牛顿迭代的停止条件无关。
- 阈值 1e-6 |M|_F⁶：最小间隙 0.01 时误差到 2.7e-12、0.003 时 1e-11（`check_qcp_cpu.log`）——0.8.12 v4 注释里"≲ 1e-13"的说法因此不对，已改。
- **阈值 1e-4（v5 采用）**：间隙 ≤ ~0.03 回退 Jacobi；被接受的最大误差 1.6e-13（同批 eigh 3.3e-14）；随机 RMSD 关键矩阵 99.9 % 被接受、最大误差 2.4e-14（`check_qcp_cpu_1e-4.log`）。
