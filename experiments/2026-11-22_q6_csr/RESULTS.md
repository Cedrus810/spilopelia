# ost_geom_bias 0.8.9：Steinhardt 邻居表模式改用每中心 CSR（2026-11-22）

来由：`experiments/2026-11-20_cvgraph/profile_neighbor/RESULTS.md`（ncu：q6 在 list 模式下延迟受限，主因是逐字扫"中心 × 邻居"位图，
每中心 220 字）；用户 2026-11-20 对"要我先做第 1 项（位图换 CSR）吗？"答"做起来我们继续搞"。

## 改动（源码 `src/om_sampling/backends/molink/ost_geom_bias.cu`，头注释 0.8.9 段；0.8.8 源码备份 `ost_geom_bias_0.8.8.cu`）

- list 模式的 q~ 对：每步由邻居表建每中心 CSR（`stCsrCountKernel` 计数 → `stCsrScanKernel` 前缀和 → 同一 kernel 填充 → `stCsrSortKernel`
  每中心一个 warp，共享内存按名次排序 + 去重）；`stCentreKernel` / `stForceKernel` 遍历 CSR 行代替扫位图。建 CSR 时用 float 预筛
  （kernel 预筛半径再加 kStPreMargin），丢掉远超截断的对（邻居表里很多）。行升序 = 旧位图里置位的顺序，所以收进的对、顺序、加法都不变。
- q~ 位图和它的 kStMaskWords 上限去掉；LOCAL_Q 的 LOCAL 对仍用 0.8.5 的位图（没改）。
- 构建：`build_v1`（第一版，排序为每中心单线程插入排序，且没有建表预筛 → 排序 5.2 ms/步，作废）；**`build_v2` = 0.8.9**。`build/molink/` 没换（仍 0.8.7）。

## 验证（fulda RTX 5090，canna python）

| 项 | 结果 |
|---|---|
| `tests/molink/test_molink_steinhardt_nlist.py` / `test_molink_steinhardt.py` / `test_molink_local_q.py`（build_v2） | 12 / 16 / 11 passed（`v2_*.log`） |
| 0.8.8（`2026-11-20_cvgraph/build_v12`）vs 0.8.9（build_v2）逐位：DHFR q6 全部 7023 水氧、list 模式、MOLINK 力单独一个力组、κ = 1e5、crd + 3 个扰动帧（`diag_bitwise.py`） | 能量 4/4 逐位相同，力逐位相同（max\|dF\| = 0，非零力行 28092，max\|F\| = 67.5 kJ/mol/nm）（`run_bitwise.log`） |

## 计时（nsys，复杂负载 31 个 CV，`--no-metad --neighbor`，3000 步，跳过前 500 步，2499 步稳态；molink 的 `analyze_profile.py`）

| µs/步 | 0.8.8（`profile_neighbor/runs/20261120T195004`） | 0.8.9 v1 | **0.8.9 v2**（`nsys_v2/`） |
|---|---|---|---|
| 墙钟中位数 | 1082 | 5941 | **634** |
| stForceKernel | 446 | 180 | 170 |
| stCentreKernel | 258 | 91 | 69 |
| stMask / CSR 建表（count×2 + scan + sort） | 32 | 112 + ? + 5199 | 42 + 5 + 3 |
| q6 合计（含 stSum / stApply） | 745 | — | 约 299 |

剩下的大头：stForceKernel 170 µs（ncu 时每线程 162 寄存器、占用率 22%，改法②未做）、边界 float64 torch 读数（摊 361 µs/步，与模块无关）。
v1 的排序问题见上；v2 的建表预筛使每中心行数降到截断附近的十几个（推断，没打印行数）。

## 0.8.10：stForceKernel / stCentreKernel（2026-11-22，用户"可以 做stForceKernel试试"）

| 构建 | 改动 | 逐位 vs 0.8.8 | stForceKernel | stCentreKernel | 墙钟中位数 |
|---|---|---|---|---|---|
| v2（0.8.9） | CSR | 是 | 170 µs | 69 µs | 634 µs |
| v3 | stPairGradT 并入 Y_lm 循环（寄存器 sm_75/86/89 166 → 124/128/128，sm_120 164 → 128，无溢出） | 是 | 171 | 69 | 636 |
| v4_f1c1 / f2c2 / f4c4 / f8c8（只编 sm_120） | 每 warp 1 / 2 / 4 / 8 个中心（`OST_ST_FPW` / `OST_ST_CPW`），中心力改为逐对定点原子加 | 4/4 是 | 170 / 96 / 98 / 99 | 69 / 44 / 41 / 45 | 635 / 532 / 534 / 538 |
| **v5 = 0.8.10**（四个架构，默认 2 / 2） | 上两项 | 是 | **96** | **43** | **535** |

v5：Steinhardt 三个测试文件 12 / 16 / 11 passed（`v5_*.log`），逐位对拍 `run_check_v5.log`，nsys `nsys_v5/`。
读法：寄存器降了但单独不变快（CSR 之后占用率不是瓶颈）；每 warp 多放中心后 lane 填满才快——推断剩下的是 FP64 吞吐（没用 ncu 复核）。
每 warp 中心数只在 5090 上调过；2/4/8 差几 µs，单次计时、无误差；别的卡（11-13 2080 Ti 旧版最好是 4/4）没调。

## 换入 build/molink

- 04:04 换成 0.8.9（用户"可以"；0.8.7 备份 `build_molink_0.8.7_backup/`）：默认路径 `tests/molink` 18 个文件 185 passed（fulda，`default_molink/`）。
  同时把 `tests/molink/test_molink_groups.py` 中 `comb_arg [1]` 一条的期望改成"no nesting|cannot use itself as an argument"（0.8.8 起允许嵌套，自引用报后者）。
- 04:31 换成 0.8.10（用户"可以"；0.8.9 = `build_v2`，cmp 相同）：默认路径 `tests/molink` 18 个文件 185 passed（`default_molink_0810/`）。
