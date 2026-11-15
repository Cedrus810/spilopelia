# A6 第二步：local_q4 / local_q6（TorchForce 腿 + MOLINK ost_geom_bias 0.8.4）（2026-11-14）

方案：`docs/design_steinhardt.md` §6（施工前方案，2026-11-14 写；用户"好的继续做"）。**S2 用户定 (c)**（2026-11-14 "开工"，回答"S2 按 (c) 开工吗？"）。
GPU / CPU 测试都在 fulda 上跑（用户 2026-11-13 "181 再干别的。。。直接 fulda 直接 冒烟跑。。。"）；PLUMED 对拍在 181 上跑（plumed4dev 只能在 181 上用；用户 2026-11-14 "可以"，回答"可以在 181 上跑这个 PLUMED 对拍吗？"）。

**状态：正确性完成**（CPU 15、PLUMED 2、MOLINK 11 个新测试；整套 `tests/molink` 145 passed、`tests/torch_backend` 77 passed）。模块 0.8.4 在 `experiments/2026-11-13_steinhardt/build_v7/`；**`build/molink/` 已换成 0.8.4**（2026-11-14 18:42，用户"可以"，回答"要把 `build/molink/` 从 0.8.3 换成 0.8.4（v7）吗？"；0.8.3 备份 `experiments/2026-11-14_local_q/build_molink_0.8.3_backup/`，`cmp` 与 `build_v7` 相同；默认路径（ldr 构建，fulda）整套 `tests/molink` 127 passed、18 skipped（邻居表测试），`tests_molink_default.log`）。5090 计时完成（见"5090 计时"）。

## 语义（design_steinhardt §6）

q̃(i) 同 q4 / q6（§1.5：开关 σ，中心 × 邻居组）；LOCAL 对 = 中心组内部的对 i ≠ j（按原子编号），开关 σ′（`local_r0`、偶数 `local_nn`、必填 `local_cutoff_start` < `local_cutoff`，同 §1.1 的函数）；
**Q_loc = Σ_{i≠j} σ′_ij Re⟨q̃(i), q̃(j)⟩ / Σ_{i≠j} σ′_ij |q̃(i)| |q̃(j)|**（S2 = (c)），分母为 0 时值和梯度为 0。
Re⟨x, y⟩ = Re Σ_{m=−l..l} x*_m y_m = Re x_0 y_0 + 2 Σ_{m>0}(Re x_m Re y_m + Im x_m Im y_m)。
PLUMED 的逐原子 LOCAL_Q（单位向量 v_i = q̃(i)/|q̃(i)|）：s_i = Σ_j σ′_ij v_i·v_j / Σ_j σ′_ij；所有 |q̃| 相等、所有 Σ_j σ′ 相等时 Q_loc = PLUMED 的 MEAN。

## 实现

| 部分 | 做法 |
|---|---|
| spec / 选原子 | `local_q4`、`local_q6`：atoms、σ 参数同 q4 / q6，另加 4 个 `local_*` 参数；至少两个中心；q4 / q6 不接受 `local_*` |
| numpy 参考 | `cv/reference.py`：`steinhardt_vectors`（scipy `sph_harm_y`，完整 m = −l..l 复向量），`local_q_value`（全部有序对的矩阵形式）；`steinhardt_atoms` 改为调用它 |
| TorchForce 腿 | `SteinhardtBlock(..., local=(r0, nn, start, cutoff))`：中心 × 中心无序对（a < b，比值不变），O(N_A²)；\|q̃\| = 0 的梯度沿用已有的 `torch.where` 保护（次梯度 0） |
| MOLINK（0.8.4） | cv_kind 13 + `st_local = 1`，可选 key `st_local` / `st_lr0` / `st_lnn` / `st_lstart` / `st_lend`（没有 LOCAL CV 时组装器不发，旧模块照样能读）。`stLocalKernel`（每中心一个 warp，v6 的收集 / 压紧）：A_i = Σ_j σ′_ij q̃(j)、B_i = Σ_j σ′_ij \|q̃(j)\|；`stSumKernel`：N = Σ_i Re⟨q̃(i), A_i⟩、D = Σ_i \|q̃(i)\| B_i；力：经 q̃(i) 的余切 2(A_i − Q_loc B_i q̃(i)/\|q̃(i)\|)/D 走已有的 σ 对路径（`stPairGradT` 里 LOCAL 分支；q4 / q6 的算式没动），经 σ′_ij 的项 2(Re⟨q̃(i), q̃(j)⟩ − Q_loc \|q̃(i)\|\|q̃(j)\|)/D · dσ′/dr 作为力行里新的条目（e = st_ctot + ci）。LOCAL 对总是全部对（`st_list` 只管 σ 对）。无原子操作 |
| 组装器 | `runtime/molink_force.py`：`ST_KINDS` 加两种；`ST_LOCAL_KEYS`；`finish_config` 在没有 LOCAL CV 时去掉这些 key |

ptxas（sm_120，`ptxas_sm120_v7.log`）：stCentreKernel 54 寄存器、stLocalKernel 60、stSumKernel 40、stForceKernel 164，全部栈 0 B、无 spill。

## 结果

### CPU（fulda，`tests/torch_backend/test_steinhardt.py`，`tests_cpu_v1.log`：30 passed，其中新 15）

LOCAL 开关比 σ 远（σ cutoff 0.55、σ′ cutoff 0.70），所以有 \|q̃\| = 0 但有 LOCAL 邻居的中心。

| 检查 | 结果 |
|---|---|
| 值 / 梯度 vs numpy（三斜盒、按晶格平移；local_q4 一组、local_q6 一组、local_q6 两组重叠；plain / script / freeze） | 值在 1e4 eps 内；梯度对 Richardson 有限差分 max 2.5e-6（界 = 10 × Richardson 差 + 地板）；Q_loc 0.031–0.113 |
| 和 q6 不同（防止 LOCAL 分支悄悄算成 q6） | 差 > 1e-3 |
| 旋转 / 平移不变 | 1e4 eps 内 |
| fcc / bcc / sc 完美晶格 | Q_loc = 1（1 − Q_loc = 0.0） |
| 全体孤立 | 值 0、梯度 0 |
| spec 报错 | 缺 local_cutoff、local_nn 奇数、缺 local_r0、未知参数、只有一个中心、q6 带 local_* |

`tests/torch_backend` 整套：77 passed（`tests_torch_backend.log`）。

### PLUMED 对拍（181，plumed4dev，`tests/plumed_driver/test_local_q_plumed.py`，`tests_plumed_181_v1.log` / `_v2.log`）

PLUMED `Q<l>` + `LOCAL_Q<l> SPECIES=q`，两个开关都用 `SWITCH={CUSTOM …}`（同一个 §1.1 函数，D_MAX = cutoff，NOSTRETCH）；我们的 CV 用 PLUMED 自己的矩阵拼：
SUM(lq_cmap · lq_dpmat · q_norm ⊗ q_norm) / SUM(lq_cmap · q_norm ⊗ q_norm)，加 RESTRAINT；4 帧随机团簇（正交盒，按晶格平移，每个中心都有 σ 和 σ′ 邻居）。

| 用例 | Q_loc | Q_loc 差 | 逐原子 s_i 的 MEAN 差 | E 差 | F 差（\|F\| 上限） |
|---|---|---|---|---|---|
| local_q4 | 0.032–0.115 | 2.3e-14 | 1.4e-14 | 1.0e-12 | 2.3e-11（75.3） |
| local_q6 | 0.092–0.142 | 4.4e-14 | 3.1e-14 | 1.9e-12 | 4.0e-11（86.5） |

界 1e4 eps64 × 尺度。逐原子 s_i 也和 PLUMED 一致：单位向量点积、σ′、自身对的排除都和 PLUMED 相同。PLUMED 的力能经矩阵 SUM 反传，所以力也是独立对拍。
第一步的 q4 / q6 对拍（`steinhardt_atoms` 改写后）复跑：3 passed，数字与 11-13 逐位相同（`tests_plumed_181_v2.log`）。

### MOLINK（fulda，`build_v7`，`tests/molink/test_molink_local_q.py`，`tests_molink_local_v7c.log`：11 passed）

| 检查 | 结果 |
|---|---|
| DHFR（周期）：local_q6 覆盖 400 水氧；local_q4 = 离 300 个蛋白重原子最近的 200 个水氧 × 这些重原子（第 0 帧 6 / 200 个中心 \|q̃\| = 0）；同模块里还有 q6、coordination | MOLINK mixed / double vs TorchForce double：E 2.8e-5（界 1.2e-4），F 7.3e-4（界 3.0e-3）；读数 vs numpy 1.7e-14；5/5 逐位相同 |
| 跨晶胞面（三斜盒，8/8 帧被拆开） | E 4.8e-5（界 1.4e-4），F 1.8e-3（界 5.3e-3） |
| 边界（非周期、CUDA double、两条腿喂同样的 float32 坐标） | 成对 / 单个原子交替（4 个中心 \|q̃\| = 0 但有 LOCAL 邻居）：dE 0、dF 2.2e-6（界 2.0e-5）；全体孤立：值、力精确为 0 |
| 报错（6 条） + 不带 `st_local*` key 的 q6 配置照常建立 | 按原因字符串核对 |
| 邻居表模式（σ 对走 molink 表，LOCAL 对全部对）vs 全部对 | 12/12 逐位相同 |
| SegmentRunner 续跑（自由粒子、周期盒，local_q6 umbrella + schedule） | 位置、速度、colvar 逐位相同 |

第一次跑（`tests_molink_v7.log`）1 个失败：是测试里的断言，不是模块。当时 local_q4 的中心取 `water_o[400:600]`，离蛋白重原子远，192 / 200 个中心 \|q̃\| = 0，D 在多数帧上为 0、CV = 0（对拍本身在界内）。改成取最近的 200 个水氧后重跑。
（中间一次重跑 `tests_molink_local_v7b.log` 结果与第一次逐字相同：推断 fulda 在文件刚写完时 stat 到旧的 mtime，pytest 用了旧的缓存 pyc；删掉 pyc 后的 `v7c` 是正确的那次。未核实。）

### 回归

| 范围 | 结果 |
|---|---|
| 整套 `tests/molink`（fulda，build_v7 + molink np 构建） | **145 passed**（134 + 11），4 分 30 秒（`tests_molink_all_v7.log`） |
| 原有 Steinhardt / 邻居表测试（v7） | 25 passed；q4 / q6 的对拍数字与 v6 相同（`tests_molink_v7.log`） |

## 5090 计时（fulda，2026-11-14 18:08–18:22；用户 "可以"，回答"要跑这次 5090 计时吗？"）

`compare_lq.py`（`experiments/2026-11-13_steinhardt/compare_st.py` 的拷贝，加 lq6w500 / lq6w2000）/ `run_timing.sh timing`（PID 934888，`pids_fulda.txt`）；模块 `build_v7`（0.8.4），molink `np-20261110T155946`；
DHFR 23,558 原子、mixed，10 轮 × 2000 步，和同轮 base 配对相减，bootstrap 95 %。开跑前 fulda load 0.04、GPU 0 %、2 MiB；exit 0，进程已退出。base 0.1420 ms/步。
用例：local_q6 覆盖前 500 / 2000 个水氧（一组；σ 同 q6 用例，LOCAL 开关 r0 0.35、nn 8、cutoff 0.42 → 0.55 nm）；MOLINK q6 同轮作参照。
crd 上 bias 能量两条腿差：lq6w500 1.9e-5、lq6w2000 9.9e-7 kJ/mol。输出 `timing/`。

| 用例 | MOLINK 0.8.4 | TorchForce 路径 A（graphs 开） | 比 | 同轮 MOLINK q6（只有 q̃） |
|---|---|---|---|---|
| lq6w500 | **+0.0748** [0.0745, 0.0750] | +1.751 | 23× | +0.0453 |
| lq6w2000 | **+0.2642** [0.2640, 0.2644] | +36.88 | 140× | +0.1495 |

- LOCAL 部分（stLocalKernel + LOCAL 力条目）比 q6 多 +0.030 / +0.115 ms/步；lq6w2000 的总额外开销是 base 步长的 1.9 倍。
- q6 的数与 11-13 晚的 v6 计时一致（+0.0449 / +0.1493）。
- 没有 PLUMED 腿（`plumed_portable` 没有 symfunc；不重编）。

## 0.8.5（`build_v8`）：力每对只算一次 + LOCAL 邻居表（用户 2026-11-14 "可以都做一做"）

源码备份 `ost_geom_bias.cu.0.8.4_v7`；现在源码 = `build_v8`（自报 0.8.5）。**`build/molink/` 已换成 0.8.5**（2026-11-14 19:36，用户 2026-11-14 "就是 mollink  可以 换到最新的（最有效的版本 然后 我们  可以继续往下做  了"；0.8.4 备份 `build_molink_0.8.4_backup/`，`cmp` 与 `build_v8` 相同；默认路径（ldr 构建，fulda）整套 `tests/molink` 127 passed、21 skipped（邻居表测试），`tests_molink_default_v8.log`）。

| 改动 | 做法 |
|---|---|
| 力每对只算一次 | `stForceKernel` 改成每中心一个 warp（v6 收集 / 压紧），遍历它的 σ 邻居行和（LOCAL CV）它之后的 LOCAL 伙伴，每对的 dE/dr 只算一次，同时给两个原子：64 位定点（2^32，同 OpenMM 的力缓冲）整数原子加，和顺序无关 → 逐位可复现，list == all 仍成立；`stApplyKernel` 每原子转回 float 并清零。0.8.4 及以前是每原子一行、每对在中心行和伙伴行各算一遍。这改掉了 design_steinhardt §4 第 3 条 Claude 自己定的"不用原子加"，保留它要的逐位可复现 |
| LOCAL 邻居表 | list 模式下 LOCAL CV 另用 molink 表 `stl<CV>`（中心组自身，d_max = local_cutoff）：中心 × 中心位图（`stLMaskKernel`，两个方向），`stLocalKernel` 和力的 LOCAL 遍历读它 |
| 删掉的 | 转置位图（邻居行 × 中心）和 `stWordN`：只有按行的力 kernel 用它 |

**正确性（fulda）**

| 检查 | 结果 |
|---|---|
| v8 vs v7（`diag_v8.log`：q6w500 / q6w2000 / q4wp / lq6w500 / lq4wp × 两种模式 × crd + 5 扰动帧） | 能量全部逐位相同；力 max \|dF\| / max \|F\| ≤ 5.2e-8（float32 舍入量级：定点与 double 行求和的舍入不同）；v8 list == all 30/30 逐位 |
| 整套 `tests/molink`（v8 + molink np 构建） | **148 passed**（145 + 3 个 LOCAL 邻居表报错用例），3 分 14 秒（`tests_molink_all_v8.log`） |
| 同一组 Steinhardt / LOCAL / 邻居表测试的第一次（`tests_st_v8.log`） | 38 passed、1 failed：`test_list_equals_all_pairs` 报缺 `stl0` 表；整套回归里同一测试通过（12/12 逐位）。原因没有核实（`molink_force.py` 的 mtime 19:06:54 早于那次开跑 19:07:39，"读到旧缓存"解释不了） |

**5090 计时（fulda，2026-11-14 19:20–19:27；用户 "可以跑"）**：`run_timing_v78.sh`（PID 970396）→ `timing_v7/`、`timing_v8/`；`compare_lq.py` 只跑 MOLINK 腿，
DHFR mixed，10 轮 × 2000 步，和同轮 base 配对，bootstrap 95 %（区间宽度都 ≤ ±0.001 ms，见 json）。开跑前 load 0.00、GPU 0 %、2 MiB。base 0.142 ms/步。
新用例 lq6wall = local_q6 覆盖全部 7023 个水氧（σ 对、LOCAL 对各 4.9e7 个有序对）。crd 上 bias 能量：每个用例两种模式、两个构建全部逐位相同。
TorchForce 腿没跑（代码没变；lq6wall 按其 O(N²) 中间量估算超过 32 GB，未实测）。

| 用例 | v7 全部对 | v7 list | **v8 全部对** | v8 list | v8 / v7（全部对） |
|---|---|---|---|---|---|
| q6w500 | +0.0451 | +0.0566 | **+0.0387** | +0.0539 | 0.86 |
| q6w2000 | +0.1487 | +0.1519 | **+0.1234** | +0.1322 | 0.83 |
| q4wp | +0.0800 | +0.0804 | **+0.0571** | +0.0603 | 0.71 |
| lq6w500 | +0.0737 | +0.1002 | **+0.0692** | +0.0970 | 0.94 |
| lq6w2000 | +0.2644 | +0.2799 | **+0.2198** | +0.2431 | 0.83 |
| lq6wall | +1.963 | +1.850 | +1.446 | **+1.406** | 0.74 |

（ms/步。v7 的 list 只对 σ 对生效；v8 的 list 对 σ 对和 LOCAL 对都生效。）

- **力每对只算一次**：全部对模式下额外开销降 6–29 %（q4wp 最多，lq6w500 最少）。
- **LOCAL 邻居表**：500 / 2000 个中心时 list 比全部对慢（+0.028 / +0.023 ms，每步清零 + 建位图的固定开销）；7023 个中心时 list 比全部对快 2.8 %（1.406 vs 1.446）。和 σ 对的情况一样：float 预筛后全部对的收集已经便宜，这几个规模上邻居表的收益很小。默认仍全部对。
- lq6wall 的 +1.45 ms/步（base 步长的 10 倍）主要花在哪里：没 profile（可用 nsys，fulda 有）。

## 可挖：Steinhardt 大 N 的性能（挂钩；用户 2026-11-14："可以了 就这样。。。 暂时不用查性能 往下推 。。。但是继续 给这个留一个挂钩 说这里可以挖"）

现状（0.8.5，5090，全部对）：local_q6 覆盖全部 7023 个水氧 +1.45 ms/步（base 0.142 的 10 倍）；q6 2000 水氧 +0.123。**没有 profile**，不知道时间花在哪。
接手时的起点（以下方向是 Claude 推断，都没测）：
- 先用 nsys（fulda 有 `/usr/local/bin/nsys`；`experiments/2026-11-13_steinhardt/nsys_run.sh`、`prof_st.py` 可改用例）分出 stCentreKernel / stLocalKernel / stForceKernel / stApplyKernel 各自的时间；ncu 要 root（`run_ncu.sh`，用户 sudo）。
- 全部对的收集是 O(N_A N_B) 的 float 预筛（lq6wall 每步 σ、LOCAL 各 4.9e7 对，力 kernel 再各扫一遍）；邻居表只快 3 %，说明瓶颈可能不在收集，也可能是位图每步重建抵消了收益。
- 每中心一个 warp：7023 个 warp 各自串行扫 220 个 32 行块；FP64 工作在 5090 上是 1/64 速率。
- LOCAL 的 A_i、B_i 和力 kernel 的 LOCAL 遍历各扫一次中心对，可以考虑合并。

## 没做


- PLUMED 的 LOCAL SPECIESA / SPECIESB 形式（§6.2 L2）。

## 未确认（Claude 推断）

- (c) 的加权在实际成核 / 液体体系上和 PLUMED MEAN 差多少：没量化。
- LOCAL 对全部对在几千个中心时的耗时：没测。
