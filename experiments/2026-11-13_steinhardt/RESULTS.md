# A6：Steinhardt q4 / q6（TorchForce 腿 + MOLINK ost_geom_bias 0.8.2，cv_kind 13）（2026-11-13，181 / 2080 Ti）

方案：`docs/design_steinhardt.md`（施工前方案；用户 2026-11-13 "可以   施工前改文档。。。 然后 开始准备开干"；S1 用户定 "b" = 按配位数加权平均）。语义：contract §1.5。

**更新（2026-11-13 晚，性能修复收尾）：源码 0.8.3 = `build_v6/`（压紧 + l 模板化，见末节"v5 / v6"）；fulda 整套 `tests/molink` 134 passed；5090 全部对模式 q6w500 / q6w2000 / q4wp +0.045 / +0.149 / +0.080 ms/步（v1 +0.169 / +1.203 / +0.621）。**`build/molink/` 已换成 0.8.3 = `build_v6`**（2026-11-13 23:52，用户 "可以"，回答"要把 `build/molink/` 从 0.8.1 换成 0.8.3（v6）吗？"；0.8.1 备份在 `build_molink_0.8.1_backup/`，`cmp` 与 `build_v6/` 相同；换后默认路径（旧 molink 构建 `ldr-20261104T163859`，`run_tests_default.sh`，fulda）整套 `tests/molink` **117 passed、17 skipped**（两个邻居表测试文件 8 + 9，旧构建没有 `addNeighborList`），`run_fulda_default/tests_molink_default.log`）。下面是当时的记录。**

**状态：正确性完成（181）；整套 `tests/molink` 124 passed、1 个偶发失败（见"回归"；中途查出并绕开了 OpenMM 建 Context 失败时的显存泄漏）。**5090 计时完成（见"5090 计时"）。`build/molink/` 没换（仍是 0.8.1），新模块在 `build_v1/`。LOCAL_Q4 / LOCAL_Q6 没做（方案第二步）。

## 语义（contract §1.5）

中心 i、邻居 j ≠ i（按原子编号），r_ij = x_j − x_i（CV 用 PBC 时最小镜像），σ = §1.1 开关函数，cutoff 必填（cutoff 外值和梯度精确为 0）；
q̃_lm(i) = Σ_j σ_ij Y_lm(r̂_ij)（PLUMED 的 Y_lm：N_lm · d^m P_l / du^m · ((x + iy)/r)^m，即带 Condon–Shortley 相位的正交归一 Y_lm），n_i = Σ_j σ_ij；
**CV = Σ_i \|q̃(i)\| / Σ_i n_i**（全体孤立时为 0，梯度 0）。PLUMED 的逐原子 Q_l(i) = \|q̃(i)\| / n_i；所有 n_i 相同时 CV = PLUMED MEAN。

## 实现

| 部分 | 做法 |
|---|---|
| spec / 选原子 | `q4`、`q6`：atoms = (中心,) 或 (中心, 邻居)；`r0`、偶数 `nn`、`cutoff_start` < `cutoff`（必填）；组内不许重复；至少一对非自身对 |
| numpy 参考 | `cv/reference.py` `steinhardt_atoms` / `steinhardt_value`：`scipy.special.sph_harm_y`（和 TorchScript / 模块的导数多项式写法是两条独立路线） |
| TorchForce 腿 | `backends/torch/steinhardt.py` `SteinhardtBlock`：固定的全部 A × B 对（O(N_A N_B)），float64；只算 m ≥ 0；u 和 w 的幂次表 × 系数矩阵用 matmul（见下"第一次跑"）；`\|q̃\| = 0`、n = 0、重合点用安全输入的 `torch.where` |
| MOLINK（0.8.2） | `stCentreKernel`（每中心一个 warp：q̃、n、\|q̃\|）、`stSumKernel`（每 CV 一个 block，值写 pair_s）；geomBiasKernel 之后 `stForceKernel`：**每个原子一行**（它在所有 Steinhardt CV 里作为中心 / 邻居的条目按顺序排在这一行），用存下的每中心 q̃ 重算每对的 dE/dr，每个原子只由一个 warp 写一次；cutoff 外的对直接跳过；Y_lm 的多项式表在 create 时由 host 算（Legendre 递推）；无原子操作 |
| 组装器 | `runtime/molink_force.py` `ST_KINDS`、`_st_entries` |

ptxas（sm_75，`ptxas_sm75.log`，拆成单个力 kernel 之前那版）：stCentreKernel 58 寄存器、栈 232 B；stSumKernel 62；力 kernel 92–94、栈 112 B；PairParams 22 KB（< 32 KB）。

## 结果

### CPU（`tests/torch_backend/test_steinhardt.py`，`tests_torch_cpu_v2.log`：15 passed）

| 检查 | 结果 |
|---|---|
| Y_lm 表 vs scipy（l = 4、6，随机方向 + 两极 + 赤道） | ≤ 1.4e-15 |
| 值 / 梯度 vs numpy（三斜盒、原子按晶格平移、有孤立中心；q4 一组、q6 一组、q6 两组重叠） | 值在 1e4 eps 内；梯度对 Richardson 有限差分：max 9.3e-7（界 = 10 × Richardson 差 + 地板），plain / script / freeze 三种模块都过 |
| 旋转 / 平移不变 | 1e4 eps 内 |
| 理想晶格（只取第一壳层，乘 √(4π/(2l+1)) 换成标准写法） | fcc Q4 0.190941 / Q6 0.574524，bcc 0.509175 / 0.628539，sc 0.763763 / 0.353553（文献 0.19094 / 0.57452、0.50918 / 0.62854、0.76376 / 0.35355） |
| 全体孤立 | 值 0、梯度 0 |
| spec 报错 | 缺 cutoff、nn 奇数、未知参数、没有非自身对 |

### PLUMED 对拍（181，`plumed4dev`，`tests/plumed_driver/test_steinhardt_plumed.py`，`tests_plumed_181_v1.log`：3 passed）

PLUMED `Q4` / `Q6` + `SWITCH={CUSTOM …}`（同一个开关函数，D_MAX = cutoff，NOSTRETCH），我们的 CV = PLUMED 自己的 `SUM(q_norm) / SUM(q_denom)`，加 RESTRAINT；
4 帧随机团簇（正交盒、按晶格平移，每个中心都有邻居）。

| 用例 | Q | PLUMED vs 我们：Q | 逐原子 Q 的 MEAN | E | F（\|F\| 上限） |
|---|---|---|---|---|---|
| q4 一组 | 0.26–0.30 | 5.1e-15 | 2.2e-15 | 2.2e-13 | 1.3e-11（16.9） |
| q6 一组 | 0.33–0.37 | 2.2e-15 | 2.2e-15 | 1.9e-13 | 2.7e-11（24.6） |
| q6 两组（不相交） | 0.40–0.49 | 1.2e-14 | 8.3e-15 | 1.7e-12 | 1.6e-10（152） |

界 = 1e4 eps64 × 尺度（同 `test_plumed.py`）。PLUMED 的逐原子定义（MEAN）和我们的 numpy 逐原子值也一致，说明 Y_lm、归一化、开关函数都和 PLUMED 相同。

### MOLINK（181，`tests/molink/test_molink_steinhardt.py`，`tests_st_181_v1c.log`：16 passed）

| 检查 | 结果 |
|---|---|
| DHFR（周期）：q6 覆盖 400 个水氧（一组）、q4 = 200 个水氧 × 300 个蛋白重原子（第 0 帧 193 / 200 个中心孤立）、coordination | MOLINK mixed / double vs TorchForce double：E 5.5e-5（界 1.3e-4），F 4.9e-4（界 2.1e-3）；读数 vs numpy 1.3e-14；5/5 逐位相同 |
| 跨晶胞面（三斜盒，8/8 帧被拆开；q6 一组 + q4 两组重叠） | E 8.7e-6（界 2.6e-5），F 4.4e-4（界 1.3e-3） |
| 边界情形（非周期、CUDA double、两条腿喂同样的 float32 坐标） | 部分孤立：dE 1.1e-14（界 4.0e-12），dF 7.1e-7（界 2·eps32·max\|F\| = 7.3e-6）；全体孤立：值、力精确为 0 |
| 报错（12 条） | 每条按原因字符串核对 |
| SegmentRunner 续跑（自由粒子、周期盒，q6 umbrella + schedule） | 位置、速度、colvar 逐位相同 |

### 第一次跑的问题（都已修）

1. **TorchForce 腿在 CUDA 上（周期体系）报 `too many resources requested for launch`**（`tests_st_181_v1.log`）。推断是 TorchScript 把 mic + Horner 多项式 + 复数幂的整串逐元素运算融成了一个太大的 kernel（非周期那组能过）。改成"幂次表 @ 系数矩阵"的 matmul（数学相同，matmul 不参与融合），CPU 15 个测试重跑照样通过，CUDA 上不再报错。原因没有更细地核实（没看融合后的 kernel）。
2. **MOLINK 的力有数据竞争**（`tests_st_181_v1b.log`：跨晶胞面那组 E 对、F 差 3.6）：第一版两个力 kernel 都是"每个中心 / 每个邻居行一个 warp、直接 `forces += `"，同一原子出现在两个 CV（或同一 CV 的两个角色）时，同一个 kernel 里两个 warp 同时写同一原子。DHFR 那组两个 CV 的原子不重叠，没暴露。
   改成按原子去重的一行（`stForceKernel`），只改了这一处后 F 差 4.4e-4（界内），"部分孤立"那组 dF 也从 1.8e-6 降到 7.1e-7。

## 回归

`tests/torch_backend`：62 passed（`tests_torch_backend_181.log`）。

整个 `tests/molink`（`build_v1` + molink `np-20261110T155946`）：

| 轮 | 机器 | 结果 | 说明 |
|---|---|---|---|
| 1 | 181 | 109 passed、16 failed（`tests_molink_all_181_v1.log`） | 3 个是预期内的旧测试（拿 `cv_kind 13` 当"不存在的种类"，已改成 14 / "0..13"）；13 个 `No compatible CUDA device is available` |
| 2 | fulda（用户 2026-11-13 "5090跑"；PID 786876，19:07–19:11，GPU 开跑前空闲） | 108 passed、17 failed（`run_fulda/tests_molink_all_fulda_v1.log`） | 17 个全是 `No compatible CUDA device`，GPU 是空的 |
| 3 | 181（修了下面的泄漏之后） | **124 passed、1 failed**（`tests_molink_all_181_v1b.log`） | 失败的是 `test_molink_eabf.py::test_eabf_2d_sidecar_resume_bitwise`（续跑后位置差 1e-8 级）；单独重跑 3/3 通过（`tests_eabf2d_rerun_181.log`）；原因没查，以前的回归里没见过 |

**第 1、2 轮失败的原因：OpenMM 8.5.2 在 CUDA 上建 Context 失败时漏掉 CUDA context**（每次约 158 MiB）。
第 1 轮时 Claude 把原因说成"181 的 GPU 被别的窗口的 benchmark（PID 3919399，kernelcraft）占着"，**这是错的**：第 2 轮 fulda 是空的也一样失败。核实：
- `diag_leak.py` / `.log`：同一进程里 12 次 create 失败的 MOLINK Context，显存 4 → 1902 MiB（每次 +158 MiB）；之后 12 次成功建立并删除的 Context，不再增长；
- `diag_leak_openmm.py` / `.log`（对照，不经过 MOLINK）：表达式写错的 `CustomExternalForce`，8 次失败同样每次 +158 MiB → 是 OpenMM 本身的行为，不是模块或 molink 插件；
- `diag_leak_reference.py` / `.log`：同样的失败配置在 Reference 平台上，报错文字相同，首次 160 MiB 之后不再增长。

各测试文件的 create-error 测试共有几十个，各建一个故意失败的 Context，Steinhardt 又加了 12 个，累计越过了界线，后面的测试就建不了 Context。
修法：`test_molink_rmsd._module_context`、`test_molink_pairs._module_context`、`test_molink_secondary.test_create_errors` 的 helper 改在 Reference 平台上建（注释写了原因）；`test_molink_hydration_nlist` 的 3 个邻居表报错仍在 CUDA 上（没核实 Reference 上是否同样报错）。
第 1 轮时 181 上确实同时有那个 kernelcraft benchmark 在跑，本窗口的回归可能干扰了它的计时。

## 计时脚本冒烟（181，2080 Ti，2 轮 × 200 步，只用来跑通脚本，不作性能结论）

`compare_st.py` / `run_compare.sh`（照 11-11 `compare_path.py`；用例 q6w500 / q6w2000 = q6 覆盖前 500 / 2000 个水氧（一组，全部对 2.5e5 / 4e6），
q4wp = 2000 个水氧作中心 × 1268 个蛋白重原子作邻居；腿 TorchForce 路径 A（graphs 开）、MOLINK；没有 PLUMED 腿）。
- `smoke_181/`：q6w500 两条腿建起来了（crd 上 bias 能量 87.0919418 vs 87.0919246），**TorchForce 的 q6w2000 显存不够**（CUDA graph 捕获时 OOM：PyTorch 已占 5.7 GB + graph 私有池 3.2 GB，2080 Ti 11 GB）——TorchForce 腿是全部 A × B 对、O(N_A N_B) 显存，预期内。
- `smoke_181b/`（`--only torchA_q4wp_g1 molinkA_q6w2000 molinkA_q4wp`，exit 0）：q4wp 两条腿 bias 能量差 9.4e-7 kJ/mol。
- TorchForce q6w2000 和 q6w500 走同一段代码，只是更大，留给 5090（用户 2026-11-13 "那么你就直接上5090"）。

## 5090 计时（fulda，2026-11-13 19:33–19:52；用户："那么你就直接上5090"）

`run_compare.sh run_fulda_timing --rounds 10 --steps 2000`（PID 798260，`pids_fulda.txt`；模块 `build_v1/`，molink `np-20261110T155946`）；DHFR 23,558 原子、mixed，
10 轮 × 2000 步，和同轮 base 配对相减，bootstrap 95 %。开跑前 fulda load 0.00、GPU 0 %、2 MiB；exit 0，跑完进程已退出。base 0.1420 ms/步。
crd 上 bias 能量两条腿差：q6w500 1.7e-5、q6w2000 1.6e-6、q4wp 9.4e-7 kJ/mol。输出 `run_fulda_timing/`。

每步额外开销（ms/步）：

| 用例 | 对数 | MOLINK | TorchForce 路径 A（graphs 开） | 比 |
|---|---|---|---|---|
| q6w500（500 水氧，一组） | 2.5e5 | **+0.169** [0.166, 0.171] | +1.409 | 8.4× |
| q6w2000（2000 水氧，一组） | 4.0e6 | **+1.203** [1.197, 1.211] | +32.71 | 27× |
| q4wp（2000 水氧 × 1268 蛋白重原子） | 2.5e6 | **+0.621** [0.618, 0.624] | +14.92 | 24× |

- 没有 PLUMED 腿（`plumed_portable` 没有 symfunc；不重编 PLUMED）。
- 绝对开销仍然大：q6w2000 MOLINK 每步 +1.2 ms，是 base 步长的 8.5 倍。原因是全部对模式：每步把 4e6 对都看一遍（cutoff 外的对只做距离判断），力那一步又按"每原子一行"把对重算一遍。cutoff（0.42 nm）内的对只占极少数，邻居表模式（`docs/design_steinhardt.md` §4 第 4 条，hydration 0.7.0 的做法）预计能大幅降低；没有实测。
- TorchForce 腿 O(N_A N_B) 显存：q6w2000 在 2080 Ti 上放不下（见冒烟），5090 上能跑。

## 邻居表模式（0.8.3，用户 2026-11-13 "可以"）与性能排查（"量清楚 然后（看看能不能修一修？"）——v2–v4（收尾见下节 v5 / v6）

源码现为 0.8.3 = `build_v4/`（各中间版本源码备份 `ost_geom_bias.cu.0.8.2`、`.0.8.3_v2`、`.0.8.3_v3`）。`build/molink/` 仍是 0.8.1。

| 构建 | 改动 | 验证 |
|---|---|---|
| v2 | `st_list`：molink 表 `st<CV>`（组不相交：A = 中心、B = 邻居；重叠：A = 并集、B 空）→ 位图（中心 × 邻居行，两个方向都置位）→ 跳过未置位行 | `tests/molink/test_molink_steinhardt_nlist.py`（新，9 个）+ `test_molink_steinhardt.py`：25 passed；DHFR list == all 24/24 逐位，轨迹 10/10，路径 B 10/10，续跑逐位；整套 `tests/molink` **134 passed**（`tests_molink_all_181_v2.log`） |
| v3 | 加转置位图（邻居行 × 中心），邻居一侧也按 32 整字跳过 | 25 passed（`tests_nlist_181_v3.log`）；**没变快**（q6w2000 list +3.53 vs v2 +3.57 ms/步，181 冒烟 `smoke_181d`） |
| v4 | 每对先做 float 预筛（`stNear`：cutoff + 1e-3 nm），通过才走 double 精确路径 | v3 vs v4 在 3 用例 × 2 模式 × 6 帧上 **36/36 逐位相同**（`diag_prefilter.log`）；**v4 没跑测试套件、没跑整套回归、没上 5090** |

181 nsys（q6w2000 list，`nsys_181/`、`nsys_181_v4/`，µs/步）：stCentreKernel 940 → **279**，stForceKernel 2746 → **1361**；v4 下 list 和 all 一样快（269 / 1357）。
`diag_words.log`：q6w2000 表里每中心 34 行、41.7 % 的 32 行字非空，cutoff 内每中心只有 2.6 行；q4wp 2.9 % 非空（所以 list 模式对 q4wp 快 3 倍）。

ncu（v4，用户用 sudo 跑 `run_ncu.sh list`；本机和 fulda 都 `RmProfilingAdminOnly: 1`，Claude 自己跑不了；报告 `ncu_181/q6w2000_list.ncu-repz`，摘要 `q6w2000_list_details_claude.csv`）：

| | stCentreKernel | stForceKernel |
|---|---|---|
| 最忙流水线 | FP64 64 % | FP64 67 % |
| 每 warp 平均活跃线程 | 11.5 / 32 | 9.4 / 32 |
| local memory 占 L1TEX 扇区 | 57 % | 20 % |
| 每条指令平均等 L1TEX | 22.6 周期 | 29.2 周期 |
| 寄存器 / 理论占用率 | 60 / 100 % | 94 / 62.5 % |

（`run_ncu.sh` 末尾导出 csv 那步因报告后缀是 `.ncu-repz` 失败；csv 是 Claude 之后从 `.ncu-repz` 导出的。）

**当时的下一步方案（已按下节实施，(3) 没做）**：仍全 double——(1) 压紧：float 预筛通过的行按行号顺序压进 warp 共享缓冲区，满 32 再让 32 个 lane 同时算（去掉一 lane 干活、31 个陪跑）；两种模式压出的序列相同，list == all 仍应逐位，但和 v4 比求和顺序变、数值舍入级不同（靠对 TorchForce 的对拍验）；(2) `stYlm` / `stPairGrad` / 累加按 l = 4 / 6 模板化、循环展开，数组留在寄存器（去掉 local memory）；(3) 可选：力 kernel 现在每对在中心、邻居两侧各算一遍。

5090 只有 v1（全部对，未加预筛）的计时（上面"5090 计时"一节）。

## v5 / v6：压紧 + l 模板化（2026-11-13 晚；收尾）

计划：上面的方案 (1)(2)，全 double。源码备份 `ost_geom_bias.cu.0.8.3_v4`、`.0.8.3_v5`；现在的源码 = `build_v6/`（自报 0.8.3）。

| 改动 | 做法 |
|---|---|
| 压紧 | stCentreKernel / stForceKernel：收集阶段每轮 32 行（一个 mask 字，warp 内一致，整字为 0 就跳过），通过位图 + float 预筛的对用 ballot + 前缀 popcount 按行号顺序写进每 warp 64 项的环形缓冲；攒满 32 项后 32 个 lane 各算一对（double 精确判 cutoff、开关、Y_lm / 对梯度），写进共享内存；再由 lane v 把第 v 项按缓冲顺序依次加到该中心 / 该行的累加器上 |
| 求和顺序 | 每个中心 / 每行 = 它的对按收集顺序从左到右相加（中心：邻居行升序；力行：条目顺序，再按行 / 中心升序），**与批的切分、每 warp 放几个中心无关**；预筛通过但精确判在 cutoff 外的对不加。cutoff 内的对的集合和顺序在两种模式下相同 → list == all 仍逐位。和 v4（shuffle 树）比是舍入级不同 |
| l 模板化 | `stYlmT<L, GRAD>`、`stPairGradT<L>`（L = 4 / 6，循环全展开）：ptxas sm_75 两个 kernel 栈 0 B、无 spill（v4：232 B / 112 B）；stForceKernel 164 寄存器、stCentreKernel 66（`ptxas_sm75_v5.log`，那时每 warp 8 个） |
| 每 warp 几个中心 / 行、收集展开 | 编译期常量 `OST_ST_CPW` / `OST_ST_RPW` / `OST_ST_UNROLL`（`build_explore.sh` 覆盖）。按下面 5090 的数定为 1 / 1 / 1 |

**正确性**

| 检查 | 结果 |
|---|---|
| Steinhardt 测试（`test_molink_steinhardt.py` + `_nlist.py`） | 181 v5（8 / 8 / 1）25 passed（`tests_nlist_181_v5.log`）；fulda x4_4_u4 25 passed（`run_fulda_v5/tests_x4_4_u4.log`） |
| v5 vs v4（181，3 用例 × 两种模式 × crd + 5 扰动帧，`diag_v5.log`） | 力逐位相同（float 输出把 double 舍入差吃掉了），能量差 ≤ 2.1e-14（量级 10–90 kJ/mol）；v5 list == all 18/18 逐位 |
| v6 vs x4_4_u4（fulda，同样的帧，`run_fulda_v6/diag_v6.log`） | 能量、力全部逐位相同（核对"与每 warp 几个中心、展开无关"）；v6 list == all 18/18 逐位 |
| 整套 `tests/molink`，v6（fulda，用户 "fulda 跑起来"） | **134 passed**，3 分 05 秒（`run_fulda_v6/tests_molink_all.log`） |

**选每 warp 几个：nsys（q6w2000，`prof_st.py`，100 + 300 步，µs/步，单次、无误差，只用来选配置）**

181 / 2080 Ti（`nsys_181_<tag>/`，`kern_table.py`）：

| 构建（CPW_RPW，展开） | centre list / all | force list / all |
|---|---|---|
| v4 | 279 / 269 | 1361 / 1357 |
| x1_1 | 184 / 203 | 371 / 374 |
| x2_2 | 172 / 212 | 329 / 392 |
| x4_4 | 165 / 205 | 323 / 395 |
| v5 = 8_8 | 247 / 324 | 498 / 625 |
| x16_16 | 482 / 570 | 972 / 1120 |

fulda / RTX 5090（用户 2026-11-13 "181 再干别的。。。直接 fulda 直接 冒烟跑。。。"；`run_fulda_v5/`、`nsys_fulda_<tag>/`）：

| 构建 | centre list / all | force list / all |
|---|---|---|
| v4 | 101 / 90 | 392 / 376 |
| **x1_1_u1** | **39 / 50** | **89 / 103** |
| x2_2_u4 | 54 / 69 | 120 / 147 |
| x4_4_u1 | 88 / 118 | 197 / 231 |
| x4_4_u4 | 91 / 117 | 200 / 243 |
| x8_8_u4 | 172 / 219 | 394 / 475 |

收益主要来自去掉 local memory + 中心内部压紧；跨中心攒批在 5090 上反而慢（每 warp 8 个比 v4 还慢），收集展开没有作用（x4_4 u1 ≈ u4）。所以 v6 = 1 / 1 / 1。原因推断见"未确认"。

**5090 计时（fulda，2026-11-13 23:19–23:21，`run_fulda_v6/timing_v4`、`timing_v6`；`compare_st.py`，DHFR mixed，10 轮 × 2000 步，和同轮 base 配对，bootstrap 95 %；只跑 MOLINK 腿：TorchForce 腿代码没改，用 19:33 那次的数）**

开跑前 fulda load 0.22–0.99、GPU 0 %、2 MiB。base 0.1417 / 0.1419 ms/步。两种模式在 crd 上 bias 能量逐位相同（两轮都是）。

| 用例 | v1（19:33） | v4 全部对 / list | **v6 全部对** | v6 list | TorchForce（19:33） |
|---|---|---|---|---|---|
| q6w500 | +0.169 | +0.125 / +0.147 | **+0.0449** [0.0447, 0.0451] | +0.0561 [0.0558, 0.0563] | +1.409 |
| q6w2000 | +1.203 | +0.470 / +0.508 | **+0.1493** [0.1492, 0.1494] | +0.1516 [0.1514, 0.1517] | +32.71 |
| q4wp | +0.621 | +0.120 / +0.131 | **+0.0801** [0.0798, 0.0805] | +0.0807 [0.0803, 0.0810] | +14.92 |

- v6 / v1：3.8× / 8.1× / 7.8×；对 TorchForce 31× / 219× / 186×。q6w2000 的额外开销从 base 步长的 8.5 倍降到 1.05 倍。
- **v6 里邻居表模式不比全部对快**（略慢 0.002–0.011 ms/步）：float 预筛之后全部对的收集已经便宜，list 还要每步清零 + 建位图。默认仍是全部对（`steinhardt_neighbor_list=False`）。
- 计时脚本选构建的变量第一次叫 `BUILD`：conda 的编译器激活脚本会改写 `$BUILD`，两轮都因找不到模块在几秒内退出；改名 `ST_BUILD` 后重跑（`run_compare.sh`），上表是重跑的数。

## 没做

- `test_eabf_2d_sidecar_resume_bitwise` 偶发失败的原因。
- LOCAL_Q4 / LOCAL_Q6（第二步）。
- 方案 (3)（力 kernel 每对在中心、邻居两侧各算一遍）：没做。

## 未确认（Claude 推断）

- TorchScript 融合 kernel 资源超限的具体原因（见上）。
- 全部对模式在大 N（几千个中心）上的耗时：没测；TorchForce 腿 O(N_A N_B) 的显存在 N 几千时会很大。
- 每 warp 放多个中心变慢的原因：推断是 warp 总数少了（2000 个中心 / 8 = 250 个 warp，5090 有 170 个 SM），收集阶段的串行全局读延迟藏不住；没用 ncu 核实。
- v6 剩下的时间花在哪：没 profile（ncu 要用户 sudo）。
