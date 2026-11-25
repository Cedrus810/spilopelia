# Steinhardt Q4 / Q6（+ LOCAL_Q）：语义与实施方案（A6，2026-11-13；施工前方案）

**状态**：方案定稿（第二步 LOCAL_Q 的方案见 §6，S2 用户 2026-11-14 定为 (c)；**11-14 正确性完成**：TorchForce 腿 + 模块 0.8.4，证据 `experiments/2026-11-14_local_q/RESULTS.md`；5090：local_q6 500 / 2000 水氧 MOLINK +0.075 / +0.264 ms/步 vs TorchForce +1.75 / +36.9）；Q4 / Q6（第一步）2026-11-13 正确性基本完成，证据 `experiments/2026-11-13_steinhardt/RESULTS.md`（整套回归没跑完、5090 没测、邻居表模式和 LOCAL_Q 没做）。**11-13 晚更新**：§4 第 4 条邻居表模式已实现（0.8.3，list == all 逐位）并做了性能修复（`build_v6`），整套 `tests/molink` 134 passed、5090 已测；LOCAL_Q 仍没做。**S1 用户 2026-11-13 定为 (b)**（原话："b/c 都是比a 合理的吧（ 问题是 PBC 不能 救过来吗"，Claude 答 PBC 只防盒子边界的假零邻居、管不了真的零邻居后问"那就按 (b) 开工吗？"，用户："b"）。用户 2026-11-13："可以   施工前改文档。。。 然后 开始准备开干"（回答"要我先写 A6 的语义方案吗？对照 PLUMED 源码写进 contract 草案和 design_molink_leg.md，只写文档，不写代码"）。
第 3 节 S1 要用户定；其余是 Claude 按 PLUMED 源码、contract 和已有用户决定定的，理由写在表里。Atlas 位置：A6（`spilopelia_GPU_CV_Atlas_2026-11-10.md` §3.6、P1-c）。

## 必读

| 文件 | 为什么读 |
|---|---|
| `docs/physics_contract.md` §1、§1.1、§7 | 点 / PBC 约定、§1.1 开关函数（本方案沿用）、MOLINK 腿已实现的内容 |
| `docs/design_molink_leg.md` §3、§3.2 | 验证模板、A6 在路线里的位置、模块版本号规则（升小数点后第二位） |
| `/home/ruigengji/molink/docs/NEIGHBOR_LIST_DESIGN.md` §2.1–§2.3 | 邻居表接口；用户 11-10 定的"CV 必须声明 d_max、开关函数在 d_max 处值和导数都平滑到 0" |
| `experiments/2026-11-11_molink_neighbor_hydration/RESULTS.md` | 邻居表模式与全部对逐位相同的做法（位图），本方案照搬 |
| PLUMED 2.10 源码 `src/symfunc/Steinhardt.cpp`、`SphericalHarmonic.cpp`、`CoordinationNumbers.cpp`、`LocalSteinhardt.cpp` | 语义出处（第 1 节逐条给行号） |

## 0. 用户原话

- 2026-11-10（molink 窗口记录，`NEIGHBOR_LIST_DESIGN.md` §0）："问题是大于cutoff 没有意义啊"；"对啊 cv里面 好多力直接没了 你算了啥"；"dmax  设计 100埃没意义啊"。
- 2026-11-13："我邻居 的 molink 不是已经 给你写好了吗？"（是：A6 不等 molink）；"可以   施工前改文档。。。 然后 开始准备开干"。

## 1. PLUMED 2.10 算的是什么（2026-11-13 读源码）

记号：中心原子 i ∈ A，邻居 j ∈ B（`SPECIES` 时 A = B，不含 j = i；`SPECIESA/B` 时两组），r_ij = x_j − x_i（最小镜像），σ_ij = 开关函数。

| 量 | PLUMED 的定义 | 出处 |
|---|---|---|
| 接触矩阵 | `CONTACT_MATRIX GROUP=… COMPONENTS`：σ_ij 和向量分量 x, y, z；开关默认 RATIONAL（`R_0` 必填、`D_0` 0、`NN` 6、`MM` 0 = 2·NN），或 `SWITCH={…}` | `CoordinationNumbers.cpp:109`、`:149`（`expandMatrix`） |
| 球谐 | `SPHERICAL_HARMONIC`：σ_ij · Y_lm(r̂_ij)，Y_lm = N_lm · P_l^{(m)}(cos θ) · ((x + iy)/r)^m，N_lm = (−1)^m √((2l+1)(l−m)!/(4π(l+m)!))（m ≥ 0；−m 由 Y_{l,−m} = (−1)^m Y*_lm 给出）；σ < ε 的对直接跳过（贡献 0） | `SphericalHarmonic.cpp:92`、`:172`、`:233` |
| 未归一向量 | q̃_lm(i) = Σ_j σ_ij Y_lm(r̂_ij)（`_sp`），配位数 n_i = Σ_j σ_ij（`_denom`） | `Steinhardt.cpp:337`、`:338` |
| Q_l(i) | **Q_l(i) = √(Σ_{m=−l..l} \|q̃_lm(i)\|²) / n_i**（`_norm` / `_denom`）。没有 Steinhardt 原文 / Atlas §3.6 里的 √(4π/(2l+1)) 因子 | `Steinhardt.cpp:381`、`:383` |
| 标量 | 每个中心原子一个 Q_l(i)；`MEAN` / `SUM` / `LESS_THAN` 等由 `expandFunctions` 加上 | `Steinhardt.cpp` 末尾 |
| n_i = 0 | 0/0：PLUMED 不处理（`CUSTOM FUNC=x/y`） | `Steinhardt.cpp:383` |
| LOCAL_Q_l(i) | **实现**：先把 q̃(i) 拉直成 2(2l+1) 个实数并除以 \|q̃(i)\|（单位向量 v_i，`_vecs`），s_i = Σ_j σ′_ij (v_i · v_j) / Σ_j σ′_ij，σ′ 是 LOCAL_Q 自己的 `SWITCH`。v_i · v_j = Re Σ_m q̃*_lm(i) q̃_lm(j) / (\|q̃(i)\| \|q̃(j)\|)。**PLUMED 文档公式写的是 q_lm = q̃_lm / n_i 的点积，和实现不同**；我们按实现 | `LocalSteinhardt.cpp:359`、`:382`、`:460`、`:471` |
| 模块 | `symfunc` 是 **Default-off** 模块：默认构建里没有 Q4 / Q6 / LOCAL_Q | `src/symfunc/module.type` |

## 2. 我们的选择（Claude 定，理由在右栏）

| # | 选择 | 理由 |
|---|---|---|
| C1 | CV 种类 `q4`、`q6`（标量，见 C5）、`local_q4`、`local_q6`；`l` 只做 4、6（Atlas A6 范围）；Q1 / Q3 只差多项式系数，以后要再加 | Atlas §3.6 / P1-c；PLUMED 同名 |
| C2 | 原子：`species`（一组，i ≠ j）或 `species_a` + `species_b`（两组；两组重叠时同一原子的自身对不算） | PLUMED `SPECIES` / `SPECIESA/B` |
| C3 | 开关函数 = contract §1.1（`1/(1+(r/r0)^nn)` × quintic taper，`cutoff_start < cutoff`），**cutoff 必填** | 邻居表要求 σ 在 d_max 处值和导数都平滑到 0（用户 11-10）；和 coordination 同一个函数。和 PLUMED RATIONAL + D_MAX（stretch）不是同一个函数；PLUMED 对拍时用 `SWITCH={CUSTOM …}` 写出同一个函数（hydration 11-10 的做法） |
| C4 | 归一化照 PLUMED（不乘 √(4π/(2l+1))）；Y_lm 用 PLUMED 的符号约定 | contract 以 PLUMED 为准；Q_l 只用到模，符号不影响值 |
| C5 | 标量输出：见 S1（n_i = 0 怎么办决定了取平均的方式） | — |
| C6 | 输出非周期、无量纲；PBC：每对单独最小镜像（§1 的约定） | 同 §1.1 |
| C7 | TorchForce 腿（`backends/torch/`）也实现，固定全部 A × B 对 | PathAMolink 的 §5.5 读数、colvar、Sidecar 样本都走 TorchForce 腿的 float64 读数图，没有它 MOLINK 腿也跑不起来；同时它是对拍参照 |
| C8 | 先做 Q4 / Q6，LOCAL_Q 作为同一 A6 的第二步 | LOCAL_Q 的梯度要经过邻居的 v_j（二阶邻域），先把 Q 的值 / 力做稳 |

## 3. 要用户定的

| # | 问题 | 选项 | 建议 |
|---|---|---|---|
| **S1（已定：(b)）** | 有中心原子没有邻居（n_i = 0）时怎么办。PLUMED 是 0/0 = NaN；对加 bias 来说，NaN 会直接把力和轨迹弄坏 | (a) **照 PLUMED**：CV = (1/N_A) Σ_i Q_l(i)；任何 n_i = 0 都是 NaN，读数时报错停下（像 `CV_OUTSIDE_GRID`），但两次读数之间的力已经是 NaN。另外 n_i → 0 时 Q_l(i) 不趋于 0：只剩一个邻居时 Q_l(i) = √((2l+1)/4π)，邻居离开 cutoff 的瞬间跳到 NaN，CV 不连续。(b) **按配位数加权平均**：CV = Σ_i \|q̃(i)\| / Σ_i n_i（= Σ_i n_i Q_l(i) / Σ_i n_i）；邻居离开时连续、平滑，只有全体孤立才 0/0；所有 n_i 相同时等于 PLUMED 的 MEAN，否则不同（是新定义）。(c) **正则化**：Q_l(i) = \|q̃(i)\| / (n_i + ε)，ε 由用户给；配位好的原子上和 PLUMED 只差 O(ε/n_i) | **(b)**：不引入新参数，加 bias 时连续；和 PLUMED 的差别可以精确说明（加权 vs 等权）。PLUMED 对拍时我们另外输出 PLUMED 的等权 MEAN 做数值对照（只在测试里） |

LOCAL_Q 的单位向量 v_i 在 \|q̃(i)\| = 0 时同样无定义；S1 定了之后按同一思路处理（第二步再写）。

## 4. 实现计划（S1 定为 (b) 时；版本 0.8.2）

**TorchForce 腿（参照，C7）**：新 `backends/torch/steinhardt.py`，固定 A × B 对，float64；σ 用 §1.1；Y_lm 直接用 PLUMED 的多项式 + 复数幂形式；q̃_lm 只算 m ≥ 0（\|q̃_{l,−m}\| = \|q̃_lm\|，Σ_m \|q̃_m\|² = \|q̃_0\|² + 2 Σ_{m>0} \|q̃_m\|²）；梯度走 autograd；不用 `.detach()`（contract §1.2）。numpy 参考：`cv/reference.py` 里独立写一份（用 `scipy.special.sph_harm` 之外的显式公式也行，二者对拍）。

**MOLINK 腿（ost_geom_bias 0.8.2）**：
1. `stKernel`：每个中心原子一个 warp，lane 按 32 个邻居一块遍历 B（list 模式时先查位图，整块为空就跳过）；每对算 σ、dσ/dr²、Y_lm（m = 0..l，实 / 虚部）；q̃_lm 和 n_i 用固定的 shuffle 树求和；写每个中心的 q̃(i)（2(l+1) 个 double）、n_i、\|q̃(i)\|。
2. 值：一个 block 按固定顺序求 Σ_i \|q̃(i)\| 和 Σ_i n_i，CV = 比值；dE/dCV 由 geomBiasKernel 给出（和其它 sum CV 一样）。
3. 力：dCV/dq̃_lm(i) = (∂CV/∂\|q̃(i)\|) · q̃_lm(i)/\|q̃(i)\|，dCV/dn_i = −CV / Σn。对 (i, j)，力穿过 σ_ij 和 Y_lm(r̂_ij)；中心原子 i 上的力在第 1 步的 warp 里按固定顺序累加；邻居 j 上的力由第二个 kernel（每个邻居原子一个 warp，按中心顺序遍历，用第 1 步存下的每中心量重算对项）收集。不用原子加，逐位可复现（同 hydSoluteKernel 的思路）。**0.8.5 改为**每对只算一次、64 位定点整数原子加（和顺序无关，仍逐位可复现、list == all），见 `experiments/2026-11-14_local_q/RESULTS.md`。
4. 邻居表：可选 `steinhardt_neighbor_list`（默认关；**0.8.9（2026-11-22）起 q~ 对改用每中心 CSR，位图只留给 LOCAL 对**，与 0.8.8 逐位相同，`experiments/2026-11-22_q6_csr/RESULTS.md`），表 = `st<CV 编号>`（A，B，d_max = cutoff）；位图 + "不在表里的对 σ 精确为 0"，和全部对逐位相同（同 0.7.0 hydration 的论证；位图大小 N_A·N_B/8 字节，超过上限时 create 报错，不悄悄截断）。
5. LOCAL_Q（第二步）：在第 1 步的每中心 q̃ 之上再遍历一次邻居对。

## 5. 验证（design_molink_leg §3 模板 + Atlas §6.1）

| # | 检查 |
|---|---|
| V1 | Y_lm：TorchScript / numpy 显式公式 vs 已知值（z 轴、xy 平面、随机方向），\|Y\|² 求和规则 Σ_m \|Y_lm\|² = (2l+1)/4π |
| V2 | 旋转不变性：整体旋转 / 平移 / 晶格镜像，CV 不变（舍入级） |
| V3 | 理想晶格：fcc / bcc / sc 的 Q4 / Q6 与文献值一致（换算掉 √(4π/(2l+1)) 因子后） |
| V4 | 有限差分：TorchForce 腿 double；邻居跨过 cutoff_start / cutoff、共线、重合点附近 |
| V5 | MOLINK vs TorchForce double（mixed / double），界 = 3 × TorchForce 自己 mixed vs double + 1e3 eps；确定性 5/5；list 模式与全部对逐位相同 |
| V6 | PLUMED 对照（181，`plumed4dev`）：用 `SWITCH={CUSTOM …}` 对拍 PLUMED 的 per-atom Q_l 和 MEAN、LOCAL_Q。**2026-11-13 实测 `plumed4dev` 有 symfunc**：20 个随机点上 `Q6 … MEAN` 和 `LOCAL_Q6 … MEAN` 都 rc 0 并输出数值（`experiments/2026-11-13_steinhardt/probe*.dat/.log`） |
| V7 | 报错路径、SegmentRunner 续跑（自由粒子：DHFR 上续跑对所有后端都不逐位，见 STATUS） |
| V8 | 5090 计时（要用户点头用 fulda）。**PLUMED 计时做不了**：2026-11-13 实测 `plumed_portable`（fulda 能用的那份）报 `Action "Q6" is not known … module "symfunc"`（`probe_portable.log`）；按用户 11-10 的决定不重编 PLUMED，只比 TorchForce 和 MOLINK |

## 6. 第二步：LOCAL_Q4 / LOCAL_Q6（2026-11-14 写，施工前方案；用户 2026-11-14 "好的继续做"）

### 6.1 PLUMED 2.10 算的是什么（2026-11-14 读源码）

| 量 | PLUMED | 出处 |
|---|---|---|
| 输入 | `LOCAL_Q6 SPECIES=<Q6 的 label> SWITCH={…}`：用那个 Q6 已算好的每原子 q̃(i)（`_sp`，用 Q6 自己的开关和邻居组）和 \|q̃(i)\|（`_norm`） | `LocalSteinhardt.cpp:359` |
| 单位向量 | v_i = q̃(i) / \|q̃(i)\|，拉直成 2(2l+1) 个实数；\|q̃(i)\| = 0 时 0/0，不处理 | `:382`（`FUNC=x/y`） |
| 对 | LOCAL 自己的开关 σ′ 在 Q6 的**中心组内部**建 `CONTACT_MATRIX GROUP=`（Q6 用 SPECIESA / B 时就是 SPECIESA 那组）；距离 < ε 的对权重 0（自身对） | `:387`；`adjmat/ContactMatrix.cpp:121` |
| 点积 | v_i · v_j = Re Σ_{m=−l..l} q̃*_lm(i) q̃_lm(j) / (\|q̃(i)\| \|q̃(j)\|) | `:389` |
| 逐原子值 | s_i = Σ_j σ′_ij (v_i · v_j) / Σ_j σ′_ij；Σ_j σ′_ij = 0 时 0/0，不处理；`MEAN` 等由 `expandFunctions` 加 | `:460`、`:469`、`:471` |
| 文档公式 | 文档写的是 q_lm = q̃_lm / n_i 的点积（不是单位向量）；**实现用单位向量**，我们按实现（同 §1 表最后一行） | 文件头 PLUMEDOC |
| LOCAL 的 SPECIESA / SPECIESB 形式 | 两个 Q 动作各给一组向量。【只读了源码，没跑】只给一个 B 标签时 `_nmatB` 用的是 **A** 的 `_norm`（`:428`），看起来是笔误；第一版不支持这种形式 | `:428`–`:456` |

`plumed4dev`（181）有 `LOCAL_Q6`：11-13 的 `probe_lq.dat` 在 20 个随机点上 rc 0、有数值输出（`experiments/2026-11-13_steinhardt/probe_lq.log`）。

### 6.2 我们的选择（Claude 定）

| # | 选择 | 理由 |
|---|---|---|
| L1 | CV 种类 `local_q4`、`local_q6`：atoms 与 `q4` / `q6` 相同 = (中心,) 或 (中心, 邻居)；q̃(i) 照 §1.5 用开关 σ（`r0`、`nn`、`cutoff_start`、`cutoff`）对邻居组求；**LOCAL 对 = 中心组内部的对 i ≠ j（按原子编号）**，开关 σ′ 用另一组参数 `local_r0`、`local_nn`、`local_cutoff_start`、`local_cutoff`（同 §1.1 的函数，cutoff 必填） | PLUMED 的 `SPECIES=<Q label>` + `CONTACT_MATRIX GROUP=`；σ′ 也要在 cutoff 处值和导数平滑到 0（邻居表约定，用户 11-10） |
| L2 | 不做 PLUMED LOCAL 的 SPECIESA / SPECIESB 形式 | PLUMED 那段源码看起来有笔误（6.1 末行），没有可信的对照 |
| L3 | 点积按 PLUMED 实现（单位向量），不按文档公式 | 同 §2 C4：contract 以 PLUMED 实现为准 |
| L4 | TorchForce 腿也实现（固定全部对），先做 TorchForce 腿 + numpy + PLUMED 对拍，再做 MOLINK | 同 §2 C7 |

### 6.3 要用户定的

| # | 问题 | 选项 | 建议 |
|---|---|---|---|
| **S2（已定：(c)，用户 2026-11-14 "开工"，回答"S2 按 (c) 开工吗？"）** | 整体标量怎么取，以及 \|q̃(i)\| = 0 / 没有 LOCAL 邻居时怎么办。PLUMED 有两处 0/0：v_i（\|q̃(i)\| = 0）和 s_i（Σ_j σ′_ij = 0）| (a) **照 PLUMED**：CV = (1/N) Σ_i s_i；两处 0/0 都是 NaN，最后一个 LOCAL 邻居离开时 s_i 从 v_i·v_j 跳到 NaN（同 S1 (a) 的问题）。(b) **按 LOCAL 对加权**（S1 (b) 的直接类比）：CV = Σ_{i≠j} σ′_ij (v_i·v_j) / Σ_{i≠j} σ′_ij；LOCAL 邻居离开时连续。但 v_i 的方向在 \|q̃(i)\| → 0 时没有定义：一个中心的 σ 邻居都走了、σ′ 邻居还在（σ′ 比 σ 远，或邻居组 ≠ 中心组）时，力 ∝ 1/\|q̃(i)\| 发散，\|q̃(i)\| = 0 时只能人为令该项为 0（不连续）。(c) **按 σ′ \|q̃(i)\| \|q̃(j)\| 加权**：CV = Σ_{i≠j} σ′_ij Re⟨q̃(i), q̃(j)⟩ / Σ_{i≠j} σ′_ij \|q̃(i)\| \|q̃(j)\|；值在 [−1, 1]，处处连续，梯度有界（分母只含 \|q̃\|，同 S1 (b) 已接受的 \|q̃(i)\|），只有全部权重为 0 时 0/0（令为 0，同 §1.5）；所有 \|q̃\| 相等时 = (b)，再加上所有 Σ_j σ′ 相等时 = PLUMED MEAN。代价：\|q̃(i)\| 小的中心（配位少、无序）权重也小，和"每个原子一票"的意思不同 | **(c)**：唯一处处连续、梯度有界、不加新参数的；和 PLUMED 的差别能精确说明。若你更看重"每个原子 / 每对一票"，(b) 加"\|q̃(i)\| = 0 的项令为 0"也能做，但要接受上面那个发散 |

### 6.4 实现计划（S2 = (c)；模块 0.8.4）

记 q̃ 为每中心的复向量（m ≥ 0 存，m < 0 用 \|·\| 对称和 Re⟨a, b⟩ = Re a_0 b_0* + 2 Σ_{m>0} Re a_m b_m*）。以 (c) 为例：N = Σ_i Re⟨q̃(i), A_i⟩，D = Σ_i \|q̃(i)\| B_i，A_i = Σ_{j≠i} σ′_ij q̃(j)，B_i = Σ_{j≠i} σ′_ij \|q̃(j)\|，CV = N / D。

1. TorchForce 腿：`SteinhardtBlock` 加 LOCAL 分支（中心 × 中心全部对，O(N_A²)）；numpy 参考独立写一份。
2. MOLINK：stCentreKernel 不变（q̃）；新 `stLocalKernel`（每中心一个 warp，沿用 v6 的收集 / 压紧）求 A_i、B_i；`stSumKernel` 求 N、D、CV；力分两部分：(i) 经 q̃(i)：dCV/dq̃(i) = 2 (A_i − CV B_i q̃(i)/\|q̃(i)\|) / D，作为每中心的余切向量喂给现有的 σ 对力路径（`stPairGradT` 改成读每中心余切，而不是现在写死的 q̃/(\|q̃\| S_n)）；(ii) 经 σ′_ij：dCV/dσ′_ij = 2 (Re⟨q̃(i), q̃(j)⟩ − CV \|q̃(i)\| \|q̃(j)\|) / D，作为力行里新的 LOCAL 条目。仍无原子操作、固定顺序。
3. 邻居表：LOCAL 对也可走 molink 表（中心组自身，d_max = local_cutoff），同 0.8.3 的位图做法；第一版可先只做全部对。

### 6.5 验证

| # | 检查 |
|---|---|
| L-V1 | numpy vs TorchScript：值、Richardson 有限差分梯度；旋转 / 平移 / 晶格像不变；全体孤立 → 0 |
| L-V2 | 理想晶格：fcc / bcc 完美晶格上 v_i 全相同 → CV = 1（舍入级） |
| L-V3 | PLUMED（181，`plumed4dev`）：同一开关（`SWITCH={CUSTOM …}`）对拍逐原子 s_i 和 MEAN；我们的 CV 用 PLUMED 输出的 `_sp` / `_norm` 拼出同一个加权和比 |
| L-V4 | MOLINK vs TorchForce（mixed / double），确定性；有 LOCAL 邻居但 \|q̃\| 很小的边界情形 |
| L-V5 | 续跑（自由粒子）；5090 计时（fulda） |

## 未确认（Claude 推断）

- 位图上限和"每中心一个 warp"的布局在几万个中心时的耗时：没测。
- S1 (b) 在常见用法（液体 / 成核）里和 PLUMED MEAN 的差别大小：没量化。
