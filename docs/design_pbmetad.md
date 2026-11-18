# PBMetaD(并行偏置 MetaD):设计方案(2026-11-18;PB1–PB5 已定;第一版已实现,§8 实现后修订)

**状态(2026-11-18):用户已定 PB1–PB5(2026-11-18,全部按建议,见 §5)。第一版已实现并通过 PB-V1–V3(TorchForce 腿、单 walker;`experiments/2026-11-18_pbmetad/RESULTS.md`,contract §5.1b);实现中核对源码后的勘误与修订见 §8(用户 2026-11-18:"可以 然后你revise 一下")。** 背景:用户 2026-11-18 核对 PLUMED 官方定义后定的
方法优先级——PBMetaD 优先,OPES_METAD_EXPLORE 第二,VES 下一阶段,OPES_EXPANDED 长期;路线图在
`docs/method_roadmap.md`(用户:施工不与本稿写到一起)。本稿只展开 PBMetaD。

**依据(已读):** PLUMED 2.10.1 源码 `src/bias/PBMetaD.cpp`(本地 `/home/ruigengji/plumed-2.10.1/`,下文行号都指这个
文件;注意它在 `bias/` 不在 `metad/`)和官方 PBMETAD 文档页(doc-v2.10,2026-11-18 核对);
`OpenMM_ES_Plan_v0.3.md` §7.1/§7.2(第①类"周期更新的 bias");`docs/physics_contract.md` §5(D1 时序、网格表、
非周期 N1–N4)、§6(多 walker,D2);`docs/design_opes.md`(路径 B 方法的设计与验证先例);
`docs/design_nonperiodic_tables.md`(N1–N4);`docs/protocol.md` §1(表帧)。
实现复用面:`src/om_sampling/sidecar/methods/metad.py`(PlumedGrid、hills 记账;核用 PBMetaD 自己的不拉伸形式,§8 勘误 1)、
`src/om_sampling/runtime/openmm_torchforce.py`(PathBMetaD、SidecarRunner 的 lag-1 提交)、
`src/om_sampling/transport/protocol.py`(RESULT/READY 的表帧)。

## 1. PLUMED 算的是什么

**结构。** PBMETAD 对 N 个标量 ARG 各挂一个**一维** metadynamics 偏置 V(s₁,t),…,V(s_N,t)(官方:"multiple
low-dimensional bias potentials applied in parallel",当前实现全是 1 维)。默认每个 CV 自己一个偏置;`PF` 关键字
可把 CV 分组共享一个偏置(partitioned family;PB2 建议 v1 不做,§3.3)。每个偏置内部就是一个 1D 的 METAD:同样的
截断高斯核(`evaluateGaussian`,:1160–1203,dp2cutoff = 6.25 与 MetaD 相同)。**【勘误,2026-11-18】原文写"A/B 拉伸与 MetaD 相同",不成立:式子里虽有 `stretchA*bias + height*stretchB`,但 PBMetaD 的这两个成员定死在 1 和 0(:306–307),全文件没有 MetaD.cpp:633–635那样改成拉伸常数的代码,所以 PBMETAD 的核是 h·e^(−dp²)(dp² < 6.25),不拉伸(§8)**、同样的 hill 记账;表示可以是
hills 列表或 1D 网格(`addGaussian` :1072–1107,`getBiasAndDerivatives` :1134–1158;无 GRID 时直接对 hills 求和)。

**组合(`calculate`,:1205–1254)。** 设当前各维偏置值 V_i = V_i(s_i)、导数 dV_i/ds_i,bmin = min_i V_i:

- ene = Σ_i exp((−V_i + bmin)/kT)(:1228–1231);
- 第 i 维上的力 f_i = −exp((−V_i+bmin)/kT)/ene · dV_i/ds_i(:1239–1242),即 **softmax 权重 × 该维偏置的导数**;
- 偏置值 V_pb = −kT·(ln ene − ln N) + bmin = −kT·ln[(1/N)·Σ_i exp(−V_i/kT)](:1252)。官方文档页写的是 −kT·log Σ_i exp(−V_i/kT),没有 1/N;两者差常数 kT·ln N,力和沉积高度都不受影响;我们跟源码(§8)。

bmin 只是数值保护,解析上严格抵消(§2.1 证明)。注意 N = getNumberOfArguments()(:1217):有 PF 时按 ARG 数计,
共享 family 的项在和里重复出现(§3.3)。

**沉积(`update`,:1277–1367)。** 每 PACE 步一次,第一步不沉积(:1260,`isFirstStep_`,同 MetaD):

- 先对所有维取 V_i = V_i(s_i)(hills 求和或网格样条,:1287–1301)——全部在本轮任何 hill 加入**之前**;
- 条件权重 h_i = exp((−V_i+bmin)/kT),norm = Σ h_i(:1303–1307);
- 高度 height_i = h₀ · h_i/norm(:1310):**HEIGHT 是全体共享的一个标量,一轮沉积的总高度恰好 = h₀**,按
  softmax 分摊到各维;
- well-tempered(BIASFACTOR,:528–537)再乘 exp(−V_i/(kT(γ−1)))——用的是**各维自己的** V_i,不是 V_pb
  (:1311–1313);
- 每个 CV(每个 family)各沉积一个 hill,σ = σ₀(family),中心 = s_i(:1354–1366)。

**网格。** 有 GRID_* 时每个 family 一张 1D 网格;GRID 未给时默认间距 0.2·σ0,间距 > 0.5·σ0 告警(:623–630、
:823–828)。无 GRID 时偏置由 hills 直接求和(我们不用这条,§3.2)。

**INTERVAL_MIN/MAX(:682–696)。** 每 ARG 一对(向量;和 METAD 的单 CV INTERVAL 不同),只对非周期 CV 有意义
(周期给 warning)。CV 在 [lo,hi] 之外:kernel 按 clamp 到限界的值求值、导数强制 0(:1169–1177),所以那一维的
力为 0;支撑越限界的 hill 更新整张网格(:1119–1131)。语义和我们的 N2 一致,只是逐维。

**多 walker。** WALKERS_MPI(:1317–1351):每个 walker 用共享的、本轮沉积前的 V_i 在**自己的** CV 值上算
height_i,然后把所有 walker × 所有维的 hill 汇总后逐一加入。**没有** MetaD HILLS 文件那种 γ/(γ−1) ↔ (γ−1)/γ
缩放往返(多 walker 的 hill 在内存里交换,不经文件)。**【修订,2026-11-18】**写 HILLS 文件时 `writeGaussian` 仍把 WT 高度乘 γ/(γ−1)(:1060–1062),所以 driver 重放读文件时要还原(`diagnostics.pbmetad_replay`)。另有磁盘版 WALKERS_N/ID/DIR/RSTRIDE(我们不用,§6)。

## 2. 我们怎么做(建议)

| 部分 | 做法 | 理由 |
|---|---|---|
| 状态由谁持有 | Sidecar 持有 N 个 family 的 hills 列表(按 family 分组、组内按沉积顺序;规范状态),网格派生(`load` 按原顺序重放重建),随 CHECKPOINT_DONE 进 MD checkpoint(D3) | 和 MetaD 完全同构,可逐位续跑 |
| V_i、高度、沉积 | Sidecar 移植:每 family 一个 1D `PlumedGrid`(metad.py 已有:Hermite 样条、周期域回卷;核传 stretch = (1, 0),§8),高度/softmax/WT 按 §1 公式、按 PLUMED 的运算顺序 | 零件全部是 MetaD 已对拍过的 |
| MD 端的力 | 路径 B 扩展:N 张 1D 表 + CustomCVForce 组合表达式(§2.1),新类 `PathBPBMetaD` | 组合器是唯一的新力学;表、clamp、`_OneCV`、提交协议全部复用 |
| 时序 | D1 原样:边界 b 读 CV,高度用的 V_i 基于 b 之前的表;新 hill 从 b+1 生效;pace = segment_steps × update_stride;新运行首边界不沉积;续跑不跳首边界 | 和 MetaD/OPES 相同(contract §5) |
| 提交 | RESULT.parameters[bias.name] = N 张表按 family 顺序拼接的一维列表(一个 float64 帧);READY.target 同构;形状由 runner 从 spec 推出(每 family nbin 个节点,非周期 nbin+1) | 协议零改动(encode/decode 只认 {name: 1-D list});bias_versions.jsonl 不变 |
| V_pb 输出 | Sidecar 在每个 sample 用 §1 公式算 V_pb(bmin 移位,与 PLUMED 同算术),写 sidecar 日志供离线重加权;MD 端 CustomCVForce 的能量即 V_pb(表插值) | 与 MetaD 同;两端的插值差归入 §3.5 |
| 多 walker | 单 walker 先(PB4);多 walker 用 `on_round`:轮内先对每个成员各维算 V_i(都基于本轮沉积前的网格)、算 heights,再按 (walker, family) 全部加入;**没有** MetaD 的 rescale 往返 | 语义 = WALKERS_MPI(:1317–1351);multi.py 的轮机制与 metad.py on_round"先算后加"的模式相同 |

### 2.1 MD 端的组合器(本设计唯一的新力学)

PathBMetaD 的 CustomCVForce 表达式是"单表调用";PBMetaD 换成 **bmin 移位的 log-sum-exp**(N 张表 t₀…t_{N−1},
每张是各自 CV 的 1D 表,非周期 arg 的 clamp 规则沿用):

```
B  = min(min(min(t₀,t₁),t₂),…)
E  = exp((B−t₀)/kbt) + exp((B−t₁)/kbt) + …
V  = B − kbt·log(E/N)
```

kbt = KB_PLUMED·T 烘进表达式(构造期常数)。**这个表达式是精确的,不是近似**:对 min 取到的任何一支 B = V_m,
值 V = V_m − kT·ln(Σ_i e^{(V_m−V_i)/kT}/N) = −kT·ln(Σ_i e^{−V_i/kT}/N),与 m 无关;导数
∂V/∂V_j = e_j/ene(softmax_j)也与 m 无关(shift 严格抵消)。所以 MD 端力 = −softmax_i·dV_i/ds_i(表样条导数),
与 PLUMED :1240 的公式一致;Lepton 的 min 在 V_i 相等处取哪一支都一样。这就是 PLUMED `calculate()` 的同一套
算术(:1228–1252),连数值保护一起复刻。

数值范围:核 ≥ 0 → V_i ≥ 0 且逐 hill 单调不减;B 移位后每个 exp 项 ∈ (0,1],双向都不溢出。理论下界:全维
V_i 都很大时 ene 可下溢到 0(log(0) = −inf),需要 V_i/kT ≳ 745;WT 偏置的量级(≲ 100 kT)达不到。作为声明限制
记录(§3.6),不防御。

实现:每 family 一张 `Continuous1DFunction` + 每个 CV 一个 `_OneCV` TorchForce(同 PathBMetaD 的构造);提交 =
逐表 `setFunctionParameters` + 一次 `updateParametersInContext`;`check_inside` 逐 family 检查;SidecarRunner 的
path-B 槽位加并列参数,lag = 1。**混合周期允许**:每张 1D 表有自己的 periodic flag,N3 的"一表一旗"约束在
PBMetaD 不成立(§2.3)。

### 2.2 Sidecar 方法(method `pbmetad`)

- 每 family:`PlumedGrid`(1D,周期或非周期)+ hills 列表 `[step, time_ps, center, height]`;`state()` = 全
  family 的 hills;`load()` 重放重建网格(与 MetaD 同构)。
- 每 update 边界(新运行首边界除外):各 family 的 V_i = 网格 Hermite 值(s_i 先带回周期域);bmin、softmax、
  WT(各维自己的 V_i);每 family 沉积一个 hill(不拉伸的截断核、支撑点数、applyPeriodicity 照 metad.py 的移植)。
- V_pb 每个 sample 算一次,进 sidecar 日志。
- `prepare(step)` 返回 {bias.name: 拼接表};注册进 `METHODS`(`sidecar/methods/__init__.py`);worker 的 HELLO
  检查(method 名 + biases JSON)不变。

### 2.3 规格(spec/bias.py)

kind `pbmetad`:per-CV 字段 sigma、grid_min、grid_max、grid_bin,标量 height、pace、temperature,可选 biasfactor
(≥ 1;缺省即非 WT)。**【修订,2026-11-18】temperature 改为必填**:不开 WT 时组合式和 softmax 里也要 kT(PLUMED 在 driver 里不给 TEMP
时 kbt = 0);校验照 METAD 的路子(σ/h₀/pace > 0,grid_bin ≥ 1,grid_max > grid_min;周期 CV
仍要求 [−π, π]);不接受 update_schedule。cvs ≥ 1(N=1 退化为标准 WT-MetaD 的 h₀ 语义,允许,便于对拍);建议
不设硬上限,提交与表达式成本 ∝ N(PB5)。

**和 metad/opes 的两点不同:**

1. **混合周期允许**——每 family 独立一张 1D 表,各有各的 periodic flag;N3 的混合拒绝在这里不适用。
2. **无联合维度上限**——plan §7.2"最多 3 维"只约束联合网格;PBMetaD 没有联合网格,N > 3 的 CV 天然可用。这正是
   用户选它的理由("多个 CV、无需完整联合网格")。

每 run 仍只允许一个 pbmetad 偏置(api `_check_bias_kinds` 的"至多一个 table/extended 偏置"不变),可与路径 A
静态偏置共存。

## 3. 做不到或会不一样的地方

1. **表样条 vs PLUMED Hermite。** 每 family 一张 1D 表;contract §5 的既有量化(V4:内部格子/边上格子;OpenMM
   natural end condition 在最后两格)逐 family 适用。对拍时两边用相同网格。
2. **无 GRID 模式不支持。** PLUMED 可以不用网格、直接对 hills 求和;我们必须有网格(路径 B 要提交表)。对
   PLUMED 对拍无影响(两边都用网格)。
3. **PF(partitioned families)不做(建议 PB2)。** PLUMED 里 PF 把若干 CV 并进一个 family:组合式按 ARG 计数、
   共享 family 的项重复出现(:1217),family 的网格累加各成员的 hill(:1354–1356)。这会同时改组合器和沉积两处;
   等有"简并 CV 分组"的真实需求再立项。
4. **多 walker 语义 = WALKERS_MPI 严格轮。** 异步单 walker 是另一种协议(与 MetaD async 同类);磁盘版
   WALKERS_* 不做。
5. **MD 端 V_pb 与 sidecar 端 V_pb 的插值差。** 同 MetaD 的"表 vs 直接求和",量级沿用 contract §5 的实测
   (V4)。
6. **下溢声明限制。** §2.1 所述 ene → 0 需 V_i/kT ≳ 745;记录,不防御。
7. **不做(建议 PB1/PB3):ADAPTIVE(GEOM/DIFF,FlexibleBin)、TAU、SELECTOR、INTERVAL。** INTERVAL 的移植是
   中等量(逐维 clamp + 全网格更新;N2 机器已有),不阻塞核心价值,验证完成后再作为小增量补。

## 4. 验证计划

| 编号 | 内容 |
|---|---|
| PB-V1 | Sidecar vs `plumed driver --noatoms` PBMETAD 重放:每 family hills(中心/σ/高度逐项,含 softmax 分摊与 WT 抑制的决策)、V_i、V_pb、逐帧力;用例:N=2 周期双扭转、N=2 非周期、N=4 混合周期、WT 与非 WT。容差沿用 MetaD 的舍入误差界推导 |
| PB-V2 | MD 组合器:随机 CV 点上 CustomCVForce 力 vs sidecar 解析(softmax · Hermite 导数)对照 + 整体有限差分;B 移位表达式 vs 不移位表达式逐点相等;下溢/溢出探针(直接构造大 V 的表) |
| PB-V3 | runner:strict == 本地 lag-1 参考逐位一致;崩溃续跑逐位一致;出网格干净停止(CVOutsideGridError 路径) |
| PB-V4 | (长任务,跑前报计划)解析模型 FES:2D 解析势上 PBMetaD 的重加权联合 FES vs 精确解;多 walker 轮 vs WALKERS_MPI 重放(PB4 定了以后) |

## 5. 用户决定(2026-11-18,全部按建议)

| # | 问题 | 决定 |
|---|---|---|
| PB1 | 第一版范围 | 固定 SIGMA(每 CV 显式给出);不做 ADAPTIVE、TAU、SELECTOR(照 OPES P1/P2 先例) |
| PB2 | PF 分组 family | 第一版不做:每 CV 一个独立 1D 偏置(§3.3 写明了 PF 会动哪两处) |
| PB3 | INTERVAL | 第一版不做;PB-V1–V3 过了以后作为小增量补(机器已有,N2) |
| PB4 | 多 walker | 第一版单 walker(strict + async);多 walker 轮做第二波(§2 已写明语义,实现挂在 on_round) |
| PB5 | CV 数 N | 不设硬上限;验证覆盖 N=2 和 N=4;文档写明提交与表达式成本 ∝ N |

## 6. 不做

- PLUMED 无 GRID 模式(hills 直接求和)。
- HILLS 文件续跑(照旧:checkpoint 里的完整状态,逐位续跑)。
- SELECTOR、ADAPTIVE、TAU、PF、磁盘版 WALKERS_*、GRID_NOSPLINE / GRID_SPARSE。

## 7. 路线图

已拆到 `docs/method_roadmap.md`(用户 2026-11-18:OPES_METAD_EXPLORE → VES → OPES_EXPANDED 的优先级、
各自的第一版建议与验收注意都在那里;施工时不与本稿写到一起,每项到点时单独立设计文稿)。

## 8. 实现后修订(2026-11-18;用户:"可以 然后你revise 一下";Claude 写,依据为源码与实测)

原稿的设计(§2 的做法、PB1–PB5)不变;下面是对照 PLUMED 2.10.1 源码实现时更正的事实和补的细节。原稿备份
`experiments/2026-11-18_pbmetad/design_pbmetad.before_revise_20261118.md`。

1. **核不拉伸(勘误)。** PBMetaD.cpp:306–307 `stretchA = 1.0; stretchB = 0.0;`,从不改;MetaD 在 :633–635 改成拉伸常数。
   实现:`PlumedGrid.add_hill(..., stretch=(1.0, 0.0))`(新参数,默认仍是 MetaD 的拉伸)。发现过程:PB-V1 第一次跑,中心逐位
   相同、高度从第二个 hill 起差 ~1e-4;同一序列上我们 == PLUMED METAD、≠ PLUMED PBMETAD;改后 5 组都到 1e-15。
   官方文档页没写核的形状(无 stretch / cutoff 的描述),只给了不带截断的高斯式;这条错在原稿对源码的引用,不在文档。
2. **V_pb 的 1/N。** 源码有、文档没有;常数差,跟源码。
3. **HILLS 文件的 WT 缩放。** 文件写的是 γ/(γ−1)·h;重放还原。内存里的多 walker 交换不缩放(§1 原意)。
4. **temperature 必填**(§2.3)。
5. **力路径只有 TorchForce 腿。** MOLINK 腿需要原生组合器,本稿没设计;`api.Job` 对 `force_backend: molink` + pbmetad 报错拒绝。**【更新 2026-11-18】MOLINK 腿已实现：原生组合器在模块 0.8.7，`PathBPBMolink`，`api.Job` 不再拒绝（设计 `docs/design_pbmetad_molink.md`，PM1–PM4；证据 `experiments/2026-11-18_pbmetad_molink/RESULTS.md`）。**
6. **验证状态(§4)。** PB-V1、PB-V2、PB-V3 通过(数值见 RESULTS 与 contract §5.1b);PB-V4 未做(长任务,跑前报计划);
   ala2 CUDA 经 api.Job 冒烟通过。PB-V1 另有 4 个反向对照(等分高度、WT 用 V_pb、hill 晚一拍、拉伸核),都远超舍入界。
