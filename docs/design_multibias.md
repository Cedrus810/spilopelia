# 多 bias 组合与方法相关多 walker 的状态合同（TODOLIST 1120-08）：设计稿（2026-11-22；2026-11-23 起按 §5 建议施工）

**施工依据（2026-11-23）**：用户没有逐条回答 M1–M6。用户 11-23 说"你负责 继续干openmm-ES 部分的代码 工作"后，Claude 按 §5 的建议施工；这是 Claude 的取舍，不是用户逐条定的，用户可以随时推翻。
**进度（2026-11-25 补）**：§2 的分量冻结已实现（用户 11-25 "就这里 了 然后回到方法先可以做回归"；Claude 按 §2 的"冻结"一行施工）：写法是 `sidecar.frozen_after_step: {bias: N}`，冻结步同时写进 state 和 identity；Reference 上的测试见 contract §5.1f。多 walker composite：11-25 Claude 写了 §3a 草案，用户看后说"可以"，同日已实现并验收（contract §6 "Composite"）；1120-08 的各项都有证据了。
**进度**：§3 的多 walker OPES 方法层（`OPESMethod.on_round`、`diagnostics.opes_replay_multi`、api 放行 `opes`）在 11-22 19:14–19:16 已经写好，当时的交接里没有记录。11-23 验收：对 PLUMED `WALKERS_MPI` 重放 4 passed（181）；runner 测试 4 passed。§2 的 composite（OPES / MetaD 分量，两条腿）和 `opes_dg` 多分量 11-23 已实现并验证，§4 的第 1–5 项都有证据，不含 PTP1B 冒烟和 MetaD 分量的 PLUMED 对拍。见 `experiments/2026-11-23_opes_multiwalker/RESULTS.md`，contract §5.1f、§6。

来由：用户 2026-11-22 "1120-08 多 bias / 多 walker 合同 可以做了  都可以开干"。TODOLIST 1120-08 要求：从一个有明确用途的组合立项；定义输入 CV、组合公式、更新步 / 生效步、版本向量、同一步多次更新的顺序、联合 checkpoint；冻结 / 更新某分量时其余分量的状态；strict / async、崩溃点、重复消息；多 walker 的统计量合并与 `on_round`；**与 R5 通用 runtime 协调，不另造恢复协议**；PTP1B 初期用单 bias 路线，不等本项。

## 必读

| 文件 | 为什么读 |
|---|---|
| `TODOLIST.md` 1120-08 | 完成标准 |
| `docs/protocol.md`（esc.v2，§7 多 walker） | 序号、会话、续跑、丢包；本稿不改协议 |
| `docs/physics_contract.md` §4–§6 | Sidecar 时序、MetaD / OPES 的生效时刻（D1：b 产出、b+1 生效）、多 walker（D2） |
| molink `molink/runtime/worker.py`、`multi.py`、`sidecar_runner.py`、`interfaces.py` | 通用运行层（归 molink，用户 11-20 "你把他的分工全部丢过去"） |
| `src/om_sampling/sidecar/methods/pbmetad.py` + `PathBPBMetaD` | 已有先例：一个方法内部多个分量、一张拼接表、一个版本 |

## 0. 用户原话

- 2026-11-22："然后  1120-07 消融要等大卡； - 1120-08 多 bias / 多 walker 合同 可以做了  都可以开干"

## 1. 现状（2026-11-22 读代码，file:line 见末尾附录）

- 一个 Sidecar = 一个方法：`sidecar.method` 是字符串，`MethodSpec.name`、HELLO 的 `method`、state 的 `method_name` 都是单值；`update_stride`、`lag`、`lag_pending`、`update_id`、`version`、`applied_step` 都是单个。
- MD 端一个表：`_BiasTarget.tables = {metad.name: …}`，`PathBMetaD` / `PathBMolink` 各一张表；`api._check_bias_kinds` 拒绝两个表 / 扩展 bias。静态墙（harmonic / walls）已经能和一个表 bias 共存（路径 A）。
- 多 walker：Job API 只放行 `metad`；molink `MultiWorker` 只调方法的 `on_round` / `on_walker_sample`，**不调 `on_sample`**，所以 eABF、PBMetaD 这类每个样本都要看的方法在多 walker 下会丢样本；OPES / OPES_EXPLORE / VES / OPES_EXPANDED / PBMetaD / eABF 都在方法里拒绝 walkers > 1。
- 先例：PBMetaD 在**一个方法**里放 N 个分量，一个表名（拼接）、一个版本、一个步长，MD 端按偏移拆成 N 个 1D 表。

## 2. 方案：组合在方法层做，运行层不动

**核心**：多个自适应 bias 放进**一个组合方法** `composite`（openmm-ES `sidecar/methods/composite.py`），它对 Worker 仍是一个方法——一个 `update_id`、一个 RESULT、一个 state、一个版本号，因此 esc.v2 协议、续跑、strict / async、重复消息处理**全部沿用**，不另造恢复协议（TODOLIST 要求）。这正是 PBMetaD 的做法推广到异种分量。

| 合同项 | 定义 |
|---|---|
| 分量 | `sidecar: {method: composite, components: [{bias: <name>, method: opes / metad / opes_explore / ves / opes_expanded}, …]}`；每个分量是现有方法类的一个实例，只看自己 bias 的 CV（现有方法本来就只取自己的 CV 列）；分量 ≤ 4，分量间 CV 可重叠 |
| 组合公式 | V_total(x) = Σ_k V_k(s_k(x))（各分量的 bias 能量相加；力 = 各分量力之和）。MD 端每个分量一张表（各自的 CustomCVForce / MOLINK 表），同一 force group |
| 步长 | 一个公共 `update_stride`（= Worker 的）；每个分量的 PACE 必须是 segment_steps × update_stride 的整数倍（各自的 `pace_rule`）；分量 k 只在自己 PACE 的倍数步沉积 |
| 同一步多个更新 | 按 `components` 列表顺序依次 `on_sample`；每个分量沉积时用的"当前偏置"只是它自己的 V_k(s_b)（OPES 的权重 e^{βV_k}），**不含其他分量**（与 PLUMED 中多个独立 bias action 相同） |
| 目标与生效 | `prepare(b)` 返回 {每个分量的表名: 表}；整体一个 RESULT，b 产出、b+1 生效（D1，所有表方法都是 lag 1）；没变的分量照样返回上次的表（MD 端只更新变了的表：比较版本内的分量计数） |
| 版本向量 | MD 端仍一个 `version`（任何分量变了就 +1）；`bias_versions.jsonl` 的 `tables` 摘要按分量记 `{name: {deposited, …}}`，即版本向量写在摘要里，由此可还原"版本 v 时各分量的沉积数" |
| 冻结 | 分量可设 `frozen_after_step: N`：之后该分量不再沉积、表不变，其余分量照常；冻结步写进 state 与 identity（续跑不能改） |
| checkpoint | state = {`components`: {bias 名: 该分量方法的 state}}；一个 Worker checkpoint 原子地包含全部分量（Worker 本来就原子写一个方法的 state） |
| 日志 | 分量日志按 bias 名分文件（`hills_<bias>.jsonl`），避免多个 HillsLog 撞名 |
| strict / async / 崩溃 | 不变：一个 RESULT 的 `(update_id, parameters)` 冲突检查、async 取最新 RESULT、重复 seq 重 ACK——对组合方法和单方法完全一样 |
| 方法错误 | 任一分量抛 `MethodError`（如 CV 出网格）整个运行停（与单方法相同；没有"只停一个分量"的语义） |
| 重加权 | `opes_dg` 推广为 w = exp(β Σ_k V_k^final)（静态墙也计入）；只对 OPES / MetaD（终态偏置 + c(t) 不做）开放，其他分量拒绝 |

**MD 端**：`_BiasTarget.tables` 变成 {各分量表名: …}；新类 `PathBMulti` 持有 K 个 `PathBMetaD`（TorchForce 腿）或 K 个 MOLINK 表（MOLINK 腿：一个模块多张表要 molink 模块支持多 `addTable`，见 M4）；`_BiasIdentity` 记录全部分量的 spec；`api._check_bias_kinds` 改为：多个表 bias 只在 `sidecar.method: composite` 下允许，组合里不允许 eabf（扩展变量另议）、不允许 pbmetad（已是组合）。

## 3. 多 walker（方法相关）

| 方法 | 合同 |
|---|---|
| OPES_METAD 多 walker（**首个**，用途：PTP1B 闭合 / 张开两端起点共用一个 OPES，对应 1120-05 的多起点） | 与 PLUMED `OPES_METAD WALKERS_MPI` 相同：每个更新轮所有 walker 的样本一起处理——各 walker 用**同一个**当前偏置算权重，sum_weights / counter 按 walker 数累加，所有 kernel 依 walker 序号顺序加入（含压缩），Zed 在整轮之后重算一次；strict 下整轮齐了才处理（MultiWorker 已有），async 下逐个 walker 处理（rescale=False 的已有语义）。对拍：`plumed driver --multi N` 的 OPES 重放（已有 MetaD 多 walker 重放的封装可复用） |
| 其他表方法 | 继续拒绝，等各自有对拍再开 |
| eABF / PBMetaD | 依赖每个样本（非更新步也要看）：先需要 molink `MultiWorker` 在多 walker 下也调 `on_sample`（或 `on_walker_sample`）——**这是 molink 运行层的改动**，本稿只提需求（M5） |

### 3a. 多 walker composite（2026-11-25 Claude 草案；用户先说"可以"让写出来过目，看完后又说"可以"，按此施工）

现状（代码已核对）：molink `MultiWorker._method_sample`（`molink/runtime/multi.py:303-319`）在 strict 下，等同一个更新步所有 walker 的样本到齐，再调一次 `method.on_round(各 walker 的样本按序号排好, rescale=True)`；async 下每来一个 walker 的样本就调一次 `on_round([m], rescale=False)`。MetaD（`metad.py:263`）和 OPES（`opes.py:272`）都已经有按 PLUMED `WALKERS_MPI` 写的 `on_round`。composite 现在没有 `on_round`，所以 MultiWorker 会拒绝它。

| 合同项 | 草案 |
|---|---|
| 分量的多 walker 规则 | 每个分量沿用它自己方法的 `on_round`：OPES 分量 = §3 的多 walker OPES（同一个当前偏置、权重和计数按 walker 数累加、kernel 按 walker 序号加入、Zed 整轮后重算）；MetaD 分量 = 现有多 walker MetaD（整轮先算高度再按 walker 序号加 hill，strict 下有 WALKERS_MPI 的高度来回换算）。分量之间互不影响，等于 PLUMED 里两个各自带 `WALKERS_MPI` 的 bias action |
| 一轮的分发 | `CompositeMethod.on_round(samples, rescale)`：按 config 顺序，对每个分量，把这一轮的样本按"步数是它 PACE 的倍数、且 ≤ 冻结步"筛一遍（同一轮的样本步数相同，所以要么全留、要么全不留），交给该分量的 `on_round(筛过的, rescale)`；参与了的分量标记为变了，`prepare` 只重算这些分量的表（和单 walker 相同） |
| 冻结 | 同一个 `frozen_after_step` 对所有 walker 生效（冻结步写在共享的 Sidecar state 和每个 walker 的 identity 里）；冻结之后这个分量不再接收任何 walker 的样本 |
| strict / async | 沿用 MultiWorker 现有语义（strict 整轮齐了才处理；async 每个 walker 来一个处理一个），composite 不另加规则 |
| 状态、续跑 | 不变：一个方法、一个 state（{components: …}），由 MultiWorker 的 checkpoint 原子保存 |
| 放行范围 | 只放行 OPES 和 MetaD 分量（和单 walker composite 一样）；api 的多 walker 放行列表加上 composite |
| 验收 | ① strict 多 walker composite == 本地参考（各分量方法各自用筛过的整轮调 `on_round`），逐位；② 每个分量对 `plumed driver --multi` 的重放（OPES 用 `opes_replay_multi`，MetaD 用现有的多 walker MetaD 重放）；③ 某个 walker 崩溃后续跑 == 不间断，逐位；④ 冻结在多 walker 下生效（冻结后各 walker 都不再给这个分量沉积）；⑤ 两条腿（TorchForce / MOLINK）的 api 多 walker Job 能跑通 |

## 4. 先做的组合（立项用途）

**C-A：PTP1B 的 OPES_METAD(dwpd, rwpd) + OPES_METAD(PDFG cvpath s)**：两个分量各自 OPES，看 PDFG 方向的附加偏置是否加快 WPD 两态互换、改变 ΔG 收敛；对照 = 单一 OPES(dwpd, rwpd)（1120-05 的基线）。验证（完成标准）：
1. 能量 / 力：组合表 = 各分量单独表之和（TorchForce vs MOLINK，Reference 解析体系逐位 + PTP1B 冒烟）；
2. 两后端真实 runner（解析双阱 2D：两个分量各一维）；
3. 边界时序：分量 PACE 不同（如 1× 与 2× stride）时各自沉积步正确、b+1 生效；
4. 崩溃恢复：沉积步前后各杀一次，续跑与不间断运行逐位相同（现有 crash 测试框架）；
5. 对拍：PLUMED 两个独立 `OPES_METAD` action 的 `plumed driver` 重放，核对各自 kernel 序列。

## 5. 要用户定的

| # | 问题 | 建议 |
|---|---|---|
| M1 | 组合放在方法层（一个 `composite` 方法，协议 / Worker 不动）还是运行层（Worker 多方法、多 update_id） | 方法层：完全复用 esc.v2 恢复语义，改动只在 openmm-ES；运行层多方法要改 molink 的 Worker / state / client，代价大 |
| M2 | 首个组合 | §4 C-A（OPES + OPES），PTP1B 用途明确；MetaD 分量顺带支持（同一框架） |
| M3 | 首个方法相关多 walker | OPES_METAD（§3），PTP1B 两端起点 |
| M4 | MOLINK 腿多张表 | 先用 K 个 MOLINKForce（各一张表，现有能力，CV 会算 K 次）；一个模块多张表（CV 只算一次）作为 molink 侧的后续优化提给 molink 窗口 |
| M5 | MultiWorker 多 walker 下不调 `on_sample` | 报给 molink 窗口作为运行层需求，本项不依赖它（OPES 多 walker 只需 `on_round`） |
| M6 | 施工顺序 | 多 walker OPES（§3，独立、PTP1B 直接能用）→ composite 方法 + TorchForce 腿 → MOLINK 腿 → `opes_dg` 支持多分量 |

## 未确认（Claude 推断）

- ~~PLUMED 里两个独立 `OPES_METAD` action 各自只用自己的偏置算权重~~ **源码已核实（2026-11-23）**：`OPESmetad.cpp:1013-1015` `log_weight = getOutputQuantity(0)/kbt_`，再加上 `EXTRA_BIAS` 列出的偏置；不写 EXTRA_BIAS 时只用自己的偏置。`plumed driver` 实跑核对留到组合方法对拍（§4 第 5 项）。
- OPES 多 walker 的细节（同一轮内 kernel 加入顺序、压缩时机、Zed 重算时机）按 PLUMED `WALKERS_MPI` 写，同样要读源码核对后再定，不在本稿当作已知。

## 附录：现状出处（2026-11-22，由 Claude 派出的只读子代理读代码给出，行号【未核实】，施工时逐处核对）

单方法：molink `worker.py:88-89,106-112,341-356,416-420`，`sidecar_runner.py:104,174-206,281-291,379-388`，openmm-ES `runtime/openmm_torchforce.py:755-789,836-864`，`runtime/api.py:256-258,334-340,372`。多 walker：molink `multi.py:43,305-330,345-346`；方法拒绝：`opes.py:82-83`、`opes_explore.py:72-73`、`pbmetad.py:57-59`、`ves.py:128-129`、`opes_expanded.py:46-47`、`eabf.py:410-411`。先例：`pbmetad.py:73-126`、`openmm_torchforce.py:381-455`。
