# 采样方法路线图(2026-11-18,用户定)

**优先级(用户 2026-11-18,核对 PLUMED 官方定义后):PBMetaD → OPES_METAD_EXPLORE → VES → OPES_EXPANDED。**
同日用户:"这几个我们也要施工"。PBMetaD 已完成第一波(`docs/design_pbmetad.md`,PB1–PB5 已定,PB-V1–V3 通过)。MOLINK 腿 2026-11-18 已接(模块 0.8.7 原生组合器,`docs/design_pbmetad_molink.md`)。
其余三项的设计文稿已立(各自单独成文,施工不与其它方法同文件):

| 方法 | 设计文稿 | 状态 |
|---|---|---|
| OPES_METAD_EXPLORE | `docs/design_opes_explore.md`(OE1–OE5 已定) | 第一版已实现,OE-V1–V3 通过(2026-11-18;contract §5.1c);OE-V4 未做;MOLINK 腿已接(2026-11-18,`experiments/2026-11-18_molink_new_tables`) |
| VES_LINEAR_EXPANSION | `docs/design_ves.md`(V1–V6 由 Claude 拟定,用户授权) | 第一版已实现,VE-V1–V3 通过(2026-11-18;contract §5.1d);VE-V4 未做;MOLINK 腿已接(2026-11-18,`experiments/2026-11-18_molink_new_tables`) |
| OPES_EXPANDED | `docs/design_opes_expanded.md`(EX1–EX6 由 Claude 拟定,用户授权;multithermal/multibaric 被能量通道挡住,§3.4) | 伞线 ECV 第一版已实现,EX-V1–V3 通过(2026-11-18;contract §5.1e);EX-V4 未做;MOLINK 腿已接(2026-11-18,`experiments/2026-11-18_molink_new_tables`) |

下表是 2026-11-18 定优先级时的原始判断,保留作背景;立项以各设计文稿为准。

| 方法 | 定位 | 复用 | 新增 | 建议的第一版 | 验收注意 |
|---|---|---|---|---|---|
| OPES_METAD_EXPLORE | 探索导向:估计"采样到的分布"为目标,行为与 opes 不同 | kernel 压缩、提交通道 | 概率估计、归一化、目标分布切换 | 固定初始 SIGMA、单 walker(照 OPES P1/P2);PLUMED 里 EXPLORE 是 OPES_METAD 的开关(`spec/bias.py` OPES_UNSUPPORTED 现拒绝 `explore`,届时重开) | 官方注明其重加权估计通常收敛更慢:探索能力与自由能误差分开验收 |
| VES | 变分优化偏置,可指定目标分布 | 表提交通道、sidecar 统计通道 | 基函数(BF_*)、目标分布(TD_*)、优化器(SGD/AdaM 家族) | 先 1D/2D;Sidecar 累积 ⟨basis⟩ 统计、优化系数、提交 V 表 | 立项第一项:确认本地 PLUMED 构建的 ves 模块可做 driver 重放(源码树在 `src/ves`,模块开关待核) |
| OPES_EXPANDED | 扩展系综(多温度/多势能 ECV) | 提交通道 | 能量输入、ECV、∂E/∂R 导数接口 | 长期 | 需要"每步能量 + 导数"的通道,超出 §5.5 段边界读 CV 的模型;与 ②-b(PythonTorchForce)汇合更自然;四项里工程范围最大 |
