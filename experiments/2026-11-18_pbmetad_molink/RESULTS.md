# PBMetaD 的 MOLINK 腿：模块 0.8.7 原生组合器（2026-11-18，181 / 2080 Ti，正确性 + 冒烟）

设计 `docs/design_pbmetad_molink.md`。用户原话（2026-11-18，逐字）：Claude 问"要我写 PBMetaD MOLINK 组合器的设计稿吗？只写设计，
不写代码。"→ "可以"；Claude 问"PM1–PM4 都按建议定吗？"→ "可以"。同日更早："没 大gpu 可以给你 用 你就简单对拍 一下就行了
之后有时间给你跑超长测试  主要是整体先施工好"。

## 改了什么

- 模块 `backends/molink/ost_geom_bias.cu` 0.8.6 → **0.8.7**：可选键 `pb_cv / pb_n / pb_min / pb_max / pb_periodic / pb_lo / pb_hi / pb_kbt`
  （与 `table_*` 互斥）；`geomBiasKernel` 里逐 family 一维样条 → bmin 移位 log-sum-exp → softmax 力（设计 §1）；family 表拼成一张
  runtime 表（PM1）；N ≤ 64（PM2）；create 报错 9 条；`GeomParams` 加 `static_assert(sizeof ≤ 32764)`（kernel 参数上限）；describe JSON 加 `n_pb`。
- `build.sh`：可选 `OM_ES_MOLINK_BUILD_OUT`，不给时仍是 `build/molink/`。
- `runtime/openmm_torchforce.py`：`PathBPBMetaD._init_pb_spec` / `_clamp_limits`（抽出，算术不变）。
- `runtime/molink_force.py`：新 `PathBPBMolink`；`runtime/api.py`：molink + pbmetad 改建 `PathBPBMolink`（不再拒绝）。

## 构建（PM3）

`OM_ES_MOLINK_BUILD_OUT=$PWD/experiments/2026-11-18_pbmetad_molink/build_v10 bash src/om_sampling/backends/molink/build.sh`
→ `build_v10/`（`build_v10.log`，0 个 warning；`strings` 核对 version 0.8.7）。16:25 已换进 `build/molink/`（见下）。
下面的测试都用 `OM_ES_MOLINK_MODULES=…/build_v10`，MOLINK 构建 `np-20261110T155946`。

## 证据

`tests/molink/test_molink_pbmetad.py`（新）：**17 passed**（`tests/_out/molink_pbmetad_20261118.log` + tie 用例重跑
`tests/_out/molink_pbmetad_tie_20261118.log`；第一次 16 passed 1 failed，失败的是 Claude 自己写的"能量跨度 > 1 kJ/mol"的健全性断言：tie 用例
大部分距离在网格外被夹住，跨度只有 0.60 kJ/mol；对拍本身在界内。断言改为 > 0.1 kJ/mol（仍是 ~1e-6 噪声的 10⁵ 倍）后通过）。

界 = 3 ×（PathBPBMetaD mixed vs double）+ 1e3·eps64·max|参考|（同 M2a / `test_molink_new_tables.py`）；CUDA；参考 PathBPBMetaD double。

| 用例 | E 范围（kJ/mol） | MOLINK mixed：dE / 界 | dF / 界（kJ/mol/nm） |
|---|---|---|---|
| PBM-V1 N=2 周期（两扭转） | 1.19–6.62 | 2.5e-6 / 8.3e-6 | 1.7e-4 / 5.2e-4 |
| PBM-V1 N=2 非周期（距离、x 位置；含夹取区） | 1.20–6.56 | 7.5e-7 / 2.8e-6 | 3.6e-6 / 2.2e-5 |
| PBM-V1 N=4 混合周期 | 0.69–6.84 | 4.4e-6 / 1.9e-5 | 1.1e-4 / 1.0e-3 |
| PBM-V2 并列（两条相同距离、相同表，V_0 ≡ V_1） | 4.70–5.30 | 6.1e-7 / 2.6e-6 | 4.4e-6 / 4.0e-5 |
| PBM-V2 N=4 混合 + 800 kT（不移位的写法在节点上 = inf） | 1996.25–2002.45 | 2.3e-6 / 1.6e-5 | 1.2e-5 / 6.2e-5 |
| PBM-V3 runner 终表（DoubleWell2D，family x、y） | 0.00–2.82 | 2.1e-7 / 6.4e-7 | 1.4e-6 / 4.2e-6 |

- MOLINK double 的差与 mixed 相同（模块只收 float32 坐标）。
- PBM-V3：strict Sidecar PBMetaD 跑在 MOLINK 腿，1000 步、19 次换表；MD 崩溃（最后 checkpoint 在 300 步）+ 新 Context 续跑与不中断运行
  位置、速度、colvar **逐位相同**。
- PBM-V4：create 报错 10 例（列表长度、pb_kbt ×2、越界、重复 CV、pb_n < 3、max ≤ min、lo/hi、与 table_* 同用、> 64 family）逐条按文字匹配；
  `tables` 长度不对时报 "buffer slot 'tables' nbytes"。

回归（同一 0.8.7 构建）：`tests/molink` + `tests/pbmetad` **182 passed**（11.5 分钟，`tests/_out/regress_molink_087_20261118.log`）。

## PBM-V5：ala2 经 api.Job（`smoke_ala2_api.py` → `smoke_ala2_api.log`）

输入 = `../2026-11-18_pbmetad/smoke_ala2_api.py`（φ/ψ 两 family、60 bin、WT 10）+ `force_backend: molink`，CUDA mixed：
10,000 步 10.98 s，续跑到 12,000 步 2.64 s（日志 1 次 "resumed run"）；24 个表版本；run.json / identity.json 都是 molink。
终表（0–6.53 kJ/mol）装到两条腿上（CUDA double），20 个扰动构型（加载器坐标 + 0.02 nm 高斯）：dE ≤ 9.6e-6 kJ/mol，dF ≤ 2.9e-4（|F| ≤ 81）——
float32 量级（冒烟，不设界）。2080 Ti 墙钟只作量级。

## 换进 `build/molink/`（2026-11-18 16:25；用户："可以然后准备 写commit"）

0.8.6 备份到 `build_molink_0.8.6_backup/`（`cmp` 与原文件相同），`build_v10/` 的两个 .so 拷进 `build/molink/`（`cmp` 相同，`strings` 为 0.8.7）。
默认路径（不设 `OM_ES_MOLINK_MODULES`）`tests/molink` **171 passed**（19.8 分钟，`tests/_out/molink_default_087_20261118.log`）。

## 没做

- 5090 / 4090 计时；PB-V4 类长任务；多 walker。
