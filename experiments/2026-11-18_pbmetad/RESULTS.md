# PBMetaD（并行偏置 MetaD）第一版：实现与 PB-V1–V3 验证（2026-11-18）

用户原话（2026-11-18，逐字）："开始继续大补代码。。。。 我给你写好了设计写了一半"；设计稿 "esign_pbmetad.md"（= `docs/design_pbmetad.md`，PB1–PB5 已定）。
接手时已有（别的窗口 11-18 03:46–04:11 写）：设计稿、`sidecar/methods/pbmetad.py`、`runtime/api.py` 的 pbmetad 接线（引用了尚不存在的 `PathBPBMetaD`，MOLINK 腿拒绝）。

## 本轮补的

| 文件 | 内容 |
|---|---|
| `spec/bias.py` | kind `pbmetad`（`PBMETAD_KINDS`，并入 `TABLE_KINDS`）：per-CV sigma / grid，标量 height / pace / temperature（必填）/ biasfactor（可选，≥ 1）；不限 CV 数，不拒绝混合周期 |
| `sidecar/methods/__init__.py` | 注册方法 `pbmetad` |
| `runtime/openmm_torchforce.py` | `PathBPBMetaD`：每 CV 一个 TorchForce + 一张 `Continuous1DFunction`，CustomCVForce 表达式 = PLUMED 的 bmin 移位 log-sum-exp；`set_values` 拆拼接表、只更新变化的表；`check_inside` 逐族；`SidecarRunner` 接受 method `pbmetad`；`PathBMetaD` 对 pbmetad 明确拒绝 |
| `runtime/molink_force.py` | `PathBMolink` 对 pbmetad 明确拒绝（原来会 KeyError） |
| `sidecar/methods/metad.py` | `PlumedGrid.add_hill(..., stretch=None)`：默认不变（MetaD 拉伸核） |
| `sidecar/methods/pbmetad.py` | **改用不拉伸的核**（见下）；docstring 补核的说明 |
| `diagnostics/plumed_driver.py` | `pbmetad_replay`（PLUMED PBMETAD driver 重放；WT 高度按 γ/(γ−1) 还原，因为 `writeGaussian` 写文件时乘了它） |
| `tests/pbmetad/` | `test_pbmetad_replay.py`（PB-V1，要 plumed4dev，只能 181）、`test_pbmetad_runner.py`（PB-V2 / V3，Reference） |
| `runtime/api.py` | 模块 docstring 的接线说明加 pbmetad |

## 发现：PLUMED PBMETAD 的核不拉伸（设计稿 §1 写的"与 MetaD 相同的拉伸核"不成立）

- 现象：第一次 PB-V1，中心 / 时间 / σ 逐位相同，高度从第二个 hill 起差 ~1e-4（相对），超舍入界 ~1e9 倍。
- 区分检查（同一条一维序列）：我们的实现 == PLUMED **METAD** 逐位；PLUMED **PBMETAD** 与二者都不同 → 差在 PBMETAD 自己。
- 源码：`PBMetaD.cpp:306–307` `double stretchA=1.0; double stretchB=0.0;`，全文件没有 MetaD.cpp:633–635 那样的 `if(!dp2cutoffNoStretch()) {stretchA=dp2cutoffA; …}`。
- 改：pbmetad 用 (A, B) = (1, 0)。改后 5 组全部到 1e-15；反向对照"用 MetaD 拉伸核"差 1.6e-3。
- 设计稿正文没有改（别的窗口写的、用户定的稿），等用户定要不要加勘误。

## 证据

PB-V1（181，`plumed4dev`，`pytest tests/pbmetad/test_pbmetad_replay.py`，36 s）：300 个样本，每族 299 个 hill。

| 用例 | 高度相对差 | V_pb 差（kJ/mol） | dV_pb/ds 差 | 界（高度 / V / 导数） |
|---|---|---|---|---|
| t1, t2（周期），WT γ 8 | 2.5e-15 | 3.6e-15 | 6.8e-14 | 1.4e-11 / 1.6e-11 / 4.5e-10 |
| t1, t2，非 WT | 3.7e-15 | 7.1e-15 | 9.8e-14 | 2.1e-11 / 2.6e-11 / 1.3e-9 |
| d1, d2（非周期），WT γ 6 | 3.3e-15 | 7.1e-15 | 3.9e-13 | 1.7e-11 / 1.9e-11 / 5.4e-9 |
| t1, d1, t2, d2（混合），WT γ 8 | 2.2e-15 | 1.8e-15 | 1.3e-13 | 1.2e-11 / 1.4e-11 / 2.9e-9 |
| 同上，非 WT | 2.9e-15 | 3.6e-15 | 5.0e-13 | 1.6e-11 / 2.0e-11 / 5.2e-9 |

中心逐位相同；反向对照（高度相对变化，界 8.7e-11）：等分 HEIGHT 0.71、WT 用 V_pb 0.17、hill 晚一个样本 0.72、拉伸核 1.6e-3。

PB-V2 / V3（181，Reference，`pytest tests/pbmetad/test_pbmetad_runner.py`，约 50 s；体系 = 解析双阱 + 3 个固定锚点，CV = x（非周期）+ 绕 x 轴的扭转角（周期））：
- 组合器：200 个点，E 最大差 7.1e-15 kJ/mol（界 5.4e-12），粒子力 1.4e-8 kJ/mol/nm（界 1.2e-6，主要是参考侧 CV 梯度的中心差分误差）；等权重反向对照 5.4 kJ/mol。
- 大表（各族 ≈ 2000 kJ/mol ≈ 800 kT）：MD 能量 1995.58，有限；不移位公式 inf。
- strict Sidecar == 本地 lag-1 参考：位置差 0，colvar、hills 逐位相同（40 个 hill，高度 0.252–0.685）；lag-0 反向对照第 75 步分叉（第一轮 hill 在 50）。
- MD 崩溃（第 175 步，checkpoint 150 带待提交）+ 续跑：位置、速度差 0，colvar、hills 逐位相同。
- 出网格：x 网格 [−0.6, −0.4]，第 50 步读数 −0.623 → CVOutsideGridError，没有写这一步的 colvar / 样本，Sidecar 未重启。

回归（181）：`tests/metad` 网格 + 非周期 28 passed（`metad.py` 改了默认不变的参数）；`tests/spec` + `tests/api` 95 passed。

GPU 冒烟（181 2080 Ti，CUDA mixed，`smoke_ala2_api.py` → `smoke_ala2_api.log`、`smoke_181/ala2/`）：ala2 phi / psi，api.Job + strict Sidecar，
10,000 步约 1000 步/秒，同配置续跑到 12,000 步正常；48 个 hill（24 轮 × 2 族），第一轮每族高度 0.6 = HEIGHT / 2。冒烟通过，没跑长。

## 没做

- MOLINK 腿（api 拒绝 `force_backend: molink`；需要原生组合器，设计稿没写）。
- PB-V4（解析模型 FES、多 walker）：长任务，跑前报计划。
- 多 walker（PB4 第二波）、INTERVAL（PB3 小增量）。
