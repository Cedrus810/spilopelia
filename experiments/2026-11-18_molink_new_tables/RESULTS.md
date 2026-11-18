# MOLINK 腿接上 OPES_EXPLORE / VES / OPES_EXPANDED（2026-11-18，181 / 2080 Ti，正确性 + 冒烟）

用户原话（2026-11-18，逐字）："没 大gpu 可以给你 用 你就简单对拍 一下就行了  之后有时间给你跑超长测试  主要是整体先施工好"
（回应 Claude 的"要我开始给 OPES_EXPLORE、VES、OPES_EXPANDED 接 MOLINK 腿吗？"）。

## 改了什么

这三种方法在 MD 端都只是一张路径 B 表，MOLINK 模块对 1–3 维表的求值（K2 (a)，OpenMM 样条系数）在 M2a 里已经对拍过
（`tests/molink/test_molink_tables.py`）。所以没有新的力学，只是把方法接进来：

- `runtime/openmm_torchforce.py`：`PathBMetaD` 里与后端无关的部分抽成 `_init_table_spec`（Sidecar 方法名、VES 的
  `stop_outside` 与基函数检查、周期检查、网格、表名）和 `_clamp_limits`（夹取界 + 8 ulp），构造函数改用它们，算术不变。
- `runtime/molink_force.py`：`PathBMolink` 调用这两个方法，不再自己复制一份检查（旧代码只认 metad / opes_metad）；
  去掉对 opes_explore / ves / opes_expanded 的拒绝。**pbmetad 仍拒绝**（要原生组合器，没设计）。
- `runtime/api.py`：去掉同样三处拒绝，docstring 更新。

## 证据

`tests/molink/test_molink_new_tables.py`（新，GPU，要 `OM_ES_MOLINK_BUILD`）：**4 passed**（73 s，日志
`tests/_out/molink_new_tables_20261118.log`；MOLINK 构建 `np-20261110T155946`，模块 `build/molink/` 0.8.6）。

体系 DoubleWell2D（势垒 8 kJ/mol，两阱 x = ±0.5），CUDA mixed，strict Sidecar，PACE 50，1000 步。

| kind | MD 崩溃（最后 checkpoint 在 300 步）+ 新 Context 续跑 vs 不中断 | 表提交次数 | 终表 E 差 / 界（kJ/mol） | 终表 F 差 / 界（kJ/mol/nm） |
|---|---|---|---|---|
| opes_explore（1D x） | 位置、速度、colvar 逐位相同 | 19 | 1.4e-6 / 4.1e-6 | 1.0e-5 / 3.1e-5 |
| ves（1D x，Legendre，区间 [−0.6, 0.6]，WT 目标） | 逐位相同；x 到了 −0.638…0.689，越过区间**没有停** | 17 | 9.3e-7 / 2.8e-6 | 3.3e-5 / 1.0e-4 |
| opes_expanded（2D x, y，15 伞 + P0，观测 4 个 PACE） | 逐位相同（崩溃在初始化之后） | 16 | 6.2e-6 / 1.9e-5 | 5.0e-5 / 1.5e-4 |

- 终表对拍：把不中断那次运行的最终表装进新建的 TorchForce 腿（PathBMetaD）与 MOLINK 腿，CUDA mixed / double，200 个
  随机位置（x ∈ [−1.5, 1.5]，含网格外的夹取区）。参考 = PathBMetaD double；界 = 3 ×（PathBMetaD mixed vs double）+
  1e3·eps64·max|参考|（与 `test_molink_tables.py` 相同的推法）。MOLINK double 和 mixed 的差一样大：模块按 ABI 只收 float32 坐标
  （`design_molink_leg.md` §2），符合预期。
- `test_molink_stop_rule`：MOLINK 宿主上 ves 的 `check_inside` 在网格外不报错，opes_explore 报 `CVOutsideGridError`。

回归（同一 181，3 分钟，`tests/_out/regress_pathb_refactor_20261118.log`）：`tests/molink/test_molink_tables.py`、
`tests/ves/test_ves_runner.py`、`tests/opes_explore/test_opes_explore_runner.py`、`tests/opes_expanded/test_opes_expanded_runner.py`、
`tests/metad/test_metad_nonperiodic.py`、`tests/api`：**55 passed**（TorchForce 腿的 strict == lag-1 逐位、续跑逐位都还在）。

## ala2 冒烟（`smoke_ala2_api.py` → `smoke_ala2_api.log`，api.Job，`force_backend: molink`，CUDA mixed）

输入与三份 TorchForce 腿冒烟（`../2026-11-18_{opes_explore,ves,opes_expanded}/smoke_ala2_api.py`）相同，各跑 10,000 步再续跑到 12,000。

| kind | 10k 步墙钟 | 续跑 2k 步墙钟 | 表版本数 |
|---|---|---|---|
| opes_explore（2D φ/ψ） | 8.15 s | 3.09 s | 24 |
| ves（Fourier φ，周期） | 4.46 s | 2.47 s | 24 |
| opes_expanded（φ 上 18 伞 + P0） | 6.05 s | 4.16 s | 15 |

- 三次都从 checkpoint 续跑（日志 3 次 "resumed run"）；run.json / identity.json 里都是 `"force_backend": "molink"`
  （grep 核对；log 里 `"force_backend": null` 是 Claude 的脚本读错了层级，脚本已改，没重跑）。
- pbmetad + molink：按预期拒绝（"no MOLINK combiner yet"）。
- 2080 Ti 上的墙钟只作量级，不作性能结论。

## 没做

- 5090 / 4090 计时（用户：现在没大 GPU）；超长测试（用户："之后有时间给你跑超长测试"）。
- PBMetaD 的 MOLINK 腿（要原生组合器，先写设计）；多 walker。
