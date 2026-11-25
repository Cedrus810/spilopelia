# PTP1B 前基础代码 B1（trig）/ B2（cvpath）（2026-11-22）

设计：`docs/design_ptp1b_base.md` §1 / §2；约定：`docs/physics_contract.md` §1.6。
用户 2026-11-22 "好了继续"（Claude 理解为 B1–B5 按建议，见设计稿"未确认"）。

## 改了什么

| 层 | 文件 | 内容 |
|---|---|---|
| spec | `spec/cv.py` | kind `trig`、`cvpath`；`DERIVED_KINDS = (combine, trig, cvpath)` |
| 依赖 | `cv/selection.py` | 拓扑序 / 深度 / 闭包对三种派生 CV 通用；trig 周期参数要整数倍数；`derived_rows`、`cvpath_value`（numpy 参考 + 梯度） |
| 参考 | `cv/reference.py` | trig 行、cvpath |
| Torch | `backends/torch/cvset.py`、新 `backends/torch/cvpath.py` | combine 层加行函数（无 trig 时走原表达式）；cvpath 块按层在组合行之后求值（输出槽是 buffer，不在 forward 里建张量） |
| MOLINK | `runtime/molink_force.py`、`backends/molink/ost_geom_bias.cu` **0.8.14** | `comb_func`（0 幂、1 cos、2 sin、3 CVPATH；缺省 = 全 0，走 0.8.13 路径）；`cp_*` 表，帧放设备内存（第一次 enqueue 上传）；≤ 8 条 path、每条 ≤ 8 参数、≤ 64 帧 |
| PLUMED | `diagnostics/plumed_driver.py` | trig → `CUSTOM`；cvpath → `FUNCPATHGENERAL` + 参考文件 |
| 其他 | `cvgraph/plan.py`、`runtime/openmm_torchforce.py`、`diagnostics/native_mirror.py` | 派生 CV 闭包；native mirror 支持 trig，cvpath 明确报"不支持" |

构建：`build_v1`（只有 trig）、**`build_v2`（trig + cvpath，0.8.14 候选）**；`build/molink/` 仍是 0.8.13，**没换**（等用户）。

## 验证

181 CPU（openmm_dev）：
- `tests/spec/test_trig_spec.py` 8 passed、`tests/spec/test_cvpath_spec.py` 10 passed：报错、手写公式（≤ 64 eps）、cvpath 对不减 D_min 的 PLUMED 写法（相对 1.2e-15）、梯度对中心差分（≤ 1.5e-9，h = 1e-6）、远离 path 时 z 有限、Torch CVSet（cvpath ∘ combine ∘ cvpath）对 numpy 6.7e-16。
- `tests/plumed_driver/test_trig_plumed.py` 2 passed（Reference 平台，plumed4dev）：trig 对 `CUSTOM` CV ≤ 2.0e-12、E 7.2e-11、F 1.9e-9；cvpath 对 `FUNCPATHGENERAL` CV ≤ 2.3e-12、E 3.1e-11、F 6.9e-10（容差 1e4 eps，同 test_plumed）。
- 回归 `tests/spec tests/torch_backend/test_cvset.py tests/api -m cpu`：107 passed。

fulda 5090（canna python，`OM_ES_MOLINK_MODULES=build_v2`，`run_fulda.sh` / `run_fulda2.sh`，日志 `tests/`）：
- `tests/molink` 全部默认路径文件：全过（含新 `test_molink_trig.py` 7 passed、`test_molink_cvpath.py` 13 passed；第一次 cvpath 有 2 个失败是测试用例本身：pq 的帧离起点太远被钉在末帧、所选原子力 0.8 < 1；改帧位置和 κ 后全过，对拍数字两次都在界内）。
- trig：MOLINK vs TorchForce double 在 3× 噪声 + 1e3 eps 内；有限差分过；**不含 trig / cvpath 的嵌套 combine 配置 0.8.14 与 0.8.13 逐位相同**；create 报错按原因。
- cvpath（DHFR，torsion 帧跨 ±π）：MOLINK vs TorchForce double E 1.0e-3（界 1.8e-2）、F 1.9e-2（界 0.66）；有限差分 1.7e-4（界 0.70）。

## 未做

- `build/molink/` 换 0.8.14：等用户说"换"。
- 复杂负载（`complex_workload.py`）没在 0.8.14 上重测；不含新行的配置走 0.8.13 的同一路径（上面逐位检查）。
