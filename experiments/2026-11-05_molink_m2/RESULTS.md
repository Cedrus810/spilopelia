# MOLINK 腿 M2：路径 B（MetaD / OPES 表格、eABF）在 MOLINKForce 上（2026-11-05，181）

设计：`docs/design_molink_leg.md`。K2（表格插值）用户定"走 a"：宿主用 OpenMM 自己的 SplineFitter 算样条系数，模块只求值。
可行性证据：`experiments/2026-11-05_molink_m2_spline/RESULTS.md`（OpenMM CUDA 表格 vs 同一份系数的宿主求值，double 下 ≤ 8e-16）。
只做了正确性；**每步时间没测**。

## 做了什么

| 文件 | 内容 |
|---|---|
| `backends/molink/ost_geom_bias.cu` → 0.2.0 | 可选扩展，0.1.0 的配置不变：CV 种类 6 = `xdiff`（λ 虚拟粒子对 x₂ − x₁）；弹簧项 0.5 κ wrap(s_a − s_b)²；一张 1–3 维表格（系数在 `tables` 缓冲区；1D [y, y'']，2D c[4a+b]，3D c[a+4b+16k]；周期轴平移包回 [min, max)，非周期轴夹到 [lo, hi]，出界后表格那部分力为 0） |
| `backends/molink/ost_spline_host.cpp`（新） | 宿主 C ABI：OpenMM `SplineFitter` 的 1D / 2D / 3D 系数和参考求值 |
| `runtime/molink_force.py` | `spline_coefficients`；`PathBMolink(PathBMetaD)`（metad / opes_metad；检查、夹取界含 8 ulp 内收、`check_inside` 都和 `PathBMetaD` 相同）；`PathBEABFMolink(PathBEABF)`（照常建虚拟粒子对 / bond / tether，然后把 PathBEABF 最后加的 CustomCVForce 换成 MOLINKForce：ξ CV + λ xdiff + 弹簧 + λ 表格 + λ 墙；κ 与墙参数作常数全局参数） |
| `runtime/api.py` | `force_backend: molink` 时路径 B 用 `PathBMolink` / `PathBEABFMolink`；原来"molink 只支持静态 bias"的拒绝去掉 |
| `tests/molink/test_molink_tables.py`、`test_molink_eabf.py`（新）；`test_molink_geom.py` 的 api 测试相应改动 | 见下 |

## 结果（`tests/_out/molink_m2a_2026-11-05.log`、`molink_m2b_2026-11-05.log`）

| 检查 | 结果 |
|---|---|
| MetaD 表格 vs `PathBMetaD`（200 个随机构型，CUDA mixed / double；容差 = PathBMetaD 自己 mixed vs double 差的 3 倍 + double 舍入底） | 1D 非周期：E 1.9e-6（噪声 3.0e-6），F 6.0e-6；1D interval：同；1D 周期：E 4.9e-6（8.3e-6），F 2.0e-4（2.6e-4）；2D 周期：E 2.0e-6（3.6e-6），F 2.4e-4；2D 非周期：E 2.9e-7（3.7e-7）；3D 非周期：E 4.2e-6（8.2e-6），F 1.6e-5（2.6e-5） |
| set_values 后下一次力评估 | MOLINK mixed 与 TorchForce double 一致到 1.3e-7 kJ/mol |
| strict Sidecar MetaD（DoubleWell2D，CV = x，CUDA mixed），带待提交更新时崩溃再续跑 | 位置、速度、colvar 与不中断的运行逐位相同；19 次表提交 |
| eABF vs `PathBEABF`（含虚拟粒子上的力；λ 也放到网格外） | 1D 非周期带两侧墙：E 6.6e-5（噪声 6.6e-5），F 1.4e-4；1D 周期：E 7.3e-5（1.2e-4），F 9.8e-4（3.0e-3）；2D 非周期每轴一面墙：E 8.6e-5（8.6e-5）；2D 周期：E 8.5e-5（6.5e-5），F 1.3e-2（8.1e-3，界 2.4e-2） |
| strict Sidecar 二维 eABF（MullerBrown2D，CV = x, y），崩溃再续跑 | 逐位相同；6 次表提交 |

中途修过一个测试自己的问题：周期测试表的最后一个节点只在数学上等于第一个（cos 构造），OpenMM 的 `createPeriodicSpline` 要求严格相等而报错；改成显式复制第一个节点（和真实 MetaD 表相同）。

**回归（M2 之后）**：`tests/molink` + `tests/api` + `tests/eabf`：65 passed（`tests/_out/molink_api_eabf_2026-11-05_regress.log`）。

## 没做

- **每步时间**（MetaD / eABF 在 MOLINK 上 vs TorchForce 路径 B）：没测。要在空闲的 5090 / 4090 上测。
- 3D 表的 OpenMM CUDA 对照只在 M2 模块对拍里间接覆盖（3d_nonperiodic 那组）。
- 多 walker MetaD 在 MOLINK 上没测（方法层不变，推断能跑）。
- OPES 只通过 `PathBMolink`（与 metad 同一路径）覆盖，没有单独的 OPES runner 测试。
