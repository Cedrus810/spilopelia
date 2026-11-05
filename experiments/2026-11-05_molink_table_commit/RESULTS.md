# MOLINK 换表比 TorchForce 慢：拆时间、修复（2026-11-05，181）

来源：`docs/HANDOVER_2026-11-05.md`「待查：MOLINK 换表比 TorchForce 慢」。用户 2026-11-05："你这个 结果 handoff掉（ 怕不是算法问题"；
新窗口："先看看  这个  网格 问题 我们先把 各种 性能问题 修一修"。

## 测的是什么

`PathBMolink.set_values`（宿主墙钟，含一次 `getState(getEnergy)` 等 GPU）每一段单独计时，和 TorchForce `PathBMetaD.set_values` 比。
体系和网格同 `compare.py --pathb`：DHFR，二维 φ/ψ，`grid_bin` 100 → 101×101 周期表（MOLINK 那边 160,000 个样条系数），CUDA mixed，
每项 20 次取中位数。脚本 `breakdown.py`，启动 `run_181.sh`。181（2080 Ti）测时 GPU 空闲（`smoke_181/env.txt`）。
这些主要是**宿主 CPU 时间**，换卡不影响结论的方向；绝对数换机器会变。

## 拆分（修复前，`smoke_181/breakdown.log`）

| 段 | ms |
|---|---|
| 样条系数 `spline_coefficients`（OpenMM `SplineFitter::create2DSpline`，ctypes） | 4.70 |
| **系数转 Python 列表 `[float(x) for x in coeffs]`** | **10.64** |
| （对照：`ndarray.tolist()`） | 2.39 |
| **`MOLINKForce.setTableValues(list)`（SWIG 逐个转 `std::vector<double>`）** | **4.56** |
| `setTableValues(ndarray)`（OpenMM typemap 的 numpy 快路径，molinkforce.i 复用它） | 0.27 |
| `updateParametersInContext`（1.28 MB 同步 H2D） | 0.55 |
| `getState` | 0.60 |
| 合计（生产调用 `set_values` + getState） | **21.76** |
| TorchForce `PathBMetaD`：set_values / getState / 合计 | 4.26 / 1.70 / 5.80 |

**结论：不是算法问题。** 21.8 ms 里约 15 ms 是"16 万个 double 先变 Python 列表、再经 SWIG 逐个转换"。
样条系数本身 4.7 ms，和 TorchForce 那边 OpenMM 在 `updateParametersInContext` 里算同一份系数的代价同量级（TorchForce 的 set_values 4.3 ms 里包含它）。

## 修复

`src/om_sampling/runtime/molink_force.py`：新增 `_table_array`（`np.ascontiguousarray(coeffs, float64)`），
`PathBMolink` / `PathBEABFMolink` 的 4 处 `setTableValues(..., [float(x) for x in ...])` 改成直接传这个数组。原文件备份 `molink_force.py.before`。

## 修复后（`smoke_181_after/breakdown.log`）

- `breakdown.py` 里每次都把 `getTableValues` 读回来和系数逐位比较（`np.array_equal`），20 次全部相同。
- **MOLINK 换表合计 21.76 → 5.78 ms**；TorchForce 同一次运行 5.99 ms。两边现在持平，剩下的大头是样条系数（4.5 ms）。
- 按每 500 步换一次表摊到每步：0.044 → 0.012 ms/step（2080 Ti 宿主时间，参考）。

## 回归

`tests/molink`：**19 passed**（173 s，`tests/_out/molink_2026-11-05_table_ndarray.log`；含 MetaD 表 1D/2D/3D 对拍、eABF 对拍、strict Sidecar 崩溃续跑逐位）。

## 没做

- 样条系数 4.5 ms 没动（OpenMM 自己的算法，TorchForce 那边也付同样的钱）。要拿掉它，得让 Sidecar 直接发系数，或者在 GPU 上算系数，都要改设计。
- strict 下 Sidecar 往返（11-02 测过：JSON 编码表 25 ms、解码 5.5 ms 等，`experiments/2026-11-02_perf_sidecar/RESULTS.md`）仍在关键路径上，这次没碰。
- 5090 上的正式计时（`experiments/2026-11-04_molink_vs_torch_5090/run_fulda_pathb.sh`，自动用到这个修复）没跑，等 fulda。
