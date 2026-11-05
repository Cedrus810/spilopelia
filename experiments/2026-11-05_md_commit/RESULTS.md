# strict 下 MD 提交（11.5 ms / 次更新）拆分（2026-11-05，181）

用户 2026-11-05："修"（回答"要我接着拆这 11.5 ms、能修的修掉吗？"）。11.5 ms 来自 `../2026-11-05_sidecar_binary_tables/analyze_timing.log`
的 commit(set_values) 段（RESULT 解码完 → 提交完），ala2 二维 OPES，211×111 周期表，TorchForce `PathBMetaD`，CUDA mixed。

## 拆分（`breakdown.py` → `smoke_181/breakdown.log`，同体系同表，中位数 30 次，宿主墙钟；181 2080 Ti，GPU 空闲）

| 段 | ms |
|---|---|
| 新旧表比较（list `!=`） | 0.001（第一个元素就不同时提前退出；最坏 23k 次比较，没测） |
| `[float(v) for v in values]` | 0.62 |
| `Continuous2DFunction.setFunctionParameters`（list） | 0.73 |
| **`CustomCVForce.updateParametersInContext`** | **8.52** |
| `set_values` 合计 | 9.82 |
| 写日志一行 + flush（NFS 项目目录 / `/dev/shm`） | 0.010 / 0.003 |
| json 一行 | 0.016 |
| 提交后的 `step(1)` + getState vs 不换表 | 2.51 vs 2.46（没有额外的隐藏开销） |

运行中测到的 11.5 ms 比这里的 9.8 ms 多约 1.7 ms，和"运行中各阶段比离线慢"同一现象，没拆。

## 8.5 ms 是什么（`spline_only.log`）

OpenMM `SplineFitter::create2DSpline`（周期）单独计时：211×111 → 9.48 ms，101×101 → 3.87 ms，51×51 → 0.97 ms，和节点数成正比（约 0.4 µs/节点）。
`updateParametersInContext` 的 8.5 ms 与它同量级，所以**MD 提交基本就是 OpenMM 在重算样条系数**。这是推断：OpenMM 的 .cpp 源码本地没有，
没有逐行核对 `updateParametersInContext` 里做了什么；没跑能区分"样条"和"其他"的检查（例如同一张表重复提交）。

## 结论

- TorchForce 路径：这 8.5 ms 在 OpenMM 内部，我们改不到；只能用更小的网格（时间和节点数成正比）。
- 列表转换（0.6 + 0.7 ms）：改成传 ndarray 净省不到 0.5 ms（`self.values` 仍要是 Python list，给 `state.json` 和比较用；`np.asarray` 本身约 0.5 ms），**没改**。
- MOLINK 路径：系数由我们自己的宿主库算（`spline_coefficients`，同一个 OpenMM 函数，同样的耗时），这一步可以做快（多线程 / GPU），但要么照抄 OpenMM 的算法保证逐位一致，要么接受舍入级差异（涉及用户决定 K2 (a)），没做。
