# MOLINK 换表：2D 样条系数提速，保持与 OpenMM 逐位相同（2026-11-05，181）

用户 2026-11-05："修一修"（回答"要我照 OpenMM 的算法写多线程版、逐位核对吗？"）。起因：MOLINK 路径的表系数由我们调 OpenMM
`SplineFitter::create2DSpline` 在宿主算（决定 K2 (a)），101×101 约 4.5 ms，strict 下每次换表都在关键路径上（`../2026-11-05_molink_table_commit/RESULTS.md`、`../2026-11-05_md_commit/RESULTS.md`）。

## 源码依据

OpenMM 8.5.2 `openmmapi/src/SplineFitter.cpp`（GitHub tag 8.5.2，`upstream/SplineFitter.cpp`，只读参考）。2D 是单线程（3D 已经用 OpenMM 自己的 ThreadPool）。
`objdump` 看 libOpenMM 的 `create2DSpline`：没有 FMA 指令。

## 做了什么

`src/om_sampling/backends/molink/ost_spline_host.cpp` 新增 `ost_spline2d_mt(nx, ny, x, y, values, periodic, c_out, nthreads)`：
- 行 / 列一维样条与节点导数：OpenMM `createNatural/PeriodicSpline` + `solveTridiagonalMatrix` + `evaluateSplineDerivative` 的代码照抄（`Axis1D`），
  只把只依赖网格轴的量（矩阵、消元的 gamma[i] / beta[i]、Sherman–Morrison 的 z）每个轴算一次，而不是每行算一次——同样的运算、同样的操作数，所以是同样的 double；节点导数保留 OpenMM 的二分查找和表达式；周期端点不等时照 OpenMM 抛错（返回 −2，Python 报 ValueError；以前 OpenMM 的 C++ 异常会穿过 ctypes）。
- 16 个系数：OpenMM 的循环逐字照抄（int 权重，m = 0..15 顺序累加），直接写进扁平输出。
- 编译 `-O3 -ffp-contract=off`（`build.sh`，宿主库原来是 -O2）。
- `ost_spline2d`（直接调 OpenMM）保留作参照。`runtime/molink_force.py` 的 `spline_coefficients` 2D 改调 `ost_spline2d_mt`，线程数 `OM_ES_SPLINE_THREADS`（默认 1）。1D、3D 不变。
- 旧库备份 `libost_spline_host.so.before`。

## 逐位核对（`verify.py` → `verify.log`）

78 张随机表（形状 3×3 … 211×111、2×5；周期 / 自然；均匀 / 非均匀轴；5 % 的值恰为 0，覆盖符号零）× 线程数 1 / 2 / 3 / 8 / 32 = 390 次比较，
按 uint64 比（−0.0 与 0.0 也算不同）：**全部与 OpenMM `create2DSpline` 相同**。周期端点不等 → −2。

## 计时（181，宿主墙钟，ms）

C++ 里交替计时、输出预分配（`bench_mt.cpp`；`bench_mt.log` = 只多线程 -O2，`bench_mt_O3.log` = -O3，`bench_mt_axis.log` = 最终版），中位数 60 次：

| 表 | OpenMM | 最终版 1 线程 | 4 线程 | 8 线程 | 16 线程 |
|---|---|---|---|---|---|
| 211×111 | 12.29 | 5.65 | 4.31 | 2.95 | 2.98 |
| 101×101 | 5.38 | 2.59 | 1.97 | 1.85 | 2.59 |

181 上同一个 OpenMM 调用的计时在 3.7–5.4 ms（101×101）之间漂，所以只看同一次运行里的比值：单线程约快 2.1–2.2 倍；多线程每个阶段都要起线程，收益小且不稳，默认不用。

**端到端（`../2026-11-05_molink_table_commit/smoke_181_spline_mt/`，DHFR、101×101 周期表，`PathBMolink.set_values` + getState）**：
系数 4.5 → 2.6 ms，**换表合计 5.78 → 3.83 ms**；同一次运行里 TorchForce `PathBMetaD` 5.82 ms（它的样条在 OpenMM 内部，改不到）。
（今天的累计：21.8 → 5.8 → 3.8 ms。）

## 回归

`tests/molink`：**19 passed**（`tests/_out/molink_2026-11-05_spline_mt.log`；含 2D MetaD / eABF 表对拍 vs TorchForce 路径 B、strict Sidecar 崩溃续跑逐位）。

## 没做

- 系数那段跳过零权重能更快，但会改变符号零，不再逐位相同，没做。
- 常驻线程池（去掉每阶段起线程的开销）没做；`-march=native` 没用（库在 NFS 上给多台机器用）。
- 1D、3D 没动（1D 很便宜；3D OpenMM 已多线程）。
