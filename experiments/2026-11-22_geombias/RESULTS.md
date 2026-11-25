# ost_geom_bias 0.8.13：geomBiasKernel 的 pow、Steinhardt CSR 建表（2026-11-22，用户"继续搞啊 现在大头？"）

fulda RTX 5090，DHFR 复杂负载（31 个 CV，`--no-metad --neighbor`），nsys 3000 步跳过 500；对拍 `diag_bitwise.py`（MOLINK 力单独一组，crd + 3 个扰动帧）。

| 改动 | 结果 |
|---|---|
| geomBiasKernel（单线程）：COMBINE / 墙的指数 0 / 1 / 2 走 `powi_fast`（0 → 1，1 → x，2 → x·x），其余仍 `pow` | 40.4 → **16.0 µs**；对 0.8.12 逐位相同（本负载指数只有 1 和 0；CUDA 的 pow(x, 1) 实测与 x 逐位相同）。指数 2 的 x·x 可能与 pow 差 1 ulp，本负载没有走到，`test_molink_geom`（墙 vs TorchForce）通过 |
| CSR 计数一遍顺带暂存保留的 (中心, 行)（warp 聚合原子追加），填充只读暂存区 | 第一版：计数 21 → 27、填充 21 → 17.6（填充按邻居表容量开 grid，大部分 block 空转）；**填充改为 1024 个 block（grid-stride）后 3.6 µs**；两遍合计 42 → **30.6 µs**；逐位相同 |
| 合计（sm_120 测试构建 `build_fill1024`） | 墙钟中位数 0.8.12 499.9 → **462.8 µs** |

定稿构建 `build_v2`（四个架构）：对 0.8.12 逐位相同；Steinhardt 16、_nlist 12、local_q 11、geom 6、api_nlist 1 passed（`run_v2.log`）；同一逻辑的 `build_v1`（填充 grid 未改）跑过整套 `tests/molink` 185 passed（`run_v1.log`）。

## 换入 build/molink

- 09:45 换成 0.8.13（用户"可以 换"；0.8.10 = `experiments/2026-11-22_q6_csr/build_v5`，cmp 相同）：默认路径 `tests/molink` 18 个文件 185 passed（fulda，`default_molink_0813/`、`run_default_molink.log`）。
