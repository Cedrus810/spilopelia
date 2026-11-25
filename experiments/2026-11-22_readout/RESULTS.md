# 边界 CV 读数提速（design_readout O1，2026-11-22）

用户：2026-11-22 "可以"（写设计稿），"可以"（RO1–RO3 按建议）。设计稿 `docs/design_readout.md`。

## 与用户定的不同

RO2 定的是 Steinhardt + hydration + 带 cutoff 的 coordination / contacts 三类都筛对；**实际只改了 Steinhardt**。原因：RV0 实测
hydration 0.4 ms、coordination（24 个）0.1 ms / 次读数，筛对省不出时间，却会改变它们的舍入。

## 改动

`src/om_sampling/backends/torch/steinhardt.py`（改前 `steinhardt_before.py`）：`SteinhardtBlock` 在 `not torch.is_grad_enabled()`（§5.5 只取值读数）且对数
> `FILTER_MIN`（65536）时，按中心分块（每块 ≤ 4M 个距离）算 r² 和与求值相同的 t = clamp((r² − start²)/(end² − start²), 0, 1)，只留 t < 1、非自身的对，
再用原公式求值；LOCAL 对同理（LOCAL 截断）。去掉的对 t = 1、σ 恰为 0。需梯度时（TorchForce 力、string 的 metric）走原来的稠密路径。

## 验证

| # | 结果 |
|---|---|
| RV0（改前，fulda 5090，DHFR 复杂负载，`readout_bench.py`，`rv0_dense.json`） | 一次读数：全部 31 个 CV 225.3 ms；q6w 224.4、path 0.64、hyd 0.41、coord 0.10 ms |
| CPU 检查（181，`check_filter_cpu.py`，400 点 × 400，159600 对） | TorchScript 编译、`jit.freeze` 后 `is_grad_enabled()` 仍在运行时判断（frozen 模块 no_grad / grad 两种结果不同）；筛选 vs 稠密：q6 相对差 0，local_q6 ≤ 1.5e-16；恰在截断上的帧逐位相同；需梯度时的值 == 稠密 |
| RV2（fulda，crd + 3 个扰动帧，`rv24_filtered.json`） | q6w 筛选 vs 稠密相对差 ≤ 2.7e-16；c3（含 q6 的组合）、hyd、ps 逐位相同。全部 CV 的最大差在 coordination（≤ 1.8e-15 相对）——那部分代码没改，是 CUDA 上 `index_add`（原子加）求和顺序本身不固定：**改前的读数在 CUDA 上就不是逐次逐位相同的**（pair CV 与 q6 的 index_add 都是这样） |
| RV3 测试 | fulda：`tests/torch_backend/test_steinhardt.py` 30、`test_cvset.py` 4、`tests/molink/test_molink_steinhardt.py` 16、`_nlist` 12、`test_molink_local_q.py` 11、`test_molink_api_nlist.py` 1 passed；183（plumed4dev）：`tests/plumed_driver/test_steinhardt_plumed.py` 3、`test_local_q_plumed.py` 2 passed |
| RV4 计时 | 一次读数：全部 225.3 → **18.4 ms**，q6w 224.4 → **17.0 ms**（`rv24.log`）。nsys（复杂负载 `--no-metad --neighbor`，3000 步，`--checkpoint-every 20`，跳过 500 步）：读数类 torch kernel 摊到每步 **360.8 → 28.1 µs**；稳态中位数（不含边界步）0.8.10 下 534.8 → 533.5 µs 不变；平均每步约 896 → 562 µs（`nsys_o1b/`，对照 `2026-11-22_q6_csr/nsys_v5/`）。`nsys_o1/` 那次误用了 0.8.8 模块（`complex_workload.py` 当时默认 `build_v12`，已改为默认 `build/molink`），读数部分同样是 28.1 µs |
| 冒烟 | 复杂负载 `--no-metad --neighbor` 3000 步 rc 0（`smoke_A.log`；`--checkpoint-every 1` 每段都写检查点，ms/步主要是检查点开销，不用来比读数） |
