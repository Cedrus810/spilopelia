# 1120-04 PTP1B 复杂度性能基准（2026-11-22，fulda RTX 5090）

用户 2026-11-22：Claude 问"要我…把 1120-04 的正式基准（带 PLUMED 线程扫描）也排上 fulda 吗？" → "是的 带上 你先写 他的那个cv"。
脚本 `run_bench.sh`，日志 `run_bench.log`（C1–C3、C5）、`run_bench_c4.log`（C4 重跑），结果 `bench_C*/bench.json`。

**条件**：PTP1B closed 起点（48,652 原子，`../2026-11-22_ptp1b_system/`），层配置 `../2026-11-22_ptp1b_cv/layer_C*.yaml`（冻结谐振子，κ = 1，中心在两起点之间）；CUDA mixed，LangevinMiddle 2 fs，PME 1.0 nm，HBonds；MOLINK 模块 0.8.14 候选（`../2026-11-22_ptp1b_base/build_v2`）；openmm-plumed = `plumed_all` 构建，PLUMED 线程 1 / 4 / 8 / 16 / 24（fulda Ultra 9 285K，24 核）；canna 的 openmm_dev（OpenMM 8.5.2、torch 2.12.0）。先对拍（全部在界内），再 3 轮 × 10,000 步轮换计时（预热 1,000 步），无 profiler。

## ms/步（3 轮中位数）

| 层 | OpenMM | MOLINK | TorchForce | PLUMED 最好（线程） | PLUMED 1 / 4 / 8 / 16 / 24 |
|---|---|---|---|---|---|
| C1（2 CV） | 0.209 | 0.226 | 0.648 | 0.407（24） | 0.518 / 0.527 / 0.498 / 0.479 / 0.407 |
| C2（22） | 0.209 | 0.293 | 0.786 | 0.520（1） | 0.520 / 0.556 / 0.623 / 0.659 / 0.620 |
| C3（24，17,644 pair） | 0.208 | 0.303 | 0.898 | 0.716（4） | 0.734 / 0.716 / 0.718 / 0.773 / 0.770 |
| C4（28，+ cvpath、pathmsd） | 0.208 | 0.375 | 1.292 | 0.764（1） | 0.764 / 0.790 / 0.838 / 0.867 / 0.903 |
| C5（29，+ 水合 293k 对） | 0.209 | 0.422 | 1.411 | 不支持（水合无 PLUMED 形式） | — |

## 增量 ΔT = T − T_OpenMM（µs/步）与 S = T_PLUMED最好 / T_MOLINK

| 层 | ΔT MOLINK | ΔT TorchForce | ΔT PLUMED | S |
|---|---|---|---|---|
| C1 | 17 | 439 | 198 | 1.80 |
| C2 | 84 | 577 | 311 | 1.77 |
| C3 | 95 | 690 | 508 | 2.36 |
| C4 | 167 | 1084 | 556 | 2.04 |
| C5 | 213 | 1202 | — | — |

ns/day（2 fs）：OpenMM 828；MOLINK C1 765 → C5 410；PLUMED 最好 C1 425 → C4 226；TorchForce C1 267 → C5 122。

## 对拍（TorchForce double 为参考）

全部在界内。PLUMED 覆盖 C1–C4：C3 的接触用 2026-11-22 新写的 PLUMED 形式（`COORDINATION` / `PAIR` / `CONTACTMAP`，contract §1.1）；C4 第一次 PATHMSD s 差 5e-5（我们的插值帧是全精度，PLUMED 从 PDB 读 0.001 Å 舍入的帧，λ = 5665 nm⁻² 把差放大）→ 清单里把帧舍入到 1e-4 nm 后重跑：CV ≤ 1.4e-12、dF 4.8e-5（界 1.2e-2）。

## 注意

- PLUMED 的轮间离散到 18%（C1 @8 线程），GPU 三个后端 < 0.6%；PLUMED 的线程最优在各层不同（C1 24 线程、C2 / C4 1 线程、C3 4 线程），说明在这个规模上 PLUMED 的 CPU 计算不是主要成本、线程同步开销与 GPU↔CPU 传输占主导【推断】。
- MOLINK 的 ΔT 主要在 geomBiasKernel（单线程；C3 72 µs、C5 140 µs，见 `../2026-11-22_ablation/RESULTS.md` nsys）。
- 单一起点、冻结偏置；自适应作业的整体成本（Sidecar、换表、checkpoint）是 1120-04 第二步，没做。
