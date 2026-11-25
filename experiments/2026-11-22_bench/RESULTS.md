# B3：同构型性能基准框架冒烟（2026-11-22）

设计：`docs/design_ptp1b_base.md` §3（B3）。代码：`src/om_sampling/bench.py`（`python -m om_sampling.bench CONFIG --outdir DIR`）。
配置：`ala2_cpu.yaml`（Reference，181）、`ala2_cuda.yaml`（CUDA mixed，fulda）：phi / psi / 距离 / 角度 / combine，弱谐振子 + 墙（冻结静态偏置）。

## 结果

| 运行 | 对拍 | 计时（ms/步，中位数） |
|---|---|---|
| 181 Reference（`smoke_cpu_181`） | PLUMED vs TorchForce double：dE 7.0e-13（界 1.5e-10）、dF 5.1e-11（界 2.8e-10）、CV 1.2e-13 | openmm 81–83、torch 83–85、plumed 81–85（CPU，无意义，只为跑通） |
| 181 Reference，`OM_ES_BENCH_PERTURB=plumed:1.01`（`smoke_cpu_181_perturb`） | PLUMED dE 0.69、dF 1.25 → **拦下，不计时** | — |
| fulda 5090 CUDA mixed（`smoke_fulda`，2 轮 × 5000 步） | MOLINK dE 1.4e-5（界 7.3e-5）、dF 1.3e-3（界 4.1e-3）；PLUMED dE 6.7e-13、dF 2.7e-6、CV 1.2e-13 | openmm 0.073、molink 0.084、plumed@1 0.154–0.161、plumed@4 0.182–0.189、torch 0.501 |

ala2（2269 原子）太小，计时只说明框架跑通，不作性能结论。

## 冒烟中修的问题

1. PLUMED 腿没把 `1:N` 这类原子名换成序号 → 和 PathABias 一样先 `resolve`。
2. double 精度下噪声参考腿与基准重复 → 跳过。
3. PLUMED 腿的舍入底：独立实现，用 tests/plumed_driver 的 1e4 eps（MOLINK 仍 1e3 eps，同 tests/molink）。
4. PLUMED 从 C++ 写 stdout，和结果行交错 → worker 结果写 `result_*.json`。
5. CUDA 下 COLVAR 为空：openmm-plumed 只在 step 号变化时调 update（`PlumedForceImpl.cpp:145`），PRINT / FLUSH 在 update 里 → 对拍前 `setStepCount(1)`（坐标不变）；空 COLVAR 现在算不通过。
