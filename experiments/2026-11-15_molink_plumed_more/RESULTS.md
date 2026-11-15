# MOLINK 直接对 `plumed driver`：gyrate / 组点 / 二级结构（2026-11-15）

STATUS 工作顺序第 4 项收尾；用户 2026-11-15："好的 然后 还有哪里 没做完 （ 等一起 做完了 跑回归"。之前 MOLINK 这几类只和 TorchForce 腿对过（TorchForce 腿对过 PLUMED）。
做法同 `experiments/2026-11-14_molink_plumed_rmsd/`：181 上 plumed4dev（CPU）算参考，fulda 上 MOLINK（CUDA double，`build/molink/` = 0.8.6）算；坐标先舍入成 float32 给两边；
容差：CV 1e4 eps64 · max|s|，能量 1e4 eps64 · max|E|，力 1e4 eps64 · max|F| + 2^-31 + 2 eps32 · max|F|（每帧）。`parity2.py`、`run_molink.sh`。

**结果：两组都通过**（`parity_protein.log`、`parity_dhfr.log`）。

| 用例 | CV | CV 读数差（最大） | 能量差 | 力差（\|F\| 上限） |
|---|---|---|---|---|
| protein（`test_gyrate_position_ss_plumed.py` 的合成两链蛋白，4 帧） | gyrate 几何 / 质量、position 单原子 / 组点、alpharmsd drmsd / optimal、antibetarmsd drmsd / optimal | ≤ 4.2e-14 | 7.3e-12（界 2.6e-11） | ≤ 5.8e-7（界 7.1e-6；29.8） |
| dhfr（crd + 4 个扰动帧） | gyrate 159 CA、gyrate 1268 重原子（质量；分子跨度超过半个盒长）、600 / 600 质心距离、三个残基组质心的 angle、四个的 torsion | ≤ 9.2e-14 | 5.5e-12（界 7.7e-11） | ≤ 5.7e-8（界 3.4e-7；1.43） |

dhfr 一组包括 11-15 修过的大组（gh、db）：0.8.6 的链式规则下和 PLUMED 一致到双精度地板。

注意：fulda 开跑时 GPU 显示 99 %、512 MiB（别人的进程；跑完再看已空，没查到是谁）。这次只跑了一两分钟，可能干扰了对方；以后开跑前先看占用。

## Steinhardt（`parity_st.py`，2026-11-15）：力通过，能量超出双精度地板 2–4 倍——模块内部 Q 的精度问题（未解决）

PLUMED 输入同 `test_steinhardt_plumed.py` / `test_local_q_plumed.py`（`SWITCH={CUSTOM …}`，CV 用 PLUMED 自己的向量 / 矩阵拼，RESTRAINT AT 0.2 KAPPA 500）；
40 个随机点、正交周期盒、4 帧（float32）。fulda 开跑前 GPU 0 %（中间有别的项目的 `benchmarks/afir_mc` 在跑时 Claude 等它跑完才上卡）。

| 用例 | CV 读数差 | 能量差（界 = 1e4 eps64 · max\|E\|） | 力差（界） |
|---|---|---|---|
| q4a（q4 一组） | 9.3e-15 | 6.9e-12（8.0e-12） | 4.5e-7（2.8e-6） |
| q6ab（q6 两组） | 1.5e-14 | **9.3e-11（4.6e-11）** | 3.3e-6（2.1e-5） |
| lq6（local_q6） | 4.5e-14 | **3.3e-11（8.7e-12）** | 2.6e-6（2.2e-5） |

区分检查（`diag_st_energy.py` / `.log`，同一组帧，CUDA double）：由能量反推的 Q（AT ± √(2E/k)）和 PLUMED 的 Q 之差——

| 用例 | MOLINK | TorchForce 腿 |
|---|---|---|
| q4a | 1.8e-13 | 9.3e-15 |
| q6ab | 6.4e-13 | 1.5e-14 |
| lq6 | 1.3e-12 | 4.5e-14 |

TorchForce 腿到 1e-14，MOLINK 模块内部的 Q 相对误差 ~1e-12（30–50 倍）。物理上可忽略、力在界内，但说明模块的 Steinhardt 求值链里某一步精度不如应有的；**原因没找到**：
主机端 Y_lm 系数（三项递推，有理数，分母小）不像来源；float 预筛只决定"看不看"，不进数值。没有放宽容差。

## 没做

- 上面 Steinhardt 模块内部 Q 精度（~1e-12 相对）的原因。
