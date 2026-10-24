# S-V3 计划表：极坐标 CV 下的度规检查（2026-10-22 按 T2 修订；待用户定参数并说"跑"）

来源：`docs/design_string.md` §3 S-V3，§4 S3（度规）、S5（scale）、S6（参数由用户给）；`docs/STATUS.md` 待办 T2（用户 2026-10-22：先把参考解在实际三维模型上算准，再真实跑一次错误度规的反向对照，主要看路径位置）。

修订记录：第一版（16:49）的参考解按二维柱半径近似，反向对照只在参考解里做；两处都按 T2 改了。

## 要回答的问题

CV 改为极坐标 (r, φ)（nm 和 rad 混合）时：
1. 用读数度规 M 跑的有限温度 string，是否收敛到 W_κ 在正确 M̃ 下的 MFEP？
2. 用错误度规 M = I/m 跑的 string，是否收敛到 W_κ 在 M = I/m 下的 MFEP，并且和第 1 条明显分开？

## 设置

| 项 | 值 | 说明 |
|---|---|---|
| 体系 | 和 S-V2 同一个粒子（12 Da，`MullerBrown2D`），Reference 平台，Langevin 300 K、5/ps、2 fs；锚点 P0 = (P, 0)、P1 = (P, 1)、Aref = P0 + (cos α0, sin α0, 0)，质量 0 | `sv3_case.py` |
| CV | r = distance(P0, 粒子)（三维距离），φ = torsion(Aref, P0, P1, 粒子)。已核对：φ 就是从 α0 起逆时针的方位角，和 z 无关；读数得到的 M 正好是 diag(1/m, 1/(m ρ²)) | 冒烟 `sv3_smoke/` |
| **与设计稿不同**：z 约束 kz 从 60 改为 60000 kJ/mol/nm² | 参考解现在按实际的三维模型精确计算，不再需要 ρ ≈ r 的近似；保留硬约束的原因是 kz = 60 时 σ_z = 0.20 nm，在 r ≈ 0.3 nm 附近粒子有不小的概率跑到轴上（ρ → 0），那里 φ 没有定义、1/ρ² 发散 | |
| P、α0 | P = (0, 0.6) nm，α0 = 235°：r 在 0.31–0.66 nm，φ 在 −1.37 到 1.10 rad，不跨分支切割；1/ρ² 沿路径变化约 5 倍 | **请确认** |
| κ | κ_r = 2000 kJ/mol/nm²（σ_r = 0.035 nm），κ_φ = 320 kJ/mol/rad²（σ_φ = 0.088 rad，r ≈ 0.4 nm 处约 0.035 nm） | **请确认** |
| scale（S5） | r 用 1 nm，φ 用 0.4 rad | 只影响 image 沿路径的分布，不影响 MFEP；参考解用同一组值。**请确认** |
| string | 16 个 image，每次迭代 2000 步，丢弃 500 步，自由端点，初始为极坐标下的直线；h = 1.0386e-3（正确度规时步长比例 λ 0.17–0.29；M = I/m 时 0.17） | 同 S-V2 |
| 规模 | 每个 run 150 次迭代（每个 image 30 万步）；平台按 S-V2 估计从第 75 次左右开始 | |

## 参考解（已算）

`sv3_reference.py --model 3d`，结果在 `sv3_reference.json`（`sv3_reference.log`）：在实际三维模型上求积分，坐标 (r, φ, z)，体积元 r dr dφ dz，z 用 12 点 Gauss–Hermite，r 和 φ 各取 ±6σ、81 点；同时得到约束平均力 κ(z − ⟨θ⟩) 和平均度规 M̃ = diag(1/m, ⟨1/ρ²⟩/m)。零温 string 用同样的 N、h、scale 和重参数化，从二维近似的解出发迭代 800 次（末次位移：正确 M̃ 3.3e-16，M = I/m 1.8e-9）。
- 网格收敛：121 点 × 20 个 z 节点与 81 × 12 相比，平均值差 1.8e-8，⟨1/ρ²⟩ 相对差 7e-9；网格放宽到 ±20σ 时梯度差 1e-4 kJ/mol/nm。
- 二维近似带来的误差：路径 6.2e-5 nm，剖面 2.3e-4 kJ/mol（`sv3_reference_2d.json` 是旧的近似解，留作对照）。
- 正确 M̃ 和 M = I/m 两条 MFEP 在平面内最多相差 **0.064 nm**（image 13），rms 0.021 nm；势垒只差 0.1 kJ/mol（22.08 对 22.17），所以要看路径。

## 代码改动（为反向对照）

`StringMethod` 新增可选项 `sidecar.string.fixed_metric`（d × d 对称正定矩阵）：给了就所有 image 都用它演化，日志里另外记读数平均度规 `metric_readout`；不给时行为不变（S3）。测试 `tests/string/test_string_method_options.py`（5 项：默认用读数度规、固定度规被使用且与直接调用 `iterate` 逐位一致、反向对照、非法矩阵被拒）。`sv3_run.py --wrong-metric` 传 M = I/m（run id `sv3w`）。

## 运行

| 项 | 正确度规 | 错误度规（反向对照） |
|---|---|---|
| 命令（项目根目录，PID 记到 `pids.txt`） | `PYTHONPATH=src setsid nohup /home/ruigengji/miniforge3/envs/openmm_dev/bin/python experiments/2026-10-21_string/sv3_run.py --outdir experiments/2026-10-21_string/sv3_run --total 300000 > experiments/2026-10-21_string/sv3_run.log 2>&1 < /dev/null &` | 同左，加 `--wrong-metric`，输出 `sv3w_run/`、`sv3w_run.log` |
| 节点 | 181（两个 run 同时跑：34 个单线程进程，181 有 40 个物理核；先看负载） | 同左 |
| 预计耗时 | 依据：冒烟实测 587 步/秒（181 空闲），S-V2 在 load 约 25 时 217 步/秒 → 两个同时跑，每个 30 万步约 **10–25 分钟** | |
| 可续跑 | 可以（同一条命令从共同 checkpoint 接着跑） | 同左 |
| 输出 | 每个约 100 MB（按 S-V2） | |

## 分析（`sv3_analyze.py`，跑完后做，不设通过线）

1. 每次迭代 string（换成 xy 坐标）到两条参考折线的 rms 和最大距离，判断平台；
2. 平台段的平均 string：每个 image 到两条参考折线的平面距离（反向对照看这个）；相对自己那条参考的固定法向偏离和分块 SE（T1 发现分块 SE 约小 2 倍，这里只拿它和 0.064 nm 的间隔比）；
3. 在日志记下的中心上，测到的平均力和三维求积分的精确值比较。冒烟（3 次迭代）里有几个分量三次迭代同号、2–3σ，迭代次数太少下不了结论，正式 run 里看；
4. 剖面和"同一条 string 上精确梯度的梯形积分"比较。

已用旧冒烟数据试过分析脚本，能跑通。
