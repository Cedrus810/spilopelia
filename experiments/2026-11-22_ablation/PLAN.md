# 1120-07 共享描述符消融：计划表（2026-11-22，未跑，等用户"跑"）

用户 2026-11-22："1120-07 消融要等大卡； - 1120-08 多 bias / 多 walker 合同 可以做了  都可以开干"。
TODOLIST 1120-07：固定 CV 定义、输出和 bias，比较现有执行 / 图执行关共享 / 图执行开共享；高共享与少共享负载；计数几何评估、launch、临时存储、VJP 与归约；复用 1120-04 计时协议；原子力与能量一致；给完整 Job 成本。

## 三个臂

| 臂 | 是什么 |
|---|---|
| A0 现有执行 | TorchForce 腿（`bench` 后端 `torch`） |
| A1 图执行关共享 | MOLINK 一个模块，`pair_share` 关（同原子对在不同 CV 里各算一次，相同 RMSD 不合并）：`bench` 后端 `molink_noshare` |
| A2 图执行开共享 | 同上开共享：`bench` 后端 `molink` |
| （完整 Job 另加）S1 merge | 静态墙 + OPES 表放一个模块 vs 两个模块（`run.cv_sharing` true / false） |

## 负载（PTP1B closed 起点，48,652 原子，`experiments/2026-11-22_ptp1b_cv/layer_*.yaml`）

| 负载 | 共享程度 | 内容 |
|---|---|---|
| W-C2（对照） | 无 pair | 20 个二面角类 CV |
| W-C3（高共享） | cnet 796 个接触与 α3–α6 coordination（117 × 144 = 16,848 对）有重叠的原子对、同一开关函数 | C1–C3 |
| W-C5（全量） | 加 path（s / z 共帧）与水合（293k 对） | C1–C5 |

## 步骤与资源

| # | 命令 | 节点 / GPU | 预计耗时（依据） | 续跑 | 输出 |
|---|---|---|---|---|---|
| 1 | CPU：三负载的 CVGraph 计划报告与模块配置计数（唯一 pair、共享 pair、MSD 项） | 181 CPU | < 1 min | 重跑覆盖 | `counts.json` |
| 2 | `bench` 三负载 × {openmm, torch, molink_noshare, molink}，对拍 + 3 轮 × 10,000 步轮换 | fulda 5090（看 `nvidia-smi`，告诉 molink 窗口） | 约 12 min：冒烟实测单轮 2000 步每后端 4–8 s（含建 Context），10k 步 ≤ 1.4 ms × 10k = 14 s / 次，36 次 + 对拍 | 每个 bench 目录独立，重跑跳过已完成的负载 | `bench_W*/bench.json` |
| 3 | nsys：每负载 × {molink_noshare, molink} 各 5,000 步，按 kernel 汇总时间、launch 数 | fulda | 约 6 min（6 次 × ~1 min） | 重跑覆盖 | `nsys_*/` |
| 4 | 完整 Job：W-C3 + OPES 表 (dwpd, rwpd)，`cv_sharing` true / false，各 20,000 步（含 Sidecar、checkpoint、读数） | fulda | 约 4 min（2 × ~1 min + 启动） | api.Job 本身可续跑 | `job_*/run.json`、计时 |

合计约 25 分钟 GPU（fulda）。输出目录 `experiments/2026-11-22_ablation/`。模块：0.8.14 候选（`experiments/2026-11-22_ptp1b_base/build_v2`），或换进 `build/molink/` 后的同一版本。

与 TODOLIST 说的不同：DHFR 复杂负载（`complex_workload.py`）这次不做消融（它没有关共享的开关，要加参数）；先只做 PTP1B 三个负载。
