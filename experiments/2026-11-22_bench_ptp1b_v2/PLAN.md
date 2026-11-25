# 体现优势第 1、2 层 + PTP1B 平衡：计划表（2026-11-22，未跑，等用户"跑"）

用户 2026-11-22："可以 然后  我们接下来 要做啥。。。 主要是 咋体现优势"；"总之 可以 来（慢慢来。。同意吧 todo 里挂着"。

| # | 内容 | 节点 / 资源 | 预计耗时（依据） | 续跑 | 输出 |
|---|---|---|---|---|---|
| 1 | 第 1 层重测：1120-04 基准 C1–C5，`build/molink` = 0.8.15，协议同上午（对拍 + 3 轮 × 10,000 步轮换，PLUMED 1 / 4 / 8 / 16 / 24 线程） | fulda 5090 + 24 核（先看 `nvidia-smi`，告诉 molink 窗口） | 约 18 min（上午同协议实测 12:43–12:56 + C4 4.5 min） | 层目录有 `finished` 就跳过 | `bench_C*/` |
| 2 | 第 2 层：完整自适应作业，C3 层 CV + OPES_METAD(dwpd, rwpd)（σ 0.02 / 0.004 nm，barrier 30 kJ/mol，pace 500），三后端各 2 次 × 50,000 步（100 ps）：MOLINK、TorchForce（`api.Job`，含 Sidecar / checkpoint / 读数）、openmm-plumed（同 CV + PLUMED `OPES_METAD` 同参数，按 SERT `sert_plumed.py` 的写法，最佳线程取第 1 步的结果） | fulda | 约 8 min（单步 0.23 / 0.90 / 0.72 ms × 50k ≈ 12 / 45 / 36 s，加启动，× 2） | `api.Job` 可续跑；PLUMED 腿每次重来 | `job_*/`、`timing.json` |
| 3 | PTP1B 两起点短平衡：NVT 310 K 各 1 ns（之后 1120-05 试点用） | fulda | 约 4 min（0.209 ms / 步 × 500k ≈ 105 s × 2） | 有 checkpoint | `../2026-11-22_ptp1b_system/{closed,open}/equil_*` |

合计约 30 分钟 fulda。第 2 步要先写 PLUMED 的 OPES 腿脚本（新代码，冒烟一次）。
与 TODOLIST 的不同：1120-04 第二步只做 C3 一层、每后端 2 次，作为"自适应机制不吃掉优势"的第一组证据，不是完整的复杂度曲线。
