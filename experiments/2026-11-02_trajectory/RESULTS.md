# 2026-11-02 · 轨迹输出 `run.trajectory`（需求：ABFE_IBS 会话 abfe-ibs-64；用户："1 你先做了  1 优先级极高"）

## 做了什么

- `runtime/trajectory.py`（新）：DCD 写入器。头部与 `openmm.app.DCDFile` 逐字节同一布局（CHARMM、小端、Å、float32、晶胞用长度 + 角余弦），
  所以 MDTraj / MDAnalysis / VMD 按 OpenMM DCDReporter 的文件读；坐标用 numpy 整块写（DCDFile 逐原子 Python 转换）；`resume(step)`
  把文件截回 checkpoint 那一步（帧定长：截断 + 改头部的帧数和末帧 step）。
- `SegmentRunner` / `SidecarRunner`：边界读数（`_readout`）本来就取一次全坐标，帧直接用这份 State，不多一次 D2H。
  帧在开始步和每个 `(step − start_step) % every_steps == 0` 的边界写；续跑时与 colvar.dat 同样截断到 checkpoint 步。
  续跑时文件不在、布局不同（原子数 / every_steps / 盒子）或少帧：改写到 `<stem>_from<step>.dcd`，日志说明，**不拒绝运行**。
- `api`：`run:` 新键 `trajectory: {every_steps, atoms, file}`。`every_steps` 必须是 `segment_steps` 的正整数倍；`atoms` 省略 = 全体系，
  或固定的粒子编号列表（按给的顺序写）；`file` 默认 `trajectory.dcd`（只许文件名）。不属于 run identity（是输出选项）。
- 坐标是 getState 原样输出（积分中的坐标，不重新包回盒子）。

## 验证

- `tests/api/test_trajectory.py`（新，CPU，Reference），`tests/api` 全组 22 passed / 61 s（`tests/_out/api_2026-11-02_trajectory.log`）：
  - 11 帧在 20 步网格上，MDTraj 的 DCD 读取器读得出；从帧坐标算 d1 vs colvar.dat 同一步：最大 3.0e-8 nm（float32 Å 的舍入级）；
  - 续跑（100 → 200）和"崩溃"续跑（checkpoint 60，帧已写到 100）：DCD 与不中断运行逐字节相同（除头部的创建时间标题），colvar 也相同；
  - 续跑时改 every_steps：原文件一个字节不变，新帧写进 `trajectory_from100.dcd`，网格 120/150/180；
  - 周期盒：晶胞 30/35/40 Å、90°；atoms 子集按给的顺序；4 种错误配置报错。
- `tests/restart` + `tests/sidecar`（GPU，不开轨迹时的回归）：9 passed / 137 s（`tests/_out/restart_sidecar_2026-11-02_trajectory.log`）。
- GPU 冒烟（`smoke_traj.py`，181 2080 Ti，ala2 PME，二维 OPES strict，每 5000 步一帧，0 → 20000 再新建 Job 续跑到 30000，`smoke_traj.json`）：
  7 帧在 0…30000 的网格上；MDTraj 用 ala2 拓扑读入；MDTraj 从帧算的 φ/ψ vs colvar 的 float64 读数最大差 2.9e-6 / 1.7e-6 rad；
  盒子 3.285 × 3.286 × 3.186 nm、90°。

## 限制

- 只支持固定的原子集合（DCD 每帧原子数固定）；"配体 0.8 nm 内的水"这种逐帧变化的集合不支持。
- 帧只能落在段边界（every_steps 是 segment_steps 的倍数）。
- 文件大小：全体系每帧 56 + 3·(8 + 4N) 字节；53,150 原子 ≈ 0.64 MB/帧，10 ns 每 10 ps 一帧 ≈ 0.64 GB。
- step 写进 DCD 头部的 32 位整数：超过 2^31 步（2 fs 下约 4.3 μs）没处理。
