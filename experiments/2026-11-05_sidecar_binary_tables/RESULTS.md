# Sidecar → MD 的表改走二进制帧（2026-11-05，181）

用户 2026-11-05：问"要我写一份'表格走二进制帧'的方案吗？"，答"然后 可以试试 需要找 mollink 搞接口吗"（不需要：表走的是 openmm-ES 自己的 ZeroMQ 协议，
molink 的 `setTableValues` 已经直接收 ndarray）。起因：strict 下每次更新的等待里 JSON 编码 25 ms + 解码 5.5 ms（`../2026-11-02_perf_sidecar/RESULTS.md`）。

## 改了什么（原文件在 `before/`）

| 文件 | 改动 |
|---|---|
| `transport/protocol.py` | `encode` 返回帧列表：RESULT.parameters / READY.target 里的一维 float 列表作为原始小端 float64 帧，JSON 里留 `{"$frame": k}`；`decode` 还原成 Python float 列表（与 JSON 给的值逐位相同）；非有限值照旧拒绝；单帧 JSON 照旧能解；帧数 / 引用不对 → ProtocolError。协议字符串不变（esc.v2） |
| `transport/zmq.py` | DEALER / ROUTER 用 `send_multipart` / `recv_multipart` |
| `sidecar/worker.py`、`sidecar/multi.py` | `on_message` 收帧列表 |
| `sidecar/methods/metad.py` | `PlumedGrid.table_values`：`[float(t) for t in ...]` → `.tolist()`（同值；OPES 也用它） |
| `tests/protocol/test_protocol.py` | 新 `test_table_frames`：逐位往返（含 -0.0、次正规数、最大值）、标量留在 JSON、单帧兼容、inf 拒绝、3 种坏帧拒绝 |
| `docs/protocol.md` §1 Framing | 写明格式和理由 |

## 离线（`offline_codec.py` → `offline_codec.log`，中位数 30 次）

| 表 | JSON 编码 + 解码 | 帧 编码 + 解码 | 字节 |
|---|---|---|---|
| 101×101（10,201 点，MetaD 账本网格） | 5.15 + 2.91 ms | 0.41 + 0.16 ms | 198 kB → 82 kB |
| 211×111（23,421 点，11-02 冒烟） | 12.07 + 6.70 ms | 0.89 + 0.36 ms | 455 kB → 188 kB |

往返后的 Python list 和原表 `==` 相同，元素都是 `float`。

## 测试

- `tests/protocol`：15 passed（`tests/_out/protocol_2026-11-05_frames.log`）。
- `tests/sidecar tests/metad tests/opes tests/eabf tests/string tests/molink tests/api`：**146 passed**，32 分钟（`tests/_out/frames_regress_2026-11-05.log`；含 strict == 参考逐位、崩溃续跑逐位、多 walker 与 PLUMED WALKERS_MPI、OPES PLUMED 重放、string 4 walker）。

## 真实运行（`smoke_timing.py 30000 run_timing`，同 11-02 的配置；`analyze_timing.log`）

181（2080 Ti），GPU 空闲（`run_timing_env.txt`），ala2 二维 OPES，211×111 表，strict，segment 500，60 次更新，`OM_ES_TIMING=1`。
对照：11-02 修复后那次（`../2026-11-02_perf_sidecar/analyze_timing_after.log`，同一脚本、同一机器、GPU 也空闲）。后半段 30 次更新的中位数：

| 阶段 ms | 11-02 | 本次 |
|---|---|---|
| kernel 数（中位） | 43.5 | 39.5 |
| **MD 等待** | **40.2** | **10.3** |
| prepare（表） | 9.0 | 4.8 |
| I/O 线程发送（编码） | 24.9 | 4.2 |
| IPC 出 + MD 解码 | 5.5 | 0.7 |
| MD 提交（`set_values`，没改） | 13.4 | 11.5 |
| `step(1)` 余量 | 1.2 | 1.2 |
| 60 次更新的总等待 | 2.69 s | 1.55 s |

读法：每次更新暴露在关键路径上的时间（等待 + 提交）约 54 → 22 ms；每 500 步一次 ≈ 0.11 → 0.044 ms/步（2080 Ti，参考）。
prepare 也降了，一部分是 `.tolist()`，kernel 数两次不同（39.5 vs 43.5），没拆开。运行中编码 4.2 ms 仍比离线 0.9 ms 慢约 4 倍，和 11-02 观察到的"运行中各阶段慢约 3 倍"同一现象，原因没查。

## 剩下的

- **MD 提交 11.5 ms 现在是最大的一块**：`PathBMetaD.set_values`（两次转 float 列表、`setFunctionParameters`、`updateParametersInContext` 里 OpenMM 重算样条），没拆。
- 只测了 OPES 一种方法、一张表；MetaD / eABF 走同一条路径（同一个 encode），没单独测运行中计时。
