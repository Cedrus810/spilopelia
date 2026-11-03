# 2026-11-03 · φ/ψ 模块的 abi.h 外层对齐 MOLINK 通用装载器 `abi.module`，并在 OpenMM 里端到端对拍

用户："可以 对面停了"（回答"要我开始对齐吗？"）。接口依据：molink `docs/ABI_MODULE_LOADER_DESIGN.md` §2.3 标准缓冲区表、§2.4 create JSON、
§3 对我们模块的改动清单（molink-63 2026-11-03 转来；molink 那边 §4 步 1–4 已实现，见 `molink/experiments/2026-11-03_abi_module_loader/RESULTS.md`）。
纯新增：只有本目录；`src/` 没动；`../2026-11-02_molink_abi_torsion/` 一个字节没动（计算核心 `torsion_umbrella.cu` 从那里直接编进来，没复制）。

## 文件

- `ost_torsion_abi.cu`：新外层（版本 0.2.0）。相对 11-02 版的改动，逐条对应设计稿 §3：
  1. 原子从 `config.torsions` 读。`config` 对象先整体取出，所以用户配置里的同名键不会盖掉 runtime 的顶层键（有用例）。
  2. create 时读 `n_atoms`，原子编号越界在 create 就报错；bind 时 `positions` / `forces` 必须正好 N 个原子。
  3. 全局参数名从顶层 `globals` 读，个数必须是 2·n_cv。
  4. `cv_values` 保留为可选：runtime 不发，只给 ctypes 测试用。
  5. 另外检查 `"molink_abi_module": 1`（JSON 格式版本）；`per_particle` 必须为空或不给。`box`、`particle_params` 等标准缓冲区一律忽略。
  - create 失败时没有模块对象可以带 `last_error`，所以原因存在线程局部变量里，导出方式有两个：
    - molink 约定的可选符号 `molink_module_create_error()`（设计稿 §2.5，molink 窗口用户 2026-11-03 "加一个嘛"）：create 成功后返回 NULL；
    - 旧名字 `ost_torsion_create_error()`：返回空串而不是 NULL，ctypes 测试还在用。
- `manifest.yaml`：删掉 `torsions` / `globals` 两行（实例配置），文件头注明 `setModuleConfig` 的写法和全局参数顺序。
- `build.sh` / `build.log`：编译选项与 11-02 相同（nvcc 12.9，sm_75/86/89/120 + compute_120 PTX）。产物是本目录的 `libost_torsion_umbrella.so`（文件名同旧版，路径不同）。
- `abi_smoke.py` / `.json` / `.log`：用 ctypes 扮演 runtime。`abi_smoke_out.npz` 保存它的能量和力。
- `e2e_openmm.py` / `.json` / `.log`：Python 里用 molink 的 SWIG 包装 `molinkforce` 建 `MOLINKForce("abi.module")`，在 OpenMM CUDA 上跑。
- `run.sh`、`run_env.txt`、`pids.txt`：冒烟脚本、环境记录、PID。第一次 632614，第二次 700069，都已结束。

## 冒烟（181，2080 Ti，GPU 空闲）

- 第一次 15:52：molink 构建 `build/ldr-20261103T153256`。
- 第二次 16:28：加了 `molink_module_create_error` 后重编 `.so`，换成 molink 的构建 `build/ldr-20261103T162122`（16:21，装载器已经会 dlsym 这个符号）。全部重跑，下面的数字两次完全相同。

基准是 `../2026-11-02_molink_parity_baseline`：DHFR 路径 A φ/ψ，20 帧 × 2 组全局参数。噪声尺度是 TorchForce 自己的 mixed vs double：能量 2.27e-3 kJ/mol，力 0.045 kJ/mol/nm（最大 |F| 8437）。

**ctypes（`abi_smoke.json`）**
- 新外层 vs 11-02 那份 `.so` 的计算核心：40 次调用全部**逐位相同**。不绑 `cv_values` 时也逐位相同，而且 `forces` 预先填成 7.0 后被写满。
- 对基准：能量 vs TorchForce double 2.24e-3 kJ/mol，力 0.044 kJ/mol/nm，力 vs TorchForce mixed 0.00195。与 11-02 的数字相同。
- 17 条错误路径：返回码和错误信息都对，每条都核对了"因为预期的原因失败"。
  - create 阶段：ABI 版本；格式版本缺 / 错；缺 `n_atoms`；缺 `config`；`config` 里没有 `torsions`；原子 23563 ≥ n_atoms 23558；globals 个数；`per_particle` 非空；未知 variant。
  - bind / enqueue 阶段：没 bind 就 enqueue；绑定已被用掉；positions 不是 N 个原子；globals 字节数不对；positions 在 host；缺 globals。
  - 另一条：config 里放 `n_atoms` / `globals` 不会盖掉 runtime 的键。
- CUDA Graph：捕获后把参数改成 P1 再重放，能量仍是 P0 的（0.94827；P0 0.94834，P1 791.0）。
- `molink_module_create_error`：12 次 create 每次之后都查。失败后返回的原因与 `ost_torsion_create_error` 相同，成功后返回 NULL，12/12 正确。

**OpenMM 端到端（`e2e_openmm.json`，MOLINKForce 在 force group 1，用 `context.setParameter` 切换 P0 → P1）**

| 量 | CUDA mixed | CUDA double |
|---|---|---|
| 能量 vs TorchForce double | 2.24e-3 kJ/mol | 2.24e-3 |
| 力 vs TorchForce double | 0.0443 kJ/mol/nm | 0.0443 |
| 能量 / 力 vs TorchForce mixed | 1.3e-4 / 0.00195 | 同左 |
| 能量 / 力 vs 同一模块的 ctypes 运行 | **0 / 0（逐位相同）** | 0 / 0 |
| CV 原子以外的力 | 全部为 0 | 全部为 0 |

读法：
- 在 OpenMM 里，模块拿到的 float32 坐标与 ctypes 测试里 numpy 转出来的 float32 坐标完全相同，所以结果逐位相同。
- 与 TorchForce double 的差和 TorchForce 自己的 mixed vs double 同一量级，都由 float32 坐标决定。
- double 精度下也停在 float32 级，这是 abi 约定的坐标精度（11-02 已记）。
- `setParameter` 后的第一次力评估就用上了新参数（第 0 帧 P1 − P0 = 790.1 kJ/mol，与基准相符）。
- 这里不设通过 / 不通过的阈值。
- **create 失败原因经装载器传出**（第二次运行）：在 Python 里配一个原子越界的 `MOLINKForce`，建 Context 时抛出的异常是
  "MOLINKForce: molink_module_create failed for …/libost_torsion_umbrella.so: torsion atom 23563 >= n_atoms 23558"。

## 没做

- 每步时间、nsys、CUDA Graphs 下在 OpenMM 里的行为（用户在 molink 窗口："然后再说测量的 事儿"）；同卡同进程的 TorchForce 对比。
- 积分轨迹（只测了固定帧上的能量和力）。
- sm_120 实际运行（只编了）。

## 交给 molink 的观察

- **create 失败的原因传不到 runtime。** abi.h 里 create 失败时没有模块句柄，`last_error` 没法用；他们的装载器只抛出 "molink_module_create failed for <path>"。设计稿 §2.5 写的"附模块的 `last_error`"做不到。我们的模块用额外导出的 `ost_torsion_create_error()` 应急；要不要定一个标准做法（比如可选符号），由 molink / 用户定。
  - molink-63 回复（2026-11-03）：承认设计稿写错了，已在 §2.5 标更正。molink 只读核对了导出的符号（nm）和依赖（ldd：只有 cudart 和系统库），端到端的数字没有复跑。
  - **已定，已实现**：molink 窗口的用户说"加一个嘛"，约定为可选符号 `molink_module_create_error()`，装载器已经实现。本模块导出了这个符号，经装载器传出原因已在第二次运行里验证（见上）。
