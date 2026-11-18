# OPES_EXPANDED（伞线 ECV）第一版：审阅、实现、EX-V1–V3（2026-11-18）

用户原话（2026-11-18，逐字）："是的"（回答"要我照 VES 的做法，先对照源码审一遍、拟定决策，然后开工吗？"）。设计 `docs/design_opes_expanded.md`：
Claude 对照 PLUMED 2.10.1 `OPESexpanded.cpp`、`ECVumbrellasLine.cpp` 审阅（§7，原稿备份 `design_opes_expanded.before_claude_review_20261118.md`），
EX1–EX6 = 原建议 + §7；实现记录在设计稿 §8。

## 审阅补明的（设计稿 §7）

ARG 的含义（我们内嵌 ECV_UMBRELLAS_LINE）；首步跳过的唯一例外（OBSERVATION_STEPS = 1）；初始化那一步不 update、之后 counter = 1；
初始化公式逐行（BARRIER 只夹第一个观测点）；伞数用 std::round；周期 CV 走 applyPeriodicity；表网格出界照 N1 停机。没有推翻原稿的地方。

## 证据

| 编号 | 内容 | 结果 |
|---|---|---|
| EX-V1（181，`plumed4dev`，`tests/opes_expanded/test_opes_expanded_replay.py`） | 同一串样本喂 PLUMED ECV_UMBRELLAS_LINE + OPES_EXPANDED（PRINT_STRIDE 1）与 Sidecar，逐记录比 ΔF / rct，逐帧比 V、dV/ds | 一维 11 伞、周期满周期 18 伞 + P0 + BARRIER 12、OBSERVATION_STEPS = 1：**逐位相同**；二维 6 伞 + P0：≤ 3.6e-15（界 ≥ 2.5e-11）。负对照：不更新 ΔF 9.7、丢 −log(counter−1) 7.8、不夹 BARRIER 38.6、不跳首步 1.2 kJ/mol（界 3.8e-11） |
| EX-V2（Reference） | 表 vs 解析 | 观测期表全零；初始化后节点 ≤ 2.6e-13；内部样条误差 4.6e-2 → 3.1e-3（52 → 104 bins，比 14.7，O(h⁴)） |
| EX-V3（Reference，`test_opes_expanded_runner.py`） | strict vs 本地 lag-1；lag-0；崩溃续跑；出网格 | 位置、colvar、ΔF / rct 逐位；lag-0 在初始化（200）后一段分叉；观测期内（110，checkpoint 100）与初始化后（260，checkpoint 250）崩溃续跑都逐位；网格 [−0.6, −0.4] 时第 40 步 CVOutsideGridError，干净停止 |
| GPU 冒烟（181 2080 Ti，CUDA mixed，`smoke_ala2_api.py` → `smoke_ala2_api.log`、`smoke_181/ala2/`） | ala2 φ 满周期伞线 σ 0.3 + P0，PACE 500，10 次观测，经 api.Job | 约 1600 步/秒；第 5000 步初始化（22 个态），之后版本号才增长；续跑到 12,000 正常；MOLINK 拒绝。冒烟通过，没跑长 |
| 回归（181） | spec、api、pbmetad、opes_explore、ves、opes_expanded、metad 非周期 | 149 passed |

实现中遇到的（都是测试侧）：周期用例里网格边界是字符串 "-pi"，测试里直接相减报错 → 用解析后的数值；测试网格 [−0.9, 0.9] 太窄（伞把粒子推到 0.99）→ 放宽到 [−1.3, 1.3]；
本地参考对没变化的零表也提交并升版本 → 照 SidecarRunner 只在表变化时提交。

## 没做

- EX-V4（解析模型上的展开系综采样 vs 精确加权混合、ΔF 收敛）：长任务，跑前报计划。
- 多温度 / 多压强 ECV（缺能量通道，设计稿 §3.4）、其他 ECV、LOWER_HALF_ONLY、多 walker、MOLINK 腿。
