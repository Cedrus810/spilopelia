# MOLINK RMSD / PATHMSD 直接对 `plumed driver`（E1 覆盖缺口，2026-11-14）

STATUS 工作顺序第 4 项"independent RMSD/PATHMSD driver force checks"；`docs/design_molink_leg.md` §3.2 A3 一行"保留独立 driver 力对照待办"；
`experiments/2026-11-08_molink_rmsd/RESULTS.md` 第 87 行"和 `plumed driver` 的直接对拍……这次没做"。
用户 2026-11-14："就是 mollink  可以 换到最新的（最有效的版本 然后 我们  可以继续往下做  了"（之前 Claude 提的下一项就是这个对拍，并问能否在 181 上跑 `plumed driver`）。

**结果：通过**（模块 = `build/molink/` = 0.8.5，molink np 构建；PLUMED = plumed4dev）。

## 做法

此前只有间接链：TorchForce 腿 vs PLUMED（`tests/plumed_driver/test_rmsd_plumed.py`）、MOLINK vs TorchForce（`tests/molink/test_molink_rmsd.py` / `_pathmsd.py`）。
这次用 `test_rmsd_plumed.py` 同样的用例、帧和容差（ala2 21 帧；ro / rw / rs = RMSD OPTIMAL 等权 / OPTIMAL 非等权 / SIMPLE squared，PATHMSD s / z，各加 RESTRAINT；参考取整到 PLUMED PDB 精度），力那一侧换成 PathAMolink（CUDA double）。

两台机器（plumed4dev 只能在 181 上跑，181 的 GPU 给别的工作用；MOLINK 在 5090 上）：`parity.py plumed`（181，CPU）→ `plumed_ref.npz`；`parity.py molink`（fulda，`run_molink.sh`）→ `parity.log`。

## 结果

| 量 | 第一次：double 坐标（`parity_double_frames.log`） | 第二次：坐标先舍入成 float32（`parity.log`） | 容差 |
|---|---|---|---|
| CV 读数（ro / rw / rs / ps / pz） | ≤ 9.8e-15 | ≤ 8.0e-15 | 2.2e-12（ps 5.7e-12） |
| bias 能量（\|E\| ≤ 78） | 1.4e-5 | **9.1e-11** | 1.7e-10 |
| 力，第 1–20 帧（\|F\| ≤ 133.4） | 5.8e-5 | **≤ 6.6e-6** | ≤ 3.2e-5 |
| 力，第 0 帧（离参考 4.3e-5 nm） | 3.8e-2 | **8.0e-7** | 5.0e-5 |
| 力只在溶质上非零 | 是 | 是 | — |

第一次没过，原因：MOLINK 模块从 ABI 拿到的坐标是 float32（`const float* pos`，double Context 也一样），写回的力也是 float32；PLUMED 用 double 坐标。
第 0 帧离参考只有 4.3e-5 nm，RMSD 的梯度在这里对坐标最敏感，所以差得最大。第二次把帧先舍入成 float32 再给 PLUMED（xyz 写 %.12f Å，远小于 float32 间距；脚本断言读回后再舍入得到同一组 float32），两边用同一组坐标：
同一份代码、只改输入舍入，能量差从 1.4e-5 降到 9.1e-11（双精度地板以内），这一步能区分"模块算错"和"输入舍入"，支持后者。
力的容差 = `test_rmsd_plumed.py` 的界（1e4 eps64 · max|F| + 2^-31 + 第 0 帧的消去项）+ float32 输出舍入 2 · eps32 · max|F|（每帧；同 MOLINK 边界测试的做法）。剩下的 6.6e-6 相对 |F| 约 5e-8，是 float32 输出量级。

## 文件

`parity.py`、`run_molink.sh`、`plumed_ref.npz`（第二次）、`plumed_run/`（PLUMED 输入 / 输出）、`plumed_181.log`、`molink_fulda.log`、`molink_fulda_double_frames.log`、`parity.log`、`parity_double_frames.log`。

## 没做

- 没写成 pytest（跨两台机器）；要固定成回归测试，得在一台既能跑 plumed4dev 又能跑 MOLINK 的机器上（181 的 GPU 空出来时）。
- secondary OPTIMAL / SIMPLE（A4）、Steinhardt 的 MOLINK 直接对 PLUMED：Steinhardt 的 PLUMED 对拍是对 TorchForce 腿做的，MOLINK 侧同样是间接链。
