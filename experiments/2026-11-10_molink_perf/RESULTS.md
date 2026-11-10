# MOLINK 性能挖掘（2026-11-10，RTX 5090 fulda；用户："如果对面干不完我们可以有时间挖性能" → "是的 做起来"；"现在你可以重新试验fulda了"）

对象：A1 hydration（L 大时只比 TorchForce 快 1.2×）和 R1 RMSD（159 CA +0.040 ms/步，比 coordination 1e5 对还贵）。
方法：每个用例一个进程、只建一个 MOLINK Context（DHFR 23,558 原子，mixed），预热 200 步 + 1000 步，`nsys profile -t cuda`，
`nsys stats --report cuda_gpu_kern_sum`；脚本 `prof_case.py`、`run_nsys.sh`。用例同 `../2026-11-10_molink_hydration/compare_hyd.py`
（W = 7023 个水氧，L = 25 / 64 / 256）和 `../2026-11-08_molink_rmsd/compare_rmsd.py`（OPTIMAL RMSD，159 CA / 1268 重原子）。

## v1：0.5.0 / 0.6.0 的拆分（`run_fulda/`，14:44 启动，15:13 完成）

启动后 `base` 的 Python 进程在打开一个 NFS 文件时卡了约 25 分钟（D 状态，`rpc_wait_bit_killable`，openat；15:09 自己返回），之后
6 个用例 4 分钟内跑完，exit 全 0。nsys 下的 ms/步与正式计时一致（base 0.143 vs 0.141，h25 0.212 vs 0.211，h256 0.626 vs 0.623），
kernel 时间是 GPU 上的计时，不受那次卡住影响。

每次调用的平均 GPU 时间（µs，`run_fulda/breakdown.txt`；调用次数约 2000 = 1200 步 + 最小化的力评估）：

| 用例 | 主 kernel | pairForceKernel | gather + scatter（molink runtime） | geomBias + pairReduce | 其余 | 合计 | 实测每步开销 |
|---|---|---|---|---|---|---|---|
| h25 | hydKernel 66.8 | 7.5 | 3.1 + 1.3 | 1.6 + 1.5 | hydSolute 2.4 | 84 | +70 |
| h64 | hydKernel 123.9 | 7.5 | 3.3 + 1.3 | 1.6 + 1.5 | hydSolute 2.7 | 142 | +128 |
| h256 | hydKernel 478.7 | 7.5 | 3.3 + 1.3 | 1.6 + 1.5 | hydSolute 2.8 | 497 | +482 |
| RMSD 159 CA | msdKernel 44.9 | 1.7 | 3.3 + 1.3 | 1.6 + 1.5 | — | 54 | +40 |
| RMSD 1268 | msdKernel 83.4 | 2.3 | 3.2 + 1.3 | 1.6 + 1.5 | — | 93 | +77 |

- 开销几乎全在 hydKernel / msdKernel。kernel 合计比实测的每步开销多 10–15 µs：OpenMM 的部分 kernel 可能与之重叠，没查。
- pairForceKernel 7.5 µs 是 hydration 给它的 7048 行（每行 1 个条目）。

## v2：0.6.1（hydKernel 跳过窗口外溶剂原子的第二遍 + 最小镜像乘倒数）

改动（`../../src/om_sampling/backends/molink/ost_geom_bias.cu` 0.6.1，改前 `ost_geom_bias.cu.0.6.0`）：
1. 第一遍里顺带记下本 lane 有没有落在 (r_on, r_off) 的对（dq ≠ 0）；整个 warp 都没有（`__any_sync`）时，这个溶剂原子的梯度精确为 0，
   写 0 后跳过第二遍（前缀积 / 后缀积、梯度）。数学上与 v1 相同。
2. hydration 的最小镜像用盒长倒数相乘（`mic_inv`），倒数在 enqueue 时由宿主算一次。只在 |d| ≈ L/2 时可能与除法差一位，那里远超 r_off，q = 1。

正确性（181，`build_v2/`，`tests_hyd_181_v2.log`）：`test_molink_hydration.py` 12 passed，对拍数与 v1 完全相同（DHFR E 5.0e-4 / F 1.1e-2，
边界情形 E 4.1e-5 / 1.7e-4 等），饱和力精确为 0（16/16），5/5 逐位相同。fulda 上三个用例在 crd 的 bias 能量 v1 / v2 逐位相同
（0.118785641 / 82.723172 / 2950.29803）。

nsys（`run_fulda_v2/nsys/`、`run_fulda_v2/breakdown.txt`，16:26–16:29）：

| 用例 | hydKernel v1 → v2（µs/次） | 新增 kernel 合计 v1 → v2 | nsys 下 ms/步 v1 → v2 |
|---|---|---|---|
| h25 | 66.8 → 21.5 | 84 → 40 | 0.212 → 0.169 |
| h64 | 123.9 → 37.1 | 142 → 56 | 0.271 → 0.184 |
| h256 | 478.7 → 132.7 | 497 → 151 | 0.626 → 0.283 |

配对计时（`run_fulda_v2/compare/`，`compare_hyd.py --only` MOLINK 三档，10 轮 × 2000 步，base 0.1415 ms/步，16:39–16:41；开始时 fulda load 0.02、GPU 0 %）：

| L | v1（11-10 上午，`../2026-11-10_molink_hydration/RESULTS.md`） | **v2** | TorchForce 路径 A（同上，上午） |
|---|---|---|---|
| 25 | +0.0695 | **+0.0250** [0.0249, 0.0252] | +0.2628 |
| 64 | +0.1278 | **+0.0412** [0.0410, 0.0413] | +0.3169 |
| 256 | +0.4815 | **+0.1376** [0.1371, 0.1381] | +0.5910 |

v2 比 TorchForce 快 10.5× / 7.7× / 4.3×。TorchForce 这一列是上午同卡、另一次运行的数，没有和 v2 同轮配对。

第一次启动 `run_v2_fulda.sh` 时正式计时那段没跑：脚本在激活 mamba 之前就 `set -u`，conda 的 activate.d 脚本用到未定义变量后退出（`run_fulda_v2.console`）；
改成激活之后再 `set -u`，用 `SKIP_NSYS=1` 只补跑计时（`run_fulda_v2_compare.console`）。

### RMSD 诊断：OPTIMAL 独有的部分占多少

同样 159 CA、同样链式接整体，只把 type 换成 SIMPLE（`rmsd159s`）：msdKernel 44.9 µs（OPTIMAL，v1）→ 12.0 µs（SIMPLE）。差的约 33 µs 是 OPTIMAL 独有的部分：
9 个分量的协方差归约、线程 0 上 double 的 4×4 Jacobi、组旋转矩阵。各自占多少没再拆。

## 未确认（Claude 推断）

- kernel 合计 > 实测开销的原因（重叠）没查。
- RMSD OPTIMAL 独有的约 33 µs 里，Jacobi（单线程 double；5090 的 FP64 吞吐是 FP32 的 1/64）应占大头：只是推断，没单独计时。
- `build/molink/` 没换：仍是 0.5.0（hydration 是 v1 的写法）；0.6.1 在 `build_v2/`。
