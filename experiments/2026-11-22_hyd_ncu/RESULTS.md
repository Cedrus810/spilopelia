# hydration kernels 的 ncu（2026-11-22，fulda RTX 5090，模块 0.8.13；用户用 sudo 跑 `run_ncu.sh`）

负载：DHFR 只开 hydration（7023 水氧 × 256 溶质重原子，r_on 0.325 / r_off 0.375 nm），邻居表模式，600 步，三个 kernel 各采 2 次（`ncu_fulda/`）。
第一次是在 181 上执行的，脚本里的 ncu 路径（`/opt/nvidia/nsight-compute/2026.3.1/ncu`）只在 fulda 上有，没跑起来。

| kernel | 时长（ncu 下） | 读法 |
|---|---|---|
| hydMaskKernel | 6.2 µs | 访存 + 原子或，不大（nsys 里 17 µs 含掩码清零等） |
| **hydKernel** | **47.9 µs**（nsys 下约 33） | 220 个 block × 4 warp，**0.43 波**，实际占用率 10 %，**发射槽忙 2 %**；停顿：barrier 36 %（块尾 `__syncthreads` 等最慢的 warp）、short scoreboard 26 %、long scoreboard 22 %；FP64 管线（活跃时）34 % |
| hydSoluteKernel | 6.6 µs | 小 |

读法（Claude）：hydKernel 的时长 = 最慢那个 warp 的串行链。活跃的水只有 ~124 个（crd），每个活跃的水在一个 warp 里做两遍：乘积树 + 前缀 / 后缀乘积扫描（双精度 shuffle），
外加 FP64 的 q / dq；消费卡 FP64 吞吐只有 FP32 的 1/64，一条 32-lane 的 FP64 指令就要十几个周期，而这条链上大部分 lane 的 q 恰为 1（窗口外）也照样参与。
所以和 q6 一样是"少数活跃单元的 FP64 链"受限，不是访存，也不是活跃原子在 warp 里排队（0.8.11 的拆分已证实没用）。

可能的改法（**都没做**）：pass 2 只对 dq ≠ 0 的对算"除自己以外的乘积"（窗口内的对每个水只有几个，其余 q 恰为 1）——要么改用除法（不逐位、q = 0 时要特判），
要么按原来的乘法结合顺序只对非 1 因子做（≤ 2 个非 1 因子时与原结果逐位相同，更多时不保证）。预计能省一半以上，没测。
