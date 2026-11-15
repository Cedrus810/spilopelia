# 统一回归（2026-11-15 16:38–16:51；用户"你看一眼 应该 空了" / "跑起来"）

覆盖 11-15 的改动：组点 / gyrate 链式（`build/molink/` = 0.8.6）、MOLINK 直接对 PLUMED 的脚本、`api.Job` 邻居表键、`PathBEABFMolink` 接受邻居表开关。

| 范围 | 机器 | 结果 | 日志 |
|---|---|---|---|
| 整套 `tests/molink`，molink np- 构建 + `build/molink/` 0.8.6 | fulda | **150 passed**（148 + 宽链 gyrate + api 邻居表），7 分 39 秒 | `tests_molink_np.log` |
| 整套 `tests/molink`，默认路径（ldr 构建） | fulda | **128 passed、22 skipped**（邻居表测试；ldr 没有 `addNeighborList`），4 分 | `tests_molink_default.log` |
| `tests/torch_backend` | fulda（CPU） | **78 passed**（77 + 宽链） | `tests_torch_backend.log` |
| `tests/plumed_driver` 的 gyrate / position / 二级结构、Steinhardt、LOCAL_Q | 181（CPU，`CUDA_VISIBLE_DEVICES=""`） | **7 passed** | `tests_plumed_181_cpu.log` |
| `tests/api` | 181（CPU） | 23 passed（16:2x，见 `experiments/2026-11-15_molink_plumed_more/tests_api_181_cpu.log`） | — |

fulda 开跑前 load 0.00、GPU 0 %。脚本 `run_fulda.sh`（PID 1091789 / 1091790，`pids_fulda.txt`）。
说明：启动这条命令的工具调用在界面上显示为"用户拒绝"，Claude 据此一度说"什么都没启动"——实际命令已执行、进程在跑；之后用户说"跑起来"，就让它跑完。

没跑：`tests/plumed_driver` 里要 GPU 的（RMSD / PATHMSD 对 TorchForce 腿，用 CUDA double；181 的 GPU 给别的工作用）。
