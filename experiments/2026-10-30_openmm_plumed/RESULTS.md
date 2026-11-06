# 2026-10-30 · openmm-plumed 源码编译（不安装）+ ala2 冒烟，181（2080 Ti）

用户原话（2026-10-30）：
- "我们拿 支持 plumed 的 老版本去羞辱plumed一波。。。（做对照试验 毫无疑问我们快）"
- "可以哦 直接拉下来试验"
- "别动。。。 我们的 生产环境剩下你就瞎搞 没人管理"（编译途中；核对后 openmm_dev 未被改动，见下）
- "我们可以 保留 然后这么直接 build出来 不安装 也可以运行"
- "glibc 都是新机器 没事儿"
- "可以 然后大家可以准备编译。。。试验起来了"

**与设计稿的冲突（未改设计稿）**：`OpenMM_ES_Plan_v0.3.md` §12 写"PLUMED 不进入性能对照（不做 openmm-plumed）"，
§13 写"不做 openmm-plumed……不把 PLUMED 当性能基线"（用户 2026-10-15）。这次的对照是用户 2026-10-30 的新决定；
设计稿那两句要不要改、怎么改，等用户定。

## 做了什么

全部产物在本目录，**环境没有改动**：没有执行 pip / conda / mamba，没有 `make install`，也没有上游 `PythonInstall` 那条
`pip install .`。用到环境的地方都是只读的：编译器、头文件、库、swig、python。

1. `src/`：`https://github.com/openmm/openmm-plumed/archive/refs/heads/master.tar.gz`（curl 下载，2026-10-30 18:52；
   README 写 v2.0 需要 OpenMM ≥ 8.1，`setup.py` 里的 version 是 2.1）。
2. `build/libOpenMMPlumed.so`：cmake 4.4.4 + openmm_dev 的 `x86_64-conda-linux-gnu-g++`；`OPENMM_DIR=openmm_dev`（8.5.2），
   PLUMED = `plumed4dev`（2.10.1）；`-DPLUMED_BUILD_PYTHON_WRAPPERS=OFF -DCMAKE_POLICY_VERSION_MINIMUM=3.5`。
   对着 8.5.2 直接编过，没改源码。conda-forge 上的 `openmm <8.5` 只是打包时钉的版本，这一步没遇到 API 不兼容。
3. `build/python/`：openmm_dev 的 swig 4.5.0 生成 `PlumedPluginWrapper.cpp` 和 `openmmplumed.py`，用 g++ 直接编成
   `_openmmplumed.cpython-312-x86_64-linux-gnu.so`。rpath 指向 `build/`、openmm_dev/lib 和 `plumed4dev/lib`，
   `libplumedKernel.so` 要靠 `LD_LIBRARY_PATH`。

运行方式：
```bash
LD_LIBRARY_PATH=$PWD/plumed4dev/lib:$LD_LIBRARY_PATH PYTHONPATH=experiments/2026-10-30_openmm_plumed/build/python python ...
```

## 读源码得到的实现方式（`openmmapi/src/PlumedForceImpl.cpp`）

- v2.0 **没有任何 GPU kernel**：`PlumedForceImpl` 继承 OpenMM 的 `CustomCPPForceImpl`，`computeForce` 拿到的是主机上
  `vector<Vec3>` 形式的全部坐标，再把全部力写回去。也就是说，下载坐标、上传力这两步由 OpenMM 的 CustomCPPForce 机制完成。
  它和 GPU 上其余力的计算能不能重叠，这次没查 OpenMM 的源码。
- `setNatoms` 设的是体系的全部粒子数，每步把全部坐标、质量、电荷（有 NonbondedForce 时）和盒子传给 PLUMED，
  调用 `prepareCalc` + `performCalcNoUpdate`，step 变化时再调 `update`。
- `lastStepIndex` 在构造函数里没有初始化（上游代码的小问题，只影响第一步是否 update，这次没有处理）。

## 冒烟（`smoke_ala2.py`，输出 `smoke/smoke.log`、`smoke/COLVAR`）

体系：ala2 explicit（openmmtools，2,269 原子，PME 0.9 nm，HBonds），CUDA，mixed，LangevinMiddle 300 K / 1 ps⁻¹ / 2 fs。
偏置：φ/ψ 谐振 restraint，κ = 200 / 150 kJ/mol/rad²，中心 −1.2 / 2.9。一份用 PLUMED `RESTRAINT`（经 PlumedForce），
一份用原生 CustomCVForce（周期差），各放在 force group 1。PLUMED 报告：2.10.1，1 个线程，2269 个原子。

**正确性**：沿 PLUMED 偏置的轨迹取 10 帧（每 100 步一帧），把同一组坐标交给两个 Context，比较 group 1 的能量和力。
最大 |ΔE| = 5.3e-5 kJ/mol，最大的相对 max|ΔF| = 2.0e-5（其余帧在 1e-6 量级）。原生那份是 mixed 精度下单精度算的二面角，
PLUMED 那份是在下载后的坐标上用 double 算的，这个差距和单精度的舍入在同一个量级。**加载、运行、偏置的数值都正常。**

**单步耗时（冒烟，只测一次，2080 Ti，不能拿来下结论）**：

| 配置 | ms/step |
|---|---|
| base | 0.1304 |
| + 原生 CustomCVForce φ/ψ | 0.1481（+0.018） |
| + PlumedForce φ/ψ | 0.7187（+0.588） |

只测了一次、没有轮换、没有重复，卡也不是 4090 / 5090（项目 `CLAUDE.md`：2080 Ti 的性能数字不能用来否决方案）。
这里只说明链路是通的，量级是"每步零点几 ms"。

## DHFR 对照，2080 Ti（用户 2026-10-30："5090 明天才有  今天 你2080ti 试试"）

脚本 `compare.py`，输出 `run_2080ti/compare_t1.{log,json}`，每组的 PLUMED 输入是 `run_2080ti/plumed_*.dat`。
- 体系：181，RTX 2080 Ti，openmm 8.5.2，mixed 精度；DHFR（JAC，23,558 原子，PME 0.9 nm，HBonds）。
- 口径：同账本 `ledger_protein.py`。17 个 Context 同时建好，每轮打乱顺序，5 轮 × 1000 步，按轮配对 base 做 bootstrap 95 %。
- 线程：`PLUMED_NUM_THREADS=1`、`OMP_NUM_THREADS=1`，PLUMED 只用单线程。
- 路径 A 全部开 CUDA Graphs。第一次跑时 coordination 的路径 A 配置名漏了 `_g1`，graphs 是关的（约 +4.4 ms），那次的
  记录改名为 `*_coordGraphsOff.*` 保留，结论不用它。

**CV 定义一致性**：在同一份 crd 坐标上（最小化之前）比较偏置能量。
- φ/ψ：三者 |ΔE| ≤ 1.2e-3 kJ/mol（总值 677）。
- RMSD：5.9e-8。
- ALPHARMSD：3.6e-4（总值 1793）。这一组要显式传蛋白残基列表：PLUMED 的 `RESIDUES=all` 会取 MOLINFO 里的全部残基，
  包括水和离子，直接报错。
- coordination：PLUMED 和我们差 0.008 / 0.097 / 0.99（CV 值）。**原因已核实**：PLUMED 默认对开关函数做 stretch，
  s → (s − s(dmax)) / (1 − s(dmax))，dmax = r0·(1e5)^(1/6) = 4.09 nm（`plumed-2.10.1/src/tools/SwitchingFunction.cpp`
  156–168、251–257）。把我们的值按这个公式重算后，三组都与 PLUMED 相差 ≤ 3e-7。计算量相同，计时可以比；要做数值对照
  时加 `NOSTRETCH`。

| 额外开销 ms/step [95 %]（base 0.288） | 原生 CustomCVForce | 路径 A（graphs 开） | PLUMED（1 线程） |
|---|---|---|---|
| φ/ψ restraint | +0.056 [0.009, 0.099] | +0.498 [0.469, 0.531] | +1.045 [0.956, 1.140] |
| OPTIMAL RMSD，全部 CA（159） | — | **+2.866** [2.837, 2.891] | **+1.077** [0.945, 1.214] |
| ALPHARMSD（drmsd，159 残基） | — | +0.566 [0.555, 0.574] | +4.961 [4.892, 5.045] |
| coordination 900 对 | +0.010 [−0.020, 0.025] | +0.480 [0.433, 0.526] | +1.155 [1.005, 1.306] |
| coordination 1e4 对 | +0.027 [−0.015, 0.066] | +0.498 [0.473, 0.533] | +2.608 [2.572, 2.644] |
| coordination 99,856 对 | +0.052 [0.010, 0.088] | +0.769 [0.728, 0.806] | +6.546 [6.062, 7.030] |

读法（只写数据直接支持的）：
1. 在这张卡和这个体系上，**PLUMED 的下限约 1.0 ms/step**（φ/ψ，PLUMED 自身几乎不算东西），是路径 A 下限（约 0.5）的 2 倍。
   这 1 ms 分别花在坐标下载、同步、PLUMED 处理 23,558 个原子的接口、力上传中的哪一步，没拆。
2. 随 CV 计算量增长：coordination 从 900 对到 1e5 对，PLUMED +1.16 → +6.55，路径 A +0.48 → +0.77。1e5 对时路径 A 快约 8.5 倍；
   ALPHARMSD 快约 8.8 倍。
3. **例外是 OPTIMAL RMSD：路径 A 比 PLUMED 慢 2.7 倍**（2.87 vs 1.08）。原因就是账本里已经记过的 Jacobi kernel 问题，这次没拆。
4. 能写成 OpenMM 表达式的 CV，原生实现比两者都快一个数量级（1e5 对 coordination 也只有 +0.05）。
5. 限制：2080 Ti（项目 `CLAUDE.md`：不能拿来否决方案）；PLUMED 只开了 1 个线程（多线程会降低它在 coordination / ALPHARMSD
   上的耗时）；只有 5 轮，PLUMED 那几组的区间宽 ±0.1–0.5 ms；mixed 精度；只有一个体系。

### PLUMED 8 线程（用户 2026-10-30 "好的"）

同一个脚本，`--only` 6 组 PLUMED 配置（base 自动带上），`PLUMED_NUM_THREADS=8 OMP_NUM_THREADS=8`。PLUMED 的日志确认是
"Number of threads: 8"。输出 `run_2080ti/compare_t8.{log,json}`。启动前 181 负载 0.43，GPU 空闲。

| 额外开销 ms/step [95 %] | PLUMED 1 线程（上表，base 0.288） | PLUMED 8 线程（base 0.308） | 路径 A（上表） |
|---|---|---|---|
| φ/ψ | +1.045 | +0.790 [0.753, 0.836] | +0.498 |
| OPTIMAL RMSD（159 CA） | +1.077 | **+0.871** [0.841, 0.904] | **+2.866** |
| ALPHARMSD | +4.961 | +1.785 [1.767, 1.802] | +0.566 |
| coordination 900 对 | +1.155 | +0.883 [0.875, 0.893] | +0.480 |
| coordination 1e4 对 | +2.608 | +0.929 [0.904, 0.958] | +0.498 |
| coordination 99,856 对 | +6.546 | +2.483 [2.467, 2.499] | +0.769 |

读法：
1. 8 线程时 PLUMED 的下限降到约 0.8 ms，仍高于路径 A 的约 0.5 ms。
2. 8 线程下路径 A 的优势：coordination 1e5 对约 3.2 倍，ALPHARMSD 约 3.2 倍；900 对和 φ/ψ 约 1.6–1.8 倍。
   **RMSD 上路径 A 慢 3.3 倍。**
3. 两列 PLUMED 来自两个进程（base 0.288 vs 0.308），列之间不是按轮配对的，比较时只能看量级。
   φ/ψ 在 8 线程下也降了 0.25 ms，原因（PLUMED 每步处理全部原子的接口有并行部分，还是两次运行的条件不同）没查。

## yayoi42（RTX 4080 Super，i7-12700K）PBS 作业 21700，2026-10-31：全部失败，没有数据

`pbs_yayoi42.zsh`（compare.py 原样，PLUMED 线程 1/4/8/12）。4 组都在 `import _openmmplumed` 时报
`ImportError: libmpi.so.40: cannot open shared object file`（`run_yayoi42/t*.out`）。
原因：plumed4dev 是 MPI 版，`libplumedKernel.so` 链接的是 181 系统里的 `/usr/lib/libmpi.so.40`（`ldd` 核实）；
yayoi42 上没有这个库，openmm_dev 环境里也没有 `libmpi*`。和 glibc、CUDA 都无关。
另外，plumed4dev 是用 181 的系统 gcc 编的，需要 GLIBC_2.44；换到别的节点，这一项也可能出问题。

**作业 21702（加了 `module load openmpi/5.0.10_gcc14.4.0`，用户 2026-10-31）：libmpi 的问题解决了，但 4 组又全部失败**，
报 `/lib64/libm.so.6: version 'GLIBC_2.43' not found (required by plumed4dev/lib/libplumedKernel.so)`。yayoi42 系统的 glibc
低于 2.43。plumed4dev 只能在 181 这类新系统上用，这一点已经坐实。它还链接了系统的 lapack / blas / fftw / zlib
（`compile_options.sh`，`mpic++ -O3 -fopenmp`），换节点时也可能缺。

## 可移植 PLUMED（用户 2026-10-31："/home/ruigengji/plumed-2.10.1 有源代码 你拿环境编译一个"）

用 `/home/ruigengji/plumed-2.10.1` 源码原地重新 configure（**该目录里原来给 plumed4dev 编的产物已被 `make clean` 清掉**；
已经装好的 `plumed4dev/` 不受影响）：openmm_dev 的 conda gcc 14.3，`CXXFLAGS=-O3`（OpenMP 由 configure 自动打开），
`--disable-mpi --disable-external-blas --disable-external-lapack --disable-libsearch --disable-python`。
`LDFLAGS` 指向 `envs/openmm_dev/lib`；链接 `plumed` 可执行文件时用 `make LIBS=...` 补上同一路径（configure 会覆盖 LIBS）。
装到 `plumed_portable/`：`libplumedKernel.so` 要求的 glibc 最高是 GLIBC_2.27，没有 MPI、外部 lapack/blas。
openmm-plumed 和 Python 包装重新链接到这份 PLUMED，放在 `build_portable/`；`compare.py` 和 PBS 脚本改成用它。
过程中失败了 4 次：旧 .o 没清；libgomp 路径没传给可执行文件的链接；configure 覆盖了 LIBS。日志是 `plumed_portable_*.log`。

## yayoi29（RTX 3090，Ryzen 5950X）PBS，2026-10-31

`pbs_yayoi42.zsh`（host 改成 yayoi29），`compare.py` 10 轮 × 1000 步，PLUMED 线程 1/4/8/16 各跑一整组，每组都在同一进程里
按轮配对。输出 `run_yayoi29/compare_t*.{log,json}`。4 组偏置能量和 181 那次逐位相同（可移植 PLUMED 数值一致）。

| 额外开销 ms/step（base 0.25–0.27） | 原生 | 路径 A | PLUMED 1 线程 | 4 线程 | 8 线程 | 16 线程 |
|---|---|---|---|---|---|---|
| φ/ψ | +0.04 | +0.33 | +0.21 | +0.20 | +0.21 | +0.23 |
| OPTIMAL RMSD（159 CA） | — | +2.64 | +0.19 | +0.20 | +0.21 | +0.25 |
| ALPHARMSD | — | +0.42 | +0.97 | +0.35 | +0.29 | +0.31 |
| coordination 900 对 | +0.02 | +0.33 | +0.20 | +0.21 | +0.21 | +0.24 |
| coordination 1e4 对 | +0.03 | +0.35 | +0.28 | +0.21 | +0.22 | +0.26 |
| coordination 99,856 对 | +0.05 | +0.59 | +1.96 | +0.72 | +0.46 | +0.34 |

（路径 A 列取四次运行的范围中值，四次之间差 ≤ 0.02。区间见 log，都在 ±0.01–0.03。）

读法：
1. **这台机器上 PLUMED 的下限约 0.20 ms，比路径 A 的约 0.33 ms 低**。181 上 PLUMED 的下限是约 1.0 ms，差了 5 倍。
   两台机器之间，CPU、GPU、驱动、系统和 PLUMED 的构建（plumed4dev：MPI 版、系统 gcc 16；这里：无 MPI、conda gcc 14）
   全都不同，**是哪一项造成的，没有分开测，不知道**。
2. PLUMED 开 8 个及以上线程时，**路径 A 在所有 CV 上都比 PLUMED 慢**。PLUMED 单线程时，路径 A 在 ALPHARMSD（0.42 vs 0.97）
   和 1e5 对 coordination（0.59 vs 1.96）上更快；4 线程时路径 A 只在 1e5 对 coordination 上更快（0.59 vs 0.72）。
   （2026-11-01 更正：原文写"4 个及以上"，与上表 4 线程 coordination 1e5 对一格不符。）
3. 181 上得出的"路径 A 全面占优（除 RMSD）"在这台机器上不成立。181 的结论不能推广。
4. 原生 CustomCVForce 仍然比两者都快。

## fulda（RTX 5090，Core Ultra 9 285K），2026-11-07（用户："看  handoff 然后继续做性能测试"；"好的 因为现在 fulda空的"）

`run_fulda.sh`（PID 65052 / 65053，`pids_fulda.txt`），同一个 `compare.py`，10 轮 × 1000 步，PLUMED 线程 1/4/8/16 各一整组，
08:21–08:29。开始时 fulda load 0.02、GPU 0 %、2 MiB（`run_fulda/env.txt`）；**181 上同时没有任务**（回归在它结束后才启动）。
输出 `run_fulda/compare_t*.{log,json}`。偏置能量：PLUMED 与 yayoi29 逐位相同，TorchForce 与 yayoi29 的差在 mixed 精度噪声内
（coord316 671307.9 vs 671311.4 kJ/mol，相对 5e-6）；coordination 的 PLUMED 值偏小是 PLUMED 默认拉伸开关函数（上文已解释）。

| 额外开销 ms/step（base 0.1415） | 原生 | 路径 A | PLUMED 1 线程 | 4 线程 | 8 线程 | 16 线程 |
|---|---|---|---|---|---|---|
| φ/ψ | +0.018 | +0.247 | +0.171 | +0.168 | +0.161 | +0.144 |
| OPTIMAL RMSD（159 CA） | — | +0.472 | +0.169 | +0.160 | +0.161 | +0.152 |
| ALPHARMSD | — | +0.312 | +0.973 | +0.388 | +0.275 | +0.222 |
| coordination 900 对 | +0.007 | +0.236 | +0.165 | +0.167 | +0.165 | +0.148 |
| coordination 1e4 对 | +0.011 | +0.251 | +0.234 | +0.183 | +0.170 | +0.146 |
| coordination 99,856 对 | +0.021 | +0.382 | +1.571 | +0.785 | +0.494 | +0.275 |

（路径 A 列四组之间差 ≤ 0.001；所有 95 % 区间：原生、路径 A ±0.0005 以内，PLUMED ±0.005–0.04，见 log。）

读法：
1. **5090 上 PLUMED 的下限约 0.14–0.17 ms，路径 A 的下限约 0.24 ms**（φ/ψ、coordination 900 对）；和 yayoi29 同一个方向。
2. 路径 A 只在 PLUMED 线程少的时候赢：1 线程时 ALPHARMSD（0.31 vs 0.97）、1e5 对 coordination（0.38 vs 1.57）；
   8 线程时只剩 1e5 对 coordination（0.38 vs 0.49）；**16 线程时路径 A 在所有 CV 上都比 PLUMED 慢**。
   OPTIMAL RMSD 路径 A 在任何线程数下都慢约 3 倍（0.47 vs 0.15–0.17）。
3. **原生 CustomCVForce 在能写出来的 CV 上远快于两者**：1e5 对 coordination 只多 0.021 ms。也就是说这些 CV 在 GPU 上的计算量本身很小，
   路径 A 的开销主要是 TorchForce 的底价（11-04 测的空 TorchForce +0.16 ms，`../2026-11-04_molink_vs_torch_5090/`），不是 CV 计算。
   这和 MOLINK φ/ψ 只多 0.004 ms 一致：重 CV 放进 MOLINK（M3）预计能拿到接近原生的开销——**推断，MOLINK 还没有重 CV，没测**。
4. 路径 A 的 OPTIMAL RMSD 在 3090 上是 +2.64，这里 +0.47；10-28 账本（5090）是 +1.4。中间有 11-01 的性能修复（rmsd），
   差别来自卡还是来自代码改动，**没有分开测，不知道**。
5. 这里只有静态 harmonic bias（路径 A），没有 MetaD；MetaD 的端到端对照仍只有 φ/ψ（`../2026-11-05_metad_profile/RESULTS.md`）。

## 没做 / 下一步

- 正式对照：在同一张高端卡上，按账本口径（`experiments/2026-10-28_perf_ledger/`：10 轮、打乱顺序、配对 bootstrap），
  比较 base / 原生 / PlumedForce / 我们的路径 A、B；CV 计算量要扫描（例如 coordination 的原子对数、RMSD 的原子数），
  找交叉点。PLUMED 的线程数（`PLUMED_NUM_THREADS`）要固定并写明。计划表另交。
- fulda：用户说新机器的 glibc 没问题（plumed4dev 需要 GLIBC_2.44）。180 上那次 `CPU ISA level is lower than required`
  是哪个库报的，没查；第一次上 fulda 时先加载一次确认。
