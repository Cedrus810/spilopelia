# PLUMED 2.10.1 全模块可移植构建（2026-11-16）

用户原话（2026-11-16，逐字）："你就给我一个 通用版本的plumed  导致  你现在 编译那么麻烦吗？" → Claude 答：照 10-31 `plumed_portable` 的做法只加 `--enable-modules=all` → 用户："那就是给他补上 。。。补上all"。同日用户："你再给我折腾glibc 我和你没完"。

## 做法（`build_plumed_all.sh`）

- 源码 `/home/ruigengji/plumed-2.10.1`，原地 `make clean` 后重新 configure（10-31 的 portable 编译产物被清掉；已装好的 `../2026-10-30_openmm_plumed/plumed_portable/` 和 `plumed4dev/` 不受影响）。
- 编译器、参数与 10-31 相同：openmm_dev 的 conda gcc 14.3，`CXXFLAGS=-O3`，`LDFLAGS` / `LIBS` 指向 openmm_dev/lib，
  `--disable-mpi --disable-external-blas --disable-external-lapack --disable-libsearch --disable-python`，**另加 `--enable-modules=all`**。
- 装到 `plumed_all/`。openmm-plumed（`../2026-10-30_openmm_plumed/src/openmm-plumed-master`，同一份源码）重新 cmake 链接到它，
  Python 包装（复用 10-31 的 swig 产物 `PlumedPluginWrapper.cpp`）用 conda g++ 直接编，放在 `build_all/`。没有装进任何环境。
- 耗时：181 上 NFS 慢，`make clean` 约 9 分钟，整个 PLUMED 部分 14:00 → 约 14:31；插件 1 分钟内。
  插件第一次失败：g++ 缺 numpy 头文件路径，脚本已补 `numpy/_core/include`。

## 核对（181，只读）

- `plumed config module`：opes on、adjmat on、symfunc on、multicolvar on（10-31 的 portable 里 opes / adjmat / symfunc 都是 off）。
- `plumed info --version` = 2.10；`libplumedKernel.so` 要求的 glibc 最高 GLIBC_2.27（`objdump -T`），`ldd` 无缺库、无 MPI。
- `build_all/python/_openmmplumed*.so` 的 `ldd`：`libOpenMMPlumed.so`、`libplumed.so`、`libplumedKernel.so` 都指向本目录；
  openmm_dev 的 python 能 `import openmmplumed`。
- **实际运行**：183（kasuga02）上 SERT OPES_METAD + CONTACT_MATRIX 输入能建 Context 并积分（`../2026-11-16_sert_opes/`）。
  fulda / PBS 节点上还没实际跑过这份构建（10-31 那份同配方的 portable 在 fulda、yayoi29 上跑过）。

## 用法

```bash
PYTHONPATH=experiments/2026-11-16_plumed_all/build_all/python:src python ...   # rpath 已写好，不需要 LD_LIBRARY_PATH
LD_LIBRARY_PATH=experiments/2026-11-16_plumed_all/plumed_all/lib experiments/2026-11-16_plumed_all/plumed_all/bin/plumed ...
```
