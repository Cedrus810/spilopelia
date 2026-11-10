#!/bin/zsh
# PBS 模板。只改标了 ← 的几处，其余不动。来源：/home/ruigengji/E3D/learn_thermal.zsh 头部（跑通过）。
# 不加 set -u（mamba activate 遇到未定义变量会退出）；不夹带冒烟/测试步骤。
# 提交：qsub job.zsh
# 节点备注：yayoi07 物理 5×RTX A4000 16GB，PBS 只登记 ngpus=4、ncpus=32、mem≈126GB（2026-10-23 pbsnodes + nvidia-smi 核实）
# #PBS 行末尾不能带注释（qsub 报 directive error，2026-10-23 实测），要改的项说明写在上一行：
# ← -q：walltime > 72h 改成 week
#PBS -q default
# ← select：host 填空节点；ncpus/ngpus/mem 按节点改（纯 CPU 节点去掉 ngpus）
#PBS -l select=1:ncpus=32:ngpus=1:mem=48gb:host=yayoi29
# ← walltime：default 最多 72h；week 最多 144h
#PBS -l walltime=03:00:00
#PBS -j oe
# ← -N：作业名
#PBS -N plumed_cmp
test $PBS_O_WORKDIR && cd $PBS_O_WORKDIR
. /home/apps/Modules/init/profile.sh
export MODULEPATH=/home/ruigengji/modulefiles:$MODULEPATH
# module load CUDA                                         # ← 只有 pyscf-env 需要（用户印象，未核实），其他环境别加
module load openmpi/5.0.10_gcc14.4.0                       # ← plumed4dev 链接 libmpi.so.40（用户 2026-10-31："module load 一下就行了"）

export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba
export MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev                                  # ← 环境名

cd /home/ruigengji/openmm-ES                               # ← 项目目录
export OMP_NUM_THREADS=32 MKL_NUM_THREADS=32               # ← 等于 ncpus
P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python    # ← 和环境名一起改
echo "=== $(date '+%F %T')  host $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# ← 运行命令：compare.py（181 上跑通过；现改用 build_portable / plumed_portable），yayoi29（5950X 物理 16 核，RTX 3090）
#   PLUMED 线程 1/4/8/16 各一整组 17 个配置，10 轮；每组写 compare_t<T>.json，已有就跳过（重新 qsub 同一脚本即续跑）
E=experiments/2026-10-30_openmm_plumed
O=$E/run_yayoi29
mkdir -p $O
export LD_LIBRARY_PATH=$PWD/$E/plumed_portable/lib:$LD_LIBRARY_PATH PYTHONPATH=src:tests:$E/build_portable/python
for T in 1 4 8 16; do
  if [[ -f $O/compare_t$T.json ]]; then echo "skip t$T (done)"; continue; fi
  PLUMED_NUM_THREADS=$T OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T $P -u $E/compare.py --out $O --rounds 10 > $O/t$T.out 2>&1
  echo "t$T exit $? $(date '+%F %T')"
done
echo "=== done $(date '+%F %T') ==="
