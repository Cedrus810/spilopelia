#!/bin/zsh
# PBS 模板。只改标了 ← 的几处，其余不动。来源：/home/ruigengji/E3D/learn_thermal.zsh 头部（跑通过）。
# 不加 set -u（mamba activate 遇到未定义变量会退出）；不夹带冒烟/测试步骤。
# 提交（HOST 换成空节点名）：sed 's/HOST/yayoi30/g' pbs_sert_1ns.zsh > pbs_sert_1ns_yayoi30.zsh && qsub pbs_sert_1ns_yayoi30.zsh
# 内容：同一张卡上依次 MOLINK、TorchForce、openmm-plumed 各 1 ns（run_1ns.sh）；重交同一个脚本即续跑（跑完的腿跳过）。
# ← -q：walltime > 72h 改成 week
#PBS -q default
# ← select：host 填空节点；ncpus/ngpus/mem 按节点改（纯 CPU 节点去掉 ngpus）
#PBS -l select=1:ncpus=16:ngpus=1:mem=60gb:host=HOST
# ← walltime：default 最多 72h；week 最多 144h
#PBS -l walltime=72:00:00
#PBS -j oe
# ← -N：作业名
#PBS -N sert_1ns
test $PBS_O_WORKDIR && cd $PBS_O_WORKDIR
. /home/apps/Modules/init/profile.sh
export MODULEPATH=/home/ruigengji/modulefiles:$MODULEPATH
# module load CUDA                                         # ← 只有 pyscf-env 需要（用户印象，未核实），其他环境别加

export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba
export MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev                                  # ← 环境名

cd /home/ruigengji/openmm-ES                               # ← 项目目录
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16               # ← 等于 ncpus
P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python    # ← 和环境名一起改
echo "=== $(date '+%F %T')  host $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

bash experiments/2026-11-16_sert_opes/run_1ns.sh run_$(hostname -s)   # ← 运行命令
echo "=== done $(date '+%F %T') ==="
