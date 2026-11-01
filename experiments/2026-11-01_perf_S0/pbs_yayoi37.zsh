#!/bin/zsh
# PBS 模板。只改标了 ← 的几处，其余不动。来源：/home/ruigengji/E3D/learn_thermal.zsh 头部（跑通过）。
# 不加 set -u（mamba activate 遇到未定义变量会退出）；不夹带冒烟/测试步骤。
# 提交：qsub job.zsh
# 节点备注：yayoi07 物理 5×RTX A4000 16GB，PBS 只登记 ngpus=4、ncpus=32、mem≈126GB（2026-10-23 pbsnodes + nvidia-smi 核实）
# #PBS 行末尾不能带注释（qsub 报 directive error，2026-10-23 实测），要改的项说明写在上一行：
# ← -q：walltime > 72h 改成 week
#PBS -q default
# ← select：host 填空节点；ncpus/ngpus/mem 按节点改（纯 CPU 节点去掉 ngpus）
#PBS -l select=1:ncpus=32:ngpus=1:mem=60gb:host=yayoi37
# ← walltime：default 最多 72h；week 最多 144h
#PBS -l walltime=01:00:00
#PBS -j oe
# ← -N：作业名
#PBS -N perf_S0
test $PBS_O_WORKDIR && cd $PBS_O_WORKDIR
. /home/apps/Modules/init/profile.sh
export MODULEPATH=/home/ruigengji/modulefiles:$MODULEPATH
# module load CUDA                                         # ← 只有 pyscf-env 需要（用户印象，未核实），其他环境别加

export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba
export MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev                                  # ← 环境名

cd /home/ruigengji/openmm-ES                               # ← 项目目录
export OMP_NUM_THREADS=32 MKL_NUM_THREADS=32               # ← 等于 ncpus
P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python    # ← 和环境名一起改
echo "=== $(date '+%F %T')  host $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# ← 运行命令：性能修复 S0 同机重测（docs/design_performance_repair_2026-11-01.md §6），当前源码（快照 src_snapshot/）。
#   ledger_protein.py 与 10-28 fulda 账本同一脚本（跑通过），DHFR，10 轮 × 2000 步，轮换，配对 bootstrap。
#   RTX 5080 不是设计稿的目标卡（4090/5090）：结果只作定位/反例。已有 json 就跳过（重新 qsub 即续跑）。
O=experiments/2026-11-01_perf_S0/yayoi37_5080
mkdir -p $O
done_json=($O/ledger_dhfr_mixed_*.json(N))
if (( $#done_json )); then
  echo "skip ledger (done: $done_json)"
else
  PYTHONPATH=src:tests $P -u experiments/2026-10-28_perf_ledger/ledger_protein.py --system dhfr --out $O --rounds 10 \
    --steps 2000 --only nativeA_pp torchA_pp_g1 torchA_pp_g0 nativeB_pp torchB_pp_g1 torchA_rmsd_g1 torchA_alpha_g1 \
    nativeA_coord torchA_coord_g1 torchA_trivial_g1 torchA_trivial_g0 > $O/ledger_dhfr.out 2>&1
  echo "ledger exit $? $(date '+%F %T')"
fi
echo "=== done $(date '+%F %T') ==="
