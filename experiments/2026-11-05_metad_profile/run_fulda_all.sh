#!/bin/bash
# fulda (RTX 5090), 2026-11-06 (user: "fulda 上跑完了。。。 你有什么要测试的跑一波"): the two prepared runs one after the
# other on the one GPU: (1) compare.py --pathb (per-step overhead + table commit, same process), (2) end-to-end strict
# WT-MetaD (profile_run.py). Both smoke-passed on 181. Not resumable (rerun from scratch).
set -o pipefail
cd /home/ruigengji/openmm-ES
echo "start $(date -Is)"
bash experiments/2026-11-04_molink_vs_torch_5090/run_fulda_pathb.sh; echo "pathb exit=$? $(date -Is)"
bash experiments/2026-11-05_metad_profile/run_fulda_e2e.sh; echo "e2e exit=$? $(date -Is)"
