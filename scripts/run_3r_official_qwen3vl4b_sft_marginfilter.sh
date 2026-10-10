#!/bin/bash
# Launch the qwen3vl-4b-SFT 3r-pyvisionpool OFFICIAL-regime ACC_MARGIN run with
# the MARGIN difficulty filter (collection.filter_kind: margin — config header
# has the details and motivation). Lives in a script file so its argv stays
# free of 'slime' (repo cleanup pkills match that substring).
set -u
cd /root/slime-rzero
LOG=logs/3r_official_qwen3vl4b_sft_marginfilter_$(date +%Y%m%d).log
PYTHONPATH=/root/slime-rzero WANDB_MODE=offline \
  python3 -m examples.marvo.entrypoints.run \
    examples/marvo/configs/pyvision/rzero_pyvision_qwen3vl4b_sft_official_acc_margin_marginfilter_3r_pyvisionpool.yaml \
    >> "$LOG" 2>&1
echo "[exit] $(date) rc=$?" >> "$LOG"
