#!/bin/bash
# Launch the qwen2_5-7b-RL (PyVision-Image-7B-RL) 3r-pyvisionpool
# OFFICIAL-regime ACC_MARGIN run (config header has the details). Lives in a
# script file so its argv stays free of 'slime' (repo cleanup pkills match
# that substring).
set -u
cd /root/slime-rzero
LOG=logs/3r_official_qwen2_5_7b_rl_$(date +%Y%m%d).log
PYTHONPATH=/root/slime-rzero WANDB_MODE=offline \
  python3 -m examples.marvo.entrypoints.run \
    examples/marvo/configs/pyvision/rzero_pyvision_qwen2_5_7b_rl_official_acc_margin_3r_pyvisionpool.yaml \
    >> "$LOG" 2>&1
echo "[exit] $(date) rc=$?" >> "$LOG"
