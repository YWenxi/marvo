#!/bin/bash
# Launch the 5r-pyvisionpool strict run (config header has the details).
# Lives in a script file so its argv stays free of 'slime' (repo cleanup
# pkills match that substring).
set -u
cd /root/slime-rzero
LOG=logs/5r_pyvisionpool_$(date +%Y%m%d).log
PYTHONPATH=/root/slime-rzero WANDB_MODE=offline \
  python3 -m examples.marvo.entrypoints.run \
    examples/marvo/configs/pyvision/rzero_pyvision_qwen2_5_7b_sft_strict_5r_pyvisionpool.yaml \
    >> "$LOG" 2>&1
echo "[exit] $(date) rc=$?" >> "$LOG"
