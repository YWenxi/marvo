#!/usr/bin/env bash
# Launch a tmux session for R-Zero training monitoring.
#
# Layout:
#   +----------------------------------+-------------------+
#   |                                  |     nvtop (GPU)   |
#   |   train_rzero.sh <config.yaml>   +-------------------+
#   |   (command pre-typed, not run)   | tail -f solver log|
#   +----------------------------------+-------------------+
#
# Usage: bash tmux_init.sh [CONFIG_YAML]
#   CONFIG_YAML default: ../configs/rzero.yaml

set -euo pipefail

SESSION="rzero"
CONFIG="${1:-examples/visual_rzero/exps/rzero/configs/rzero-unc.yaml}"

# Resolve to absolute so send-keys shows a clean relative or absolute path.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CMD="bash ${SCRIPT_DIR}/train_rzero.sh ${CONFIG}"

# If a session with this name already exists, attach to it.
if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "[tmux_init] Session '${SESSION}' already exists — attaching."
  tmux attach-session -t "${SESSION}"
  exit 0
fi

# ---- create session (detached) ----
tmux new-session -d -s "${SESSION}" -n "train"

# ---- left pane (pane 0): pre-type the training command ----
tmux send-keys -t "${SESSION}:train.0" "${CMD}"

# ---- split right (vertical) ----
tmux split-window -h -t "${SESSION}:train.0"

# ---- right-upper (pane 1): nvtop ----
tmux send-keys -t "${SESSION}:train.1" "nvtop" Enter

# ---- split right pane horizontally for logs ----
tmux split-window -v -t "${SESSION}:train.1"

# ---- right-lower (pane 2): tail solver log ----
tmux send-keys -t "${SESSION}:train.2" "tail -f /tmp/rzero_solver.log" Enter

# ---- resize to give the left panel more room (60% width) ----
# tmux resize-pane -t "${SESSION}:train.0" -x 100

# ---- resize the right panel to give the upper pane more room (10% height) ----
tmux resize-pane -t "${SESSION}:train.1" -y 120

# ---- select the left pane so the user is ready to hit Enter ----
tmux select-pane -t "${SESSION}:train.0"

# ---- attach ----
tmux attach-session -t "${SESSION}"
