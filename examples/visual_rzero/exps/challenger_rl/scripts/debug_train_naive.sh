#!/usr/bin/env bash
# Naive-Challenger RL training launcher.
#
# Boots a standalone Solver sglang server on the top-end GPUs and trains the
# Challenger via slime on the remaining GPUs. The Solver is consumed by the
# custom reward (examples.visual_rzero.exps.challenger_rl.reward.custom_rm)
# over HTTP.
#
# Environment knobs:
#   SOLVER_NUM_GPUS   number of GPUs for the Solver (taken from the high end).
#                     Default: 1.
#   REWARD_TYPE       acc | acc_margin | uncertainty | uncertainty_margin.
#                     Default: uncertainty.
#   SOLVER_MODE       tool | direct | both. Which solver(s) to run; 'both' runs
#                     tool and direct. Unset -> falls back to SOLVER_PRIMARY_MODE.
#                     *_margin rewards always run both regardless. Default: unset.
#   SOLVER_PRIMARY_MODE  tool | direct (fallback mode + reward source for
#                     acc / uncertainty when both run). Default: tool.
#   SOLVER_N_SAMPLES  solver samples per (mode, MCQ). Default: 8.
#   SOLVER_N_TOOL     tool-mode solves per MCQ. Unset -> SOLVER_N_SAMPLES.
#   SOLVER_N_DIRECT   direct-mode solves per MCQ. Unset -> SOLVER_N_SAMPLES.
#   PROMPT_DATA       parquet built by data_prep.py.
#                     Default: /root/datasets/challenger_rl/train.parquet
#   MODEL_NAME        HF model id for both Challenger and Solver.
#                     Default: Qwen3-VL-4B-Instruct.
#   SKIP_SOLVER       set to 1 to assume a Solver is already up at
#                     SOLVER_API_URL (skip launch + health check).
#   SOLVER_API_URL    where the Solver lives. Default: http://127.0.0.1:30001/v1
#
# Single-node only; multi-node would route through SLURM hostnames as in
# slime/utils/external_utils/command_utils.py::execute_train.

# get environment variables from .env file if it exists
if [ -f .env ]; then
  source .env
fi

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../../../.." &>/dev/null && pwd)"

SOLVER_NUM_GPUS=${SOLVER_NUM_GPUS:-4}
# REWARD_TYPE=${REWARD_TYPE:-uncertainty}
REWARD_TYPE=${REWARD_TYPE:-acc_margin}

PROMPT_DATA=${PROMPT_DATA:-datasets/challenger_rl/train.parquet}
MODEL_NAME=${MODEL_NAME:-Qwen3-VL-4B-Instruct}
MODEL_NAME_LOWER=$(echo "$MODEL_NAME" | tr '[:upper:]' '[:lower:]')

SKIP_SOLVER=${SKIP_SOLVER:-0}
SOLVER_PRIMARY_MODE=${SOLVER_PRIMARY_MODE:-direct}
SOLVER_MODE=${SOLVER_MODE:-both}
SOLVER_N_SAMPLES=${SOLVER_N_SAMPLES:-4}
SOLVER_API_URL=${SOLVER_API_URL:-http://127.0.0.1:30001/v1}
SOLVER_CONCURRENCY=${SOLVER_CONCURRENCY:-64}
SOLVER_MAX_TOOL_TURNS=${SOLVER_MAX_TOOL_TURNS:-5}

TOTAL_GPUS=$(nvidia-smi -L | wc -l)
if (( SOLVER_NUM_GPUS >= TOTAL_GPUS )); then
  echo "train_naive: SOLVER_NUM_GPUS=$SOLVER_NUM_GPUS leaves no GPUs for the Challenger (TOTAL=$TOTAL_GPUS)" >&2
  exit 1
fi
CHALLENGER_NUM_GPUS=$((TOTAL_GPUS - SOLVER_NUM_GPUS))
# Bottom GPUs for the Challenger (0..N-S-1); Solver takes the top ones.
CHALLENGER_GPUS=$(seq -s, 0 $((CHALLENGER_NUM_GPUS - 1)))

echo "train_naive: TOTAL=$TOTAL_GPUS  CHALLENGER=$CHALLENGER_NUM_GPUS ($CHALLENGER_GPUS)  SOLVER=$SOLVER_NUM_GPUS"

# --- 1. Clean up any stale slime/ray state (BEFORE launching Solver) --------
# Must happen before the Solver launch: `pkill -f "slime"` would otherwise
# match the brand-new Solver process whose argv contains the slime repo path
# (e.g. /root/slime-rzero/examples/visual_rzero/.../configs/...yaml).
echo "train_naive: cleaning up stale ray state"
ray stop --force >/dev/null 2>&1 || true
pkill -9 sglang 2>/dev/null || true
pkill -9 -f "ray::" 2>/dev/null || true
pkill -9 -f "slime" 2>/dev/null || true
sleep 2

# --- 2. Boot the Solver ------------------------------------------------------
if [[ "$SKIP_SOLVER" != "1" ]]; then
  echo "train_naive: launching Solver ($SOLVER_NUM_GPUS GPUs from the high end)"
  bash "$SCRIPT_DIR/launch_solver.sh" "$SOLVER_NUM_GPUS"

  echo "train_naive: waiting for Solver $SOLVER_API_URL/models ..."
  for i in $(seq 1 120); do
    if curl -sf "$SOLVER_API_URL/models" >/dev/null 2>&1; then
      echo "train_naive: Solver is up."
      break
    fi
    if (( i == 120 )); then
      echo "train_naive: Solver did not come up within 120s; check /tmp/visual_rzero_solver.log" >&2
      exit 1
    fi
    sleep 1
  done
fi

# --- 3. Restrict the Challenger to the bottom GPUs ---------------------------
export CUDA_VISIBLE_DEVICES="$CHALLENGER_GPUS"
export PYTHONBUFFERED=16
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}

echo "train_naive: starting ray head with num-gpus=$CHALLENGER_NUM_GPUS  (CUDA_VISIBLE_DEVICES=$CHALLENGER_GPUS)"
ray start --head --node-ip-address "$MASTER_ADDR" --port 6380 --num-gpus "$CHALLENGER_NUM_GPUS" --disable-usage-stats

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"${REPO_ROOT}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\"
  }
}"

# --- 4. Slime training args (mirrors examples/true_on_policy_vlm/run_simple.py
#        for the VLM/FSDP path; CUSTOM/REWARD args wire in our Solver-RM) ----
CKPT_ARGS=(
  --hf-checkpoint /root/slime-rzero/pretrained_models/${MODEL_NAME}
)

ROLLOUT_ARGS=(
  --prompt-data "$PROMPT_DATA"
  --input-key messages
  --metadata-key metadata
  --multimodal-keys '{"image": "images"}'
  --apply-chat-template
  --rollout-shuffle
  --num-rollout 1000
  --rollout-batch-size 16
  --n-samples-per-prompt 8
  --rollout-max-response-len 2048
  --rollout-temperature 1.0
  --global-batch-size 128
)

GRPO_ARGS=(
  --advantage-estimator grpo
  --kl-loss-coef 0.00
  --kl-loss-type low_var_kl
  --kl-coef 0.00
  --entropy-coef 0.00
  --eps-clip 0.2
  --eps-clip-high 0.28
)

OPTIMIZER_ARGS=(
  --optimizer adam
  --lr 1e-6
  --lr-decay-style constant
  --weight-decay 0.1
  --adam-beta1 0.9
  --adam-beta2 0.98
)

SGLANG_ARGS=(
  --rollout-num-gpus-per-engine 1
  --sglang-mem-fraction-static 0.6
  # Rollout router keeps the default cache_aware policy (so a prompt's
  # n_samples_per_prompt generations reuse one VLM image prefill on one worker),
  # but its load-rebalance only triggers above --router-balance-abs-threshold
  # in-flight requests. The default (64) >= this batch's concurrency
  # (rollout-batch-size 16 * n-samples-per-prompt 4 = 64), so rebalancing never
  # fired and all generation piled onto one GPU. Lowering it spreads the 16
  # prompt groups across the rollout GPUs while keeping per-prompt cache reuse.
  # Scale this with batch size if you change rollout-batch-size / n-samples.
  --router-balance-abs-threshold 16
)

FSDP_ARGS=(
  --train-backend fsdp
  --gradient-checkpointing
  --update-weight-buffer-size 536870912
  --sglang-attention-backend fa3
  --attn-implementation flash_attention_3
)

MISC_ARGS=(
  --actor-num-nodes 1
  --actor-num-gpus-per-node ${CHALLENGER_NUM_GPUS}
  --colocate
)

CUSTOM_ARGS=(
  --custom-rm-path examples.visual_rzero.exps.challenger_rl.reward.custom_rm
  --reward-type "$REWARD_TYPE"
  --solver-primary-mode "$SOLVER_PRIMARY_MODE"
  --solver-n-samples "$SOLVER_N_SAMPLES"
  --solver-concurrency "$SOLVER_CONCURRENCY"
  --solver-api-url "$SOLVER_API_URL"
  --solver-max-tool-turns "$SOLVER_MAX_TOOL_TURNS"
  --challenger-type naive
)

# Optional knobs: pass through only when set so the Python-side `None` fallback
# (--solver-mode -> --solver-primary-mode; --solver-n-*  -> --solver-n-samples)
# stays in effect.
if [ -n "${SOLVER_MODE:-}" ]; then
  CUSTOM_ARGS+=(--solver-mode "$SOLVER_MODE")
fi
if [ -n "${SOLVER_N_TOOL:-}" ]; then
  CUSTOM_ARGS+=(--solver-n-tool "$SOLVER_N_TOOL")
fi
if [ -n "${SOLVER_N_DIRECT:-}" ]; then
  CUSTOM_ARGS+=(--solver-n-direct "$SOLVER_N_DIRECT")
fi

# Wandb args (only if WANDB_API_KEY is set)
if [ -n "$WANDB_API_KEY" ]; then
   WANDB_ARGS=(
      --use-wandb
      --wandb-project visual-thinking-rzero
      --wandb-group debug-challenger-${MODEL_NAME_LOWER}-reward${REWARD_TYPE}-solver${SOLVER_MODE:-${SOLVER_PRIMARY_MODE}}
      --wandb-key ${WANDB_API_KEY}
      # --disable-wandb-random-suffix
   )
else
   WANDB_ARGS=()
fi

ray job submit --address="http://127.0.0.1:8265" \
  --runtime-env-json="${RUNTIME_ENV_JSON}" \
  -- python3 "${SCRIPT_DIR}/../train_challenger.py" \
  --debug-rollout-only \
  --save-debug-rollout-data /root/slime-rzero/debug_results/data_{rollout_id}.pt \
  "${CKPT_ARGS[@]}" \
  "${ROLLOUT_ARGS[@]}" \
  "${OPTIMIZER_ARGS[@]}" \
  "${GRPO_ARGS[@]}" \
  "${SGLANG_ARGS[@]}" \
  "${FSDP_ARGS[@]}" \
  "${MISC_ARGS[@]}" \
  "${CUSTOM_ARGS[@]}" \
  "${WANDB_ARGS[@]}"
