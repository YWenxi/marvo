#!/usr/bin/env bash
# R-Zero Solver phase: train the Solver ("thinking with images" agent) for
# N_STEPS on the difficulty-filtered MCQ parquet collected this round.
#
# Unlike the Challenger phase there is NO external server: the Solver IS the
# policy, and slime's own sglang rollout serves the multi-turn image_zoom_in_tool
# loop (rzero.solver_rollout.generate). So the whole node is the actor.
#
# Required env:
#   HF_CHECKPOINT    starting Solver HF weights for this round.
#   SAVE_DIR         fresh FSDP --save dir for this round's Solver checkpoint.
#   N_STEPS          Solver training steps this round (--num-rollout).
#   SOLVER_PARQUET   parquet from collect_mcqs.py.
# Optional env: SOLVER_MAX_TURNS, GOLD_KEY, SOLVER_FORMAT_PENALTY, MODEL_NAME.

if [ -f .env ]; then source .env; fi
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../../../.." &>/dev/null && pwd)"

HF_CHECKPOINT=${HF_CHECKPOINT:?set HF_CHECKPOINT (starting Solver weights)}
SAVE_DIR=${SAVE_DIR:?set SAVE_DIR (fresh FSDP save dir for this round)}
N_STEPS=${N_STEPS:?set N_STEPS (Solver steps this round)}
SOLVER_PARQUET=${SOLVER_PARQUET:?set SOLVER_PARQUET (collect_mcqs.py output)}

SOLVER_MAX_TURNS=${SOLVER_MAX_TURNS:-8}
GOLD_KEY=${GOLD_KEY:-gold_label}
SOLVER_FORMAT_PENALTY=${SOLVER_FORMAT_PENALTY:--0.5}
MODEL_NAME=${MODEL_NAME:-Qwen3-VL-4B-Instruct}
MODEL_NAME_LOWER=$(echo "$MODEL_NAME" | tr '[:upper:]' '[:lower:]')

# Multi-turn solver transcript (image + crops + reasoning) needs a large response
# budget. As in train_configurable.sh we do NOT set --rollout-max-context-len
# (it trips a broken VLM length-filter path); this caps the whole transcript.
ROLLOUT_MAX_RESPONSE_LEN=${ROLLOUT_MAX_RESPONSE_LEN:-6144}
VLM_CACHE_SIZE_MB=${VLM_CACHE_SIZE_MB:-0}

# Chunked fp32 log-prob/entropy (slime --logprob-chunk-size). 0 = legacy
# full-tensor path (bitwise-identical to the pre-flag behavior); >0 bounds the
# fp32 [T, vocab] materialization at the log-prob step to chunks of this many
# rows (~3.7x lower peak at 1024). See exps/TROUBLESHOOTING.md section 5.
LOGPROB_CHUNK_SIZE=${LOGPROB_CHUNK_SIZE:-0}

TOTAL_GPUS=$(nvidia-smi -L | wc -l)
ALL_GPUS=$(seq -s, 0 $((TOTAL_GPUS - 1)))

echo "train_solver: TOTAL=$TOTAL_GPUS ($ALL_GPUS)  N_STEPS=$N_STEPS  data=$SOLVER_PARQUET"

# --- 1. Clean stale ray/sglang state ----------------------------------------
echo "train_solver: cleaning up stale ray state"
ray stop --force >/dev/null 2>&1 || true
pkill -9 sglang 2>/dev/null || true
# Also kill the launcher that owns the port (name match only catches workers;
# same stale-server failure mode as train_challenger_phase.sh).
pkill -9 -f "sglang.launch_server" 2>/dev/null || true
pkill -9 -f "ray::" 2>/dev/null || true
# Narrowed: match the slime python workers, NOT this bash launcher (whose
# absolute path contains 'slime-rzero', so a bare `pkill -f slime` self-kills
# when train_rzero.sh invokes this script by absolute path).
pkill -9 -f "python3.*slime" 2>/dev/null || true
sleep 2

export CUDA_VISIBLE_DEVICES="$ALL_GPUS"
export PYTHONBUFFERED=16
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}

echo "train_solver: starting ray head num-gpus=$TOTAL_GPUS"
ray start --head --node-ip-address "$MASTER_ADDR" --port 6380 --num-gpus "$TOTAL_GPUS" --disable-usage-stats

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"${REPO_ROOT}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"SGLANG_VLM_CACHE_SIZE_MB\": \"${VLM_CACHE_SIZE_MB}\"
  }
}"

CKPT_ARGS=(
  --hf-checkpoint "$HF_CHECKPOINT"
  --load "$SAVE_DIR"          # no-op on a fresh dir => start_rollout_id=0
  --save "$SAVE_DIR"
  --save-interval "$N_STEPS"
)

ROLLOUT_ARGS=(
  --prompt-data "$SOLVER_PARQUET"
  --input-key messages
  --metadata-key metadata
  --multimodal-keys '{"image": "images"}'
  --apply-chat-template
  --rollout-shuffle
  --num-rollout "$N_STEPS"
  --rollout-batch-size 8
  --n-samples-per-prompt 8
  --rollout-max-response-len "$ROLLOUT_MAX_RESPONSE_LEN"
  --rollout-temperature 1.0
  --global-batch-size 64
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
  --router-balance-abs-threshold 16
)

FSDP_ARGS=(
  --train-backend fsdp
  --gradient-checkpointing
  --update-weight-buffer-size 536870912
  --sglang-attention-backend fa3
  --attn-implementation flash_attention_3
)
if [ "${LOGPROB_CHUNK_SIZE:-0}" != "0" ]; then
  FSDP_ARGS+=(--logprob-chunk-size "$LOGPROB_CHUNK_SIZE")
fi

MISC_ARGS=(
  --actor-num-nodes 1
  --actor-num-gpus-per-node ${TOTAL_GPUS}
  --colocate
)

CUSTOM_ARGS=(
  --custom-rm-path examples.visual_rzero.exps.rzero.solver_reward.custom_rm
  --custom-generate-function-path examples.visual_rzero.exps.rzero.solver_rollout.generate
  --solver-max-turns "$SOLVER_MAX_TURNS"
  --gold-key "$GOLD_KEY"
  --solver-format-penalty "$SOLVER_FORMAT_PENALTY"
)

if [ -n "${WANDB_API_KEY:-}" ]; then
   WANDB_ARGS=(
      --use-wandb
      --wandb-project visual-thinking-rzero
      --wandb-group rzero-solver-${MODEL_NAME_LOWER}
      --wandb-key ${WANDB_API_KEY}
   )
else
   WANDB_ARGS=()
fi

ray job submit --address="http://127.0.0.1:8265" \
  --runtime-env-json="${RUNTIME_ENV_JSON}" \
  -- python3 "${SCRIPT_DIR}/../train_solver.py" \
  "${CKPT_ARGS[@]}" \
  "${ROLLOUT_ARGS[@]}" \
  "${OPTIMIZER_ARGS[@]}" \
  "${GRPO_ARGS[@]}" \
  "${SGLANG_ARGS[@]}" \
  "${FSDP_ARGS[@]}" \
  "${MISC_ARGS[@]}" \
  "${CUSTOM_ARGS[@]}" \
  "${WANDB_ARGS[@]}"

echo "train_solver: training done; stopping ray"
ray stop --force >/dev/null 2>&1 || true
