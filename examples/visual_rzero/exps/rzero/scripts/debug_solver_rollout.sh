#!/usr/bin/env bash
# Debug the R-Zero Solver rollout with slime's --debug-rollout-only mode.
#
# This runs ONLY the Solver's multi-turn image_zoom_in_tool rollout
# (rzero.solver_rollout.generate) + the reward (rzero.solver_reward.custom_rm) --
# NO training, NO weight sync, NO FSDP actor. The whole node serves the rollout,
# and every generated trajectory (tokens, log-probs, loss_mask, reward, and the
# stashed <answer>) is dumped to a .pt file you can inspect. Use this to verify
# the new Solver-side plumbing end to end before committing GPU-hours to a real
# co-training run:
#
#   * the zoom loop actually fires (a <tool_call> -> cropped <tool_response>),
#   * the loss mask is 1 on model tokens and 0 on injected crop/observation tokens,
#   * the episode ends on <answer>...</answer> (or the format penalty kicks in),
#   * solver_reward gives 1.0 / 0.0 / format-penalty as expected.
#
# It is the SOLVE-side twin of challenger_rl/scripts/debug_train_configurable.sh
# (which debugs the WRITE-side Challenger rollout the same way).
#
# Required env:
#   SOLVER_PARQUET   Solver-training parquet. Either a real one from
#                    collect_mcqs.py, or a synthetic one built here on the fly
#                    (set IMAGES_JSONL instead and we build it for you).
#   IMAGES_JSONL     image pool (only needed when SOLVER_PARQUET is not given;
#                    a tiny synthetic parquet is built via debug_make_solver_parquet.py).
# Optional env:
#   HF_CHECKPOINT    weights to roll out (default: base Qwen3-VL-4B-Instruct).
#   IMAGE_ROOT       prefix for relative image paths (synthetic build).
#   NUM_ROLLOUT      rollout iterations to dump (default 1).
#   SOLVER_MAX_TURNS max zoom turns (default 8).
#   DEBUG_LIMIT      synthetic rows to build (default 4).
#   OUT_DIR          where the .pt dumps land (default debug_results/).
#   ROLLOUT_BATCH_SIZE / N_SAMPLES_PER_PROMPT (defaults 2 / 4 -- small for speed).

if [ -f .env ]; then source .env; fi
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../../../.." &>/dev/null && pwd)"

MODEL_NAME=${MODEL_NAME:-Qwen3-VL-4B-Instruct}
HF_CHECKPOINT=${HF_CHECKPOINT:-/root/slime-rzero/pretrained_models/${MODEL_NAME}}
# Solver model family for the synthetic parquet's system prompt. Empty =>
# auto-detect from HF_CHECKPOINT's config.json (matches what the rollout does).
SOLVER_FAMILY=${SOLVER_FAMILY:-$(PYTHONPATH="$REPO_ROOT" python3 -c "
from examples.visual_rzero.exps.vlm_family import detect_family_from_hf
print(detect_family_from_hf('$HF_CHECKPOINT').name)
")}

NUM_ROLLOUT=${NUM_ROLLOUT:-1}
SOLVER_MAX_TURNS=${SOLVER_MAX_TURNS:-8}
GOLD_KEY=${GOLD_KEY:-gold_label}
SOLVER_FORMAT_PENALTY=${SOLVER_FORMAT_PENALTY:--0.5}
DEBUG_LIMIT=${DEBUG_LIMIT:-4}
SOLVER_TRAIN_MODE=${SOLVER_TRAIN_MODE:-tool}
OUT_DIR=${OUT_DIR:-/root/slime-rzero/debug_results}
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-2}
N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT:-4}
ROLLOUT_MAX_RESPONSE_LEN=${ROLLOUT_MAX_RESPONSE_LEN:-6144}
VLM_CACHE_SIZE_MB=${VLM_CACHE_SIZE_MB:-0}

mkdir -p "$OUT_DIR"

# --- 0. Resolve / build the Solver parquet ----------------------------------
if [[ -z "${SOLVER_PARQUET:-}" ]]; then
  : "${IMAGES_JSONL:?set SOLVER_PARQUET (a real parquet) OR IMAGES_JSONL (to build a synthetic one)}"
  SOLVER_PARQUET="$OUT_DIR/solver_debug.parquet"
  echo "debug_solver_rollout: no SOLVER_PARQUET; building synthetic -> $SOLVER_PARQUET"
  PREP_ARGS=(--images-jsonl "$IMAGES_JSONL" --output "$SOLVER_PARQUET" --limit "$DEBUG_LIMIT" --solver-train-mode "$SOLVER_TRAIN_MODE" --family "$SOLVER_FAMILY")
  [ -n "${IMAGE_ROOT:-}" ] && PREP_ARGS+=(--image-root "$IMAGE_ROOT")
  PYTHONPATH="$REPO_ROOT" python -m examples.visual_rzero.exps.rzero.debug_make_solver_parquet "${PREP_ARGS[@]}"
else
  echo "debug_solver_rollout: using SOLVER_PARQUET=$SOLVER_PARQUET"
fi

TOTAL_GPUS=$(nvidia-smi -L | wc -l)
ALL_GPUS=$(seq -s, 0 $((TOTAL_GPUS - 1)))
echo "debug_solver_rollout: TOTAL=$TOTAL_GPUS ($ALL_GPUS)  NUM_ROLLOUT=$NUM_ROLLOUT  data=$SOLVER_PARQUET"

# --- 1. Clean stale ray/sglang state ----------------------------------------
echo "debug_solver_rollout: cleaning up stale ray state"
ray stop --force >/dev/null 2>&1 || true
pkill -9 sglang 2>/dev/null || true
# Also kill the launcher that owns the port (name match only catches workers;
# same stale-server failure mode as train_challenger_phase.sh).
pkill -9 -f "sglang.launch_server" 2>/dev/null || true
pkill -9 -f "ray::" 2>/dev/null || true
# Narrowed: match the slime python workers, NOT this bash launcher (whose
# absolute path contains 'slime-rzero', so a bare `pkill -f slime` self-kills).
pkill -9 -f "python3.*slime" 2>/dev/null || true
sleep 2

export CUDA_VISIBLE_DEVICES="$ALL_GPUS"
export PYTHONBUFFERED=16
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}

echo "debug_solver_rollout: starting ray head num-gpus=$TOTAL_GPUS"
ray start --head --node-ip-address "$MASTER_ADDR" --port 6380 --num-gpus "$TOTAL_GPUS" --disable-usage-stats

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"${REPO_ROOT}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"SGLANG_VLM_CACHE_SIZE_MB\": \"${VLM_CACHE_SIZE_MB}\"
  }
}"

# --debug-rollout-only: no FSDP actor is created; all GPUs serve the rollout
# (parse_args promotes rollout_num_gpus = actor_num_gpus_per_node*nodes when
# --colocate is set, then flips colocate off). --save-debug-rollout-data dumps
# each rollout's samples (with rewards) to a .pt for inspection.
CKPT_ARGS=(
  --hf-checkpoint "$HF_CHECKPOINT"
)

ROLLOUT_ARGS=(
  --prompt-data "$SOLVER_PARQUET"
  --input-key messages
  --metadata-key metadata
  --multimodal-keys '{"image": "images"}'
  --apply-chat-template
  --rollout-shuffle
  --num-rollout "$NUM_ROLLOUT"
  --rollout-batch-size "$ROLLOUT_BATCH_SIZE"
  --n-samples-per-prompt "$N_SAMPLES_PER_PROMPT"
  --rollout-max-response-len "$ROLLOUT_MAX_RESPONSE_LEN"
  --rollout-temperature 1.0
  --global-batch-size $(( ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT ))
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

DEBUG_ARGS=(
  --debug-rollout-only
  --save-debug-rollout-data "$OUT_DIR/solver_rollout_{rollout_id}.pt"
)

ray job submit --address="http://127.0.0.1:8265" \
  --runtime-env-json="${RUNTIME_ENV_JSON}" \
  -- python3 "${SCRIPT_DIR}/../train_solver.py" \
  "${DEBUG_ARGS[@]}" \
  "${CKPT_ARGS[@]}" \
  "${ROLLOUT_ARGS[@]}" \
  "${OPTIMIZER_ARGS[@]}" \
  "${GRPO_ARGS[@]}" \
  "${SGLANG_ARGS[@]}" \
  "${FSDP_ARGS[@]}" \
  "${MISC_ARGS[@]}" \
  "${CUSTOM_ARGS[@]}"

echo "debug_solver_rollout: rollout done; stopping ray"
ray stop --force >/dev/null 2>&1 || true

echo
echo "debug_solver_rollout: dumps in $OUT_DIR/solver_rollout_*.pt"
echo "Inspect token-level tokens / loss_mask / log-probs / reward with:"
echo "  python $REPO_ROOT/tools/rollout_token_viewer.py $OUT_DIR/solver_rollout_0.pt --serve --port 9998"
