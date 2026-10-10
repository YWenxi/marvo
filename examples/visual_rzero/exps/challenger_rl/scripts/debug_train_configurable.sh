#!/usr/bin/env bash
# Configurable-Challenger RL training launcher.
#
# Superset of train_naive.sh: one script trains any registered Challenger
# variant, selected with CHALLENGER_TYPE. The naive variant uses slime's default
# single-turn rollout; the tool_zoom_in* variants are multi-turn -- the policy
# runs the image_zoom_in_tool loop itself via the dedicated rollout
# (examples.visual_rzero.exps.challenger_rl.rollout.generate), feeding cropped
# regions back across turns. Either way a standalone Solver sglang server scores
# each generated MCQ over HTTP (examples...challenger_rl.reward.custom_rm).
#
# Environment knobs (in addition to train_naive.sh's):
#   CHALLENGER_TYPE      naive | tool_zoom_in | tool_zoom_in_sample |
#                        tool_zoom_in_free. Default: tool_zoom_in_free.
#   CHALLENGER_MAX_TURNS max image_zoom_in_tool turns (tool variants only).
#                        Default: 8.
#   PROMPT_DATA          parquet built by data_prep.py *with a matching
#                        --challenger-type*. Default:
#                        datasets/challenger_rl/${CHALLENGER_TYPE}.parquet
#
# Build the data first, e.g.:
#   python examples/visual_rzero/exps/challenger_rl/data_prep.py \
#       --input <images.jsonl> --image-root <root> \
#       --challenger-type "$CHALLENGER_TYPE" \
#       --output datasets/challenger_rl/${CHALLENGER_TYPE}.parquet
# (tool_zoom_in / tool_zoom_in_sample also run selective-search there.)
#
# See train_naive.sh for the shared knobs (SOLVER_*, REWARD_TYPE, MODEL_NAME,
# SKIP_SOLVER, ...). Single-node only.

# get environment variables from .env file if it exists
if [ -f .env ]; then
  source .env
fi

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../../../.." &>/dev/null && pwd)"

CHALLENGER_TYPE=${CHALLENGER_TYPE:-tool_zoom_in_sample}
CHALLENGER_MAX_TURNS=${CHALLENGER_MAX_TURNS:-6}

SOLVER_NUM_GPUS=${SOLVER_NUM_GPUS:-4}
REWARD_TYPE=${REWARD_TYPE:-uncertainty_margin}

PROMPT_DATA=${PROMPT_DATA:-datasets/challenger_rl/${CHALLENGER_TYPE}.parquet}
MODEL_NAME=${MODEL_NAME:-Qwen3-VL-4B-Instruct}
MODEL_NAME_LOWER=$(echo "$MODEL_NAME" | tr '[:upper:]' '[:lower:]')
# Trained Challenger weights (family auto-detected from its config.json).
HF_CHECKPOINT=${HF_CHECKPOINT:-/root/slime-rzero/pretrained_models/${MODEL_NAME}}
# Served reward Solver: may be a DIFFERENT model/family than the Challenger.
SOLVER_SERVE_HF=${SOLVER_SERVE_HF:-}                # empty => serve config's model-path
SOLVER_SERVE_CONFIG=${SOLVER_SERVE_CONFIG:-$SCRIPT_DIR/../configs/serve_solver_qwen3_vl_4b.yaml}
SOLVER_FAMILY=${SOLVER_FAMILY:-qwen3_vl}
CHALLENGER_FAMILY=${CHALLENGER_FAMILY:-}            # empty => auto-detect

SKIP_SOLVER=${SKIP_SOLVER:-0}
SOLVER_PRIMARY_MODE=${SOLVER_PRIMARY_MODE:-direct}
SOLVER_MODE=${SOLVER_MODE:-both}
SOLVER_N_SAMPLES=${SOLVER_N_SAMPLES:-5}
SOLVER_API_URL=${SOLVER_API_URL:-http://127.0.0.1:30001/v1}
SOLVER_CONCURRENCY=${SOLVER_CONCURRENCY:-64}
SOLVER_MAX_TOOL_TURNS=${SOLVER_MAX_TOOL_TURNS:-5}

# Vision-encoder embedding cache (MB) for the rollout engine. slime trains the
# full VLM (vision tower included), so a cached embedding would go stale across
# weight syncs -- default 0 (disabled) for correctness, which also silences
# sglang's "Multimodal embedding cache is full" warning (sglang default is 100,
# which thrashes on large images). If your vision tower is frozen, set e.g. 8192
# to reuse one image prefill across the n_samples generations.
VLM_CACHE_SIZE_MB=${VLM_CACHE_SIZE_MB:-0}

# Multi-turn tool challengers accumulate the original image + several crops +
# reasoning across turns, so they need a larger response budget than one-shot
# naive. rollout.py spends this budget on BOTH generated tokens and the injected
# crop (tool-response) tokens, bounding the whole transcript.
#
# We deliberately do NOT set --rollout-max-context-len here: on a VLM run it
# makes slime derive rollout_max_prompt_len, which trips a broken length-filter
# path (slime/utils/data.py::filter_long_prompt feeds the templated *string* to
# process_vision_info, which expects a message list). The response budget below
# is what caps the multi-turn transcript instead.
if [[ "$CHALLENGER_TYPE" == "naive" ]]; then
  IS_TOOL_CHALLENGER=0
  ROLLOUT_MAX_RESPONSE_LEN=${ROLLOUT_MAX_RESPONSE_LEN:-2048}
else
  IS_TOOL_CHALLENGER=1
  # Caps the whole multi-turn transcript that enters each *training* sequence.
  # Each backward processes a single packed sequence (micro_batch_size=1, so
  # num_packs == local_batch_size => 1 sample/pack), so the per-GPU training
  # token footprint is bounded by this single-sequence length, not by batch
  # packing. In the colocated run this is the lever that prevents the
  # single-sequence backward OOM (residual SGLang memory leaves little headroom).
  # NOTE: slime's --rollout-sample-filter-path only zeros loss_mask; the long
  # sequence is still forwarded/backwarded, so filtering does NOT save memory.
  ROLLOUT_MAX_RESPONSE_LEN=${ROLLOUT_MAX_RESPONSE_LEN:-4096}
fi

TOTAL_GPUS=$(nvidia-smi -L | wc -l)
if (( SOLVER_NUM_GPUS >= TOTAL_GPUS )); then
  echo "train_configurable: SOLVER_NUM_GPUS=$SOLVER_NUM_GPUS leaves no GPUs for the Challenger (TOTAL=$TOTAL_GPUS)" >&2
  exit 1
fi
CHALLENGER_NUM_GPUS=$((TOTAL_GPUS - SOLVER_NUM_GPUS))
# Bottom GPUs for the Challenger (0..N-S-1); Solver takes the top ones.
CHALLENGER_GPUS=$(seq -s, 0 $((CHALLENGER_NUM_GPUS - 1)))

echo "train_configurable: CHALLENGER_TYPE=$CHALLENGER_TYPE  TOTAL=$TOTAL_GPUS  CHALLENGER=$CHALLENGER_NUM_GPUS ($CHALLENGER_GPUS)  SOLVER=$SOLVER_NUM_GPUS"

# --- 1. Clean up any stale slime/ray state (BEFORE launching Solver) --------
# Must happen before the Solver launch: `pkill -f "slime"` would otherwise
# match the brand-new Solver process whose argv contains the slime repo path.
echo "train_configurable: cleaning up stale ray state"
ray stop --force >/dev/null 2>&1 || true
pkill -9 sglang 2>/dev/null || true
# Also kill the launcher that owns the port (name match only catches workers;
# same stale-server failure mode as train_challenger_phase.sh).
pkill -9 -f "sglang.launch_server" 2>/dev/null || true
pkill -9 -f "ray::" 2>/dev/null || true
# Narrowed: match the slime python workers, NOT bash launchers/wrappers whose
# argv contains an absolute 'slime-rzero' path (a bare `pkill -f slime` kills
# the calling harness while this script survives -- see train_challenger_phase.sh).
pkill -9 -f "python3.*slime" 2>/dev/null || true
sleep 2

# --- 2. Boot the Solver ------------------------------------------------------
if [[ "$SKIP_SOLVER" != "1" ]]; then
  echo "train_configurable: launching Solver ($SOLVER_NUM_GPUS GPUs from the high end, family=$SOLVER_FAMILY)"
  bash "$SCRIPT_DIR/launch_solver.sh" "$SOLVER_NUM_GPUS" "$SOLVER_SERVE_CONFIG" "$SOLVER_SERVE_HF"

  echo "train_configurable: waiting for Solver $SOLVER_API_URL/models ..."
  # 600s: a 7B model at dp-size 4 takes well over 120s to load all replicas.
  for i in $(seq 1 600); do
    if curl -sf "$SOLVER_API_URL/models" >/dev/null 2>&1; then
      echo "train_configurable: Solver is up."
      break
    fi
    if (( i == 600 )); then
      echo "train_configurable: Solver did not come up within 600s; check /tmp/visual_rzero_solver.log" >&2
      exit 1
    fi
    sleep 1
  done
fi

# --- 3. Restrict the Challenger to the bottom GPUs ---------------------------
export CUDA_VISIBLE_DEVICES="$CHALLENGER_GPUS"
export PYTHONBUFFERED=16
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}

echo "train_configurable: starting ray head with num-gpus=$CHALLENGER_NUM_GPUS  (CUDA_VISIBLE_DEVICES=$CHALLENGER_GPUS)"
ray start --head --node-ip-address "$MASTER_ADDR" --port 6380 --num-gpus "$CHALLENGER_NUM_GPUS" --disable-usage-stats

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"${REPO_ROOT}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"SGLANG_VLM_CACHE_SIZE_MB\": \"${VLM_CACHE_SIZE_MB}\"
  }
}"

# --- 4. Slime training args --------------------------------------------------
CKPT_ARGS=(
  --hf-checkpoint "$HF_CHECKPOINT"
)

ROLLOUT_ARGS=(
  --prompt-data "$PROMPT_DATA"
  --input-key messages
  --metadata-key metadata
  --multimodal-keys '{"image": "images"}'
  --apply-chat-template
  --rollout-shuffle
  --num-rollout 2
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
  # See train_naive.sh: spread the rollout-batch-size * n-samples generations
  # across rollout GPUs while keeping per-prompt image-prefill cache reuse.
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
  --solver-model-family "$SOLVER_FAMILY"
  --challenger-type "$CHALLENGER_TYPE"
)
if [ -n "$CHALLENGER_FAMILY" ]; then
  CUSTOM_ARGS+=(--model-family "$CHALLENGER_FAMILY")
fi

# Tool variants need the dedicated multi-turn rollout; naive uses slime's
# default single-turn generate.
if [[ "$IS_TOOL_CHALLENGER" == "1" ]]; then
  CUSTOM_ARGS+=(
    --custom-generate-function-path examples.visual_rzero.exps.challenger_rl.rollout.generate
    --challenger-max-turns "$CHALLENGER_MAX_TURNS"
  )
fi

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
if [ -n "${WANDB_API_KEY:-}" ]; then
   WANDB_ARGS=(
      --use-wandb
      --wandb-project visual-thinking-rzero
      --wandb-group debug-challenger-${MODEL_NAME_LOWER}-${CHALLENGER_TYPE}-reward${REWARD_TYPE}-solver${SOLVER_MODE:-${SOLVER_PRIMARY_MODE}}
      --wandb-key ${WANDB_API_KEY}
   )
else
   WANDB_ARGS=()
fi

# Dump dir: honor OUT_DIR so per-combo debug runs (debug_pipeline.sh) don't
# collide in the shared default dir.
DEBUG_DUMP_DIR=${OUT_DIR:-/root/slime-rzero/debug_results}
mkdir -p "$DEBUG_DUMP_DIR"

# Default (rollout-only): generate + reward + dump, no optimizer step.
# DEBUG_LOAD_ROLLOUT_DATA=<dump-with-{rollout_id}> flips the script into the
# complementary mode: load that dump and run the TRAINING step on it (slime's
# --load-debug-rollout-data implies debug_train_only; no sglang engines). This
# gives a deterministic-data A/B harness for training-side changes (e.g.
# --logprob-chunk-size): same rollout samples in, compare train metrics out.
DEBUG_MODE_ARGS=(
  --debug-rollout-only
  --save-debug-rollout-data "${DEBUG_DUMP_DIR}/challenger_${CHALLENGER_TYPE}_data_{rollout_id}.pt"
)
if [ -n "${DEBUG_LOAD_ROLLOUT_DATA:-}" ]; then
  DEBUG_MODE_ARGS=(--load-debug-rollout-data "$DEBUG_LOAD_ROLLOUT_DATA")
fi
# LOGPROB_CHUNK_SIZE>0 enables the chunked fp32 log-prob/entropy path.
if [ -n "${LOGPROB_CHUNK_SIZE:-}" ]; then
  DEBUG_MODE_ARGS+=(--logprob-chunk-size "$LOGPROB_CHUNK_SIZE")
fi

ray job submit --address="http://127.0.0.1:8265" \
  --runtime-env-json="${RUNTIME_ENV_JSON}" \
  -- python3 "${SCRIPT_DIR}/../train_challenger.py" \
  "${DEBUG_MODE_ARGS[@]}" \
  "${CKPT_ARGS[@]}" \
  "${ROLLOUT_ARGS[@]}" \
  "${OPTIMIZER_ARGS[@]}" \
  "${GRPO_ARGS[@]}" \
  "${SGLANG_ARGS[@]}" \
  "${FSDP_ARGS[@]}" \
  "${MISC_ARGS[@]}" \
  "${CUSTOM_ARGS[@]}" \
  "${WANDB_ARGS[@]}"
