#!/usr/bin/env bash
# R-Zero Challenger phase: train the Challenger for M_STEPS while the *current*
# Solver (served from SOLVER_SERVE_HF) scores each MCQ over HTTP.
#
# This is a parameterized copy of challenger_rl/scripts/train_configurable.sh:
# the differences are (1) it serves a round-specific Solver HF via launch_serve.sh
# instead of the static config model, and (2) it wires --hf-checkpoint / --save /
# --save-interval / --num-rollout so each round trains exactly M_STEPS NEW steps
# (fresh --save dir => start_rollout_id=0) and saves one checkpoint at the end.
#
# Required env:
#   HF_CHECKPOINT    starting Challenger HF weights for this round.
#   SAVE_DIR         fresh FSDP --save dir for this round's Challenger checkpoint.
#   M_STEPS          Challenger training steps this round (--num-rollout).
#   SOLVER_SERVE_HF  HF dir for the Solver served as the reward server.
# Optional env (defaults below): SOLVER_NUM_GPUS, CHALLENGER_TYPE,
#   CHALLENGER_MAX_TURNS, REWARD_TYPE, PROMPT_DATA, SOLVER_*.

if [ -f .env ]; then source .env; fi
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../../../.." &>/dev/null && pwd)"
CHALLENGER_RL_DIR="${REPO_ROOT}/examples/visual_rzero/exps/challenger_rl"

HF_CHECKPOINT=${HF_CHECKPOINT:?set HF_CHECKPOINT (starting Challenger weights)}
SAVE_DIR=${SAVE_DIR:?set SAVE_DIR (fresh FSDP save dir for this round)}
M_STEPS=${M_STEPS:?set M_STEPS (Challenger steps this round)}
SOLVER_SERVE_HF=${SOLVER_SERVE_HF:?set SOLVER_SERVE_HF (Solver HF to serve)}

CHALLENGER_TYPE=${CHALLENGER_TYPE:-tool_zoom_in_sample}
CHALLENGER_MAX_TURNS=${CHALLENGER_MAX_TURNS:-6}
SOLVER_NUM_GPUS=${SOLVER_NUM_GPUS:-4}
REWARD_TYPE=${REWARD_TYPE:-uncertainty_margin}
MODEL_NAME=${MODEL_NAME:-Qwen3-VL-4B-Instruct}
MODEL_NAME_LOWER=$(echo "$MODEL_NAME" | tr '[:upper:]' '[:lower:]')
# Model families (per side). The trained Challenger's family is auto-detected
# from HF_CHECKPOINT's config.json inside the rollout when CHALLENGER_FAMILY is
# empty; the served Solver may be a different family, hence its own knob.
CHALLENGER_FAMILY=${CHALLENGER_FAMILY:-}
SOLVER_FAMILY=${SOLVER_FAMILY:-qwen3_vl}
SOLVER_SERVE_CONFIG=${SOLVER_SERVE_CONFIG:-$SCRIPT_DIR/../configs/serve_solver_qwen3_vl_4b.yaml}

PROMPT_DATA=${PROMPT_DATA:-${REPO_ROOT}/datasets/challenger_rl/${CHALLENGER_TYPE}.parquet}

SOLVER_PRIMARY_MODE=${SOLVER_PRIMARY_MODE:-direct}
SOLVER_MODE=${SOLVER_MODE:-both}
SOLVER_N_SAMPLES=${SOLVER_N_SAMPLES:-5}
SOLVER_API_URL=${SOLVER_API_URL:-http://127.0.0.1:30001/v1}
SOLVER_CONCURRENCY=${SOLVER_CONCURRENCY:-64}
SOLVER_MAX_TOOL_TURNS=${SOLVER_MAX_TOOL_TURNS:-5}

SOLVER_PIDFILE=${SOLVER_PIDFILE:-/tmp/rzero_solver.pid}
SOLVER_LOGFILE=${SOLVER_LOGFILE:-/tmp/rzero_solver.log}

# Rollout-engine memory fraction for the colocated Challenger training. 0.6
# fits a 4B challenger on 4 GPUs; a 7B challenger needs more training headroom
# (drop to ~0.5 AND give training more GPUs via SOLVER_NUM_GPUS=2).
SGLANG_MEM_FRACTION=${SGLANG_MEM_FRACTION:-0.6}

# Chunked fp32 log-prob/entropy (slime --logprob-chunk-size). 0 = legacy
# full-tensor path (bitwise-identical to the pre-flag behavior); >0 bounds the
# fp32 [T, vocab] materialization at the log-prob step to chunks of this many
# rows (~3.7x lower peak at 1024). See exps/TROUBLESHOOTING.md section 5.
LOGPROB_CHUNK_SIZE=${LOGPROB_CHUNK_SIZE:-0}

VLM_CACHE_SIZE_MB=${VLM_CACHE_SIZE_MB:-4096}

if [[ "$CHALLENGER_TYPE" == "naive" ]]; then
  IS_TOOL_CHALLENGER=0
  ROLLOUT_MAX_RESPONSE_LEN=${ROLLOUT_MAX_RESPONSE_LEN:-2048}
else
  IS_TOOL_CHALLENGER=1
  ROLLOUT_MAX_RESPONSE_LEN=${ROLLOUT_MAX_RESPONSE_LEN:-4096}
fi

TOTAL_GPUS=$(nvidia-smi -L | wc -l)
if (( SOLVER_NUM_GPUS >= TOTAL_GPUS )); then
  echo "train_challenger_phase: SOLVER_NUM_GPUS=$SOLVER_NUM_GPUS leaves no GPUs for the Challenger (TOTAL=$TOTAL_GPUS)" >&2
  exit 1
fi
CHALLENGER_NUM_GPUS=$((TOTAL_GPUS - SOLVER_NUM_GPUS))
CHALLENGER_GPUS=$(seq -s, 0 $((CHALLENGER_NUM_GPUS - 1)))
SOLVER_GPUS=$(seq -s, $((TOTAL_GPUS - 1)) -1 $((TOTAL_GPUS - SOLVER_NUM_GPUS)))

echo "train_challenger_phase: TYPE=$CHALLENGER_TYPE  TOTAL=$TOTAL_GPUS  CHALLENGER=$CHALLENGER_NUM_GPUS ($CHALLENGER_GPUS)  SOLVER=$SOLVER_NUM_GPUS ($SOLVER_GPUS)  M_STEPS=$M_STEPS"

# --- 1. Clean stale ray/sglang state BEFORE launching the Solver server ------
echo "train_challenger_phase: cleaning up stale ray state"
ray stop --force >/dev/null 2>&1 || true
# `pkill -9 sglang` matches by process *name* (comm), which only catches the
# `sglang::scheduler/server/...` WORKER subprocesses. The HTTP front-end that
# actually OWNS port 30001 is the launcher, whose comm is plain `python` (it was
# started as `python -m sglang.launch_server`), so it survives a name match and
# keeps the port bound. The next round's launch_serve then can't bind 30001
# ("address already in use"), its self-warmup POST blocks on the dead socket for
# the full 600s read-timeout, and sglang tears the new Solver down mid-rollout
# ("Initialization failed. warmup error"). Match the launcher by cmdline too.
pkill -9 sglang 2>/dev/null || true
pkill -9 -f "sglang.launch_server" 2>/dev/null || true
pkill -9 -f "ray::" 2>/dev/null || true
# Narrowed: match the slime python workers, NOT this bash launcher (whose
# absolute path contains 'slime-rzero', so a bare `pkill -f slime` self-kills
# when train_rzero.sh invokes this script by absolute path).
pkill -9 -f "python3.*slime" 2>/dev/null || true
sleep 2
# The OS releases a killed process's listening socket asynchronously; don't race
# the new launch against a still-bound 30001. Wait (briefly) for it to clear.
for _ in $(seq 1 30); do
  if ! { ss -ltn 2>/dev/null || netstat -ltn 2>/dev/null; } | grep -q ':30001 '; then
    break
  fi
  echo "train_challenger_phase: port 30001 still bound; waiting for it to free ..."
  sleep 1
done

# --- 2. Boot the Solver server (this round's Solver weights) ------------------
echo "train_challenger_phase: launching Solver ($SOLVER_GPUS, family=$SOLVER_FAMILY) serving $SOLVER_SERVE_HF"
bash "$SCRIPT_DIR/launch_serve.sh" "$SOLVER_GPUS" "$SOLVER_SERVE_HF" 30001 \
  "$SOLVER_SERVE_CONFIG" "$SOLVER_PIDFILE" "$SOLVER_LOGFILE"

echo "train_challenger_phase: waiting for Solver $SOLVER_API_URL/models ..."
# 600s: a 7B Solver at dp-size 4 takes well over 180s to load all replicas.
for i in $(seq 1 600); do
  if curl -sf "$SOLVER_API_URL/models" >/dev/null 2>&1; then
    echo "train_challenger_phase: Solver is up."; break
  fi
  if (( i == 600 )); then
    echo "train_challenger_phase: Solver did not come up; check $SOLVER_LOGFILE" >&2; exit 1
  fi
  sleep 1
done

# --- 3. Restrict the Challenger to the bottom GPUs ---------------------------
export CUDA_VISIBLE_DEVICES="$CHALLENGER_GPUS"
export PYTHONBUFFERED=16
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}

echo "train_challenger_phase: starting ray head num-gpus=$CHALLENGER_NUM_GPUS"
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
  --load "$SAVE_DIR"          # no-op on a fresh dir => start_rollout_id=0
  --save "$SAVE_DIR"
  --save-interval "$M_STEPS"
)

# Batch config. ROLLOUT_BATCH_SIZE distinct prompts per step => the round consumes
# ROLLOUT_BATCH_SIZE * M_STEPS distinct prompts total (train_rzero.sh sizes the
# per-round image slice from this). global-batch = batch * n_samples_per_prompt.
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-8}
N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT:-16}
GLOBAL_BATCH_SIZE=$(( ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT ))

ROLLOUT_ARGS=(
  --prompt-data "$PROMPT_DATA"
  --input-key messages
  --metadata-key metadata
  --multimodal-keys '{"image": "images"}'
  --apply-chat-template
  --rollout-shuffle
  --num-rollout "$M_STEPS"
  --rollout-batch-size "$ROLLOUT_BATCH_SIZE"
  --n-samples-per-prompt "$N_SAMPLES_PER_PROMPT"
  --rollout-max-response-len "$ROLLOUT_MAX_RESPONSE_LEN"
  --rollout-temperature 1.0
  --global-batch-size "$GLOBAL_BATCH_SIZE"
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
  --sglang-mem-fraction-static "$SGLANG_MEM_FRACTION"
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
  --actor-num-gpus-per-node ${CHALLENGER_NUM_GPUS}
  --colocate
)

CUSTOM_ARGS=(
  --custom-rm-path examples.visual_rzero.exps.challenger_rl.reward.custom_rm
  --custom-rollout-log-function-path examples.visual_rzero.exps.challenger_rl.metrics.log_rollout_metrics
  --reward-type "$REWARD_TYPE"
  --solver-primary-mode "$SOLVER_PRIMARY_MODE"
  --solver-n-samples "$SOLVER_N_SAMPLES"
  --solver-concurrency "$SOLVER_CONCURRENCY"
  --solver-api-url "$SOLVER_API_URL"
  --solver-max-tool-turns "$SOLVER_MAX_TOOL_TURNS"
  --solver-model-family "$SOLVER_FAMILY"
  --challenger-type "$CHALLENGER_TYPE"
)
# Challenger policy family: pass explicitly when set; else the rollout
# auto-detects it from --hf-checkpoint's config.json.
if [ -n "$CHALLENGER_FAMILY" ]; then CUSTOM_ARGS+=(--model-family "$CHALLENGER_FAMILY"); fi

if [[ "$IS_TOOL_CHALLENGER" == "1" ]]; then
  CUSTOM_ARGS+=(
    --custom-generate-function-path examples.visual_rzero.exps.challenger_rl.rollout.generate
    --challenger-max-turns "$CHALLENGER_MAX_TURNS"
  )
fi

if [ -n "${SOLVER_MODE:-}" ]; then CUSTOM_ARGS+=(--solver-mode "$SOLVER_MODE"); fi
if [ -n "${SOLVER_N_TOOL:-}" ]; then CUSTOM_ARGS+=(--solver-n-tool "$SOLVER_N_TOOL"); fi
if [ -n "${SOLVER_N_DIRECT:-}" ]; then CUSTOM_ARGS+=(--solver-n-direct "$SOLVER_N_DIRECT"); fi

if [ -n "${WANDB_API_KEY:-}" ]; then
   WANDB_ARGS=(
      --use-wandb
      --wandb-project visual-thinking-rzero
      --wandb-group rzero-challenger-${MODEL_NAME_LOWER}-${CHALLENGER_TYPE}-reward${REWARD_TYPE}
      --wandb-key ${WANDB_API_KEY}
   )
else
   WANDB_ARGS=()
fi

ray job submit --address="http://127.0.0.1:8265" \
  --runtime-env-json="${RUNTIME_ENV_JSON}" \
  -- python3 "${CHALLENGER_RL_DIR}/train_challenger.py" \
  "${CKPT_ARGS[@]}" \
  "${ROLLOUT_ARGS[@]}" \
  "${OPTIMIZER_ARGS[@]}" \
  "${GRPO_ARGS[@]}" \
  "${SGLANG_ARGS[@]}" \
  "${FSDP_ARGS[@]}" \
  "${MISC_ARGS[@]}" \
  "${CUSTOM_ARGS[@]}" \
  "${WANDB_ARGS[@]}"

# --- 5. Tear down ray + the Solver server so GPUs free for conversion --------
echo "train_challenger_phase: training done; stopping ray + Solver server"
ray stop --force >/dev/null 2>&1 || true
bash "$SCRIPT_DIR/stop_serve.sh" "$SOLVER_PIDFILE" || true
