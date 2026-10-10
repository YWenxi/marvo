#!/usr/bin/env bash
# Launch the standalone Solver sglang server.
#
# Usage:
#   bash launch_solver.sh [NUM_GPUS] [CONFIG_YAML] [MODEL_PATH]
#
# - NUM_GPUS: how many GPUs the Solver should occupy. They are taken from the
#   high end of the visible device list (the user asked for "GPUs from 7,
#   6, ..."). Default: 1.
# - CONFIG_YAML: sglang server config. Default: the qwen3-vl-4b config
#   shipped under configs/.
# - MODEL_PATH: optional HF dir; overrides the config's model-path (lets the
#   same serving knobs serve a different checkpoint, e.g. a Qwen2.5-VL Solver).
#
# Writes the server PID to /tmp/visual_rzero_solver.pid; tail
# /tmp/visual_rzero_solver.log to watch startup.

set -euo pipefail

NUM_GPUS=${1:-1}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_YAML=${2:-"$SCRIPT_DIR/../configs/serve_solver_qwen3_vl_4b.yaml"}
MODEL_PATH=${3:-}

# Vision-encoder embedding cache. The Solver's weights are static, so caching
# vision-encoder outputs is safe and lets the n_samples solves of one MCQ reuse
# a single image prefill. Default 8192 MB so a full high-res image embedding
# fits (sglang's default is 100 MB, which thrashes on large V*Bench images and
# logs "Multimodal embedding cache is full"). Set 0 to disable.

# SOLVER_VLM_CACHE_SIZE_MB=${SOLVER_VLM_CACHE_SIZE_MB:-8192}

TOTAL_GPUS=$(nvidia-smi -L | wc -l)
if (( NUM_GPUS < 1 || NUM_GPUS > TOTAL_GPUS )); then
  echo "launch_solver: NUM_GPUS=$NUM_GPUS out of range (visible GPUs=$TOTAL_GPUS)" >&2
  exit 1
fi

# Take GPUs from the high end: e.g. NUM_GPUS=2 on an 8-GPU box -> "7,6".
SOLVER_GPUS=$(seq -s, $((TOTAL_GPUS - 1)) -1 $((TOTAL_GPUS - NUM_GPUS)))

LOG=/tmp/visual_rzero_solver.log
PIDFILE=/tmp/visual_rzero_solver.pid

echo "launch_solver: NUM_GPUS=$NUM_GPUS  CUDA_VISIBLE_DEVICES=$SOLVER_GPUS  config=$CONFIG_YAML"

# We launch sglang DIRECTLY (single HTTP front-end + built-in --dp-size data
# parallelism), NOT via `sglang_router.launch_server`. The sglang_router>=0.3.0
# combined launcher spawns a Rust gateway whose worker auto-detection
# (detect_connection_mode) health-checks each replica over HTTP+gRPC and gets
# 502/h2 errors, so it never registers the (healthy) workers and /v1/models
# stays 503. `sglang.launch_server` is the same entrypoint slime's own rollout
# uses (sglang_engine.py), so it works on this version.
#   Trade-off: built-in --dp-size is plain round-robin, so we lose the router's
#   cache-aware routing (which used to pin an MCQ's n_samples solves to one
#   worker to reuse the expensive VLM image prefill from radix cache).
#
# We flatten the YAML into explicit flags here (keeps the config the single
# source of truth).
SERVER_FLAGS=$(python3 -c "
import yaml
with open('$CONFIG_YAML') as f:
    d = yaml.safe_load(f)
override = '$MODEL_PATH'
if override:
    d['model-path'] = override
print(' '.join(f'--{k} {v}' for k, v in d.items()))
")
echo "launch_solver: server flags: $SERVER_FLAGS --dp-size $NUM_GPUS"

# Fail fast if something already answers on this port: the caller's readiness
# probe cannot tell a stale server from ours, so a leftover would silently
# serve all our traffic while our own launch dies on "address already in use".
PORT=$(python3 -c "
import yaml
print(yaml.safe_load(open('$CONFIG_YAML')).get('port', 30001))
")
if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
  echo "launch_solver: port $PORT is already serving /v1/models -- a stale" >&2
  echo "launch_solver: server survived cleanup. Kill it first (pkill -9 -f sglang.launch_server)." >&2
  exit 1
fi

CUDA_VISIBLE_DEVICES="$SOLVER_GPUS" nohup \
  python -m sglang.launch_server \
    $SERVER_FLAGS \
    --dp-size "$NUM_GPUS" \
  > "$LOG" 2>&1 &

echo $! > "$PIDFILE"
echo "launch_solver: pid=$(cat "$PIDFILE")  log=$LOG"
echo "launch_solver: wait for '/v1/models' on port 30001 to come up before training."
