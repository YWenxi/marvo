#!/usr/bin/env bash
# Launch an sglang server for a given model on a given set of GPUs.
#
# Generalizes challenger_rl/scripts/launch_solver.sh so the R-Zero loop can serve
# arbitrary round checkpoints, and so the collection pass can run the Challenger
# and Solver servers simultaneously on disjoint GPU halves (distinct ports + PID
# files).
#
# Usage:
#   launch_serve.sh GPU_LIST MODEL_PATH PORT CONFIG_YAML PIDFILE LOGFILE
#
#   GPU_LIST     comma-separated CUDA_VISIBLE_DEVICES, e.g. "4,5,6,7". dp-size is
#                inferred from its length.
#   MODEL_PATH   HF model dir to serve (overrides the config's model-path).
#   PORT         server port (overrides the config's port).
#   CONFIG_YAML  sglang server config (model-path/port/host are stripped + reset).
#   PIDFILE      where to write the server PID.
#   LOGFILE      where to redirect server stdout/stderr.

set -euo pipefail

GPU_LIST=${1:?usage: launch_serve.sh GPU_LIST MODEL_PATH PORT CONFIG_YAML PIDFILE LOGFILE}
MODEL_PATH=${2:?missing MODEL_PATH}
PORT=${3:?missing PORT}
CONFIG_YAML=${4:?missing CONFIG_YAML}
PIDFILE=${5:?missing PIDFILE}
LOGFILE=${6:?missing LOGFILE}

NUM_GPUS=$(awk -F',' '{print NF}' <<< "$GPU_LIST")

# Flatten the YAML into flags, dropping the keys we set explicitly below.
SERVER_FLAGS=$(python3 -c "
import yaml
with open('$CONFIG_YAML') as f:
    d = yaml.safe_load(f)
for k in ('model-path', 'port', 'host'):
    d.pop(k, None)
print(' '.join(f'--{k} {v}' for k, v in d.items()))
")

echo "launch_serve: GPUS=$GPU_LIST  PORT=$PORT  dp=$NUM_GPUS  MODEL=$MODEL_PATH"
echo "launch_serve: flags: $SERVER_FLAGS"

# Launch sglang DIRECTLY (single HTTP front-end + built-in data parallelism), NOT
# via `sglang_router.launch_server`. The sglang_router>=0.3.0 combined launcher
# spawns a Rust gateway whose worker auto-detection (detect_connection_mode)
# health-checks each replica over HTTP+gRPC and gets 502/h2 errors, so it never
# registers the (healthy) workers and /v1/models stays 503. `sglang.launch_server`
# is the same entrypoint slime's own rollout uses (sglang_engine.py), so it works
# on this version. Trade-off: built-in --dp-size is round-robin, so we lose the
# router's cache-aware image-prefill reuse across an MCQ's n_samples solves.
#
# --host 127.0.0.1 (NOT 0.0.0.0): single-node loopback-only serving, and it also
# dodges a self-kill bug under an HTTP proxy. sglang's background warmup thread
# polls server_args.url() (== --host) for /model_info; if HTTP_PROXY is set and the
# host isn't in NO_PROXY, requests routes that poll through the proxy, which 502s on
# a loopback addr. After 120 failed polls (~9 min) warmup calls kill_process_tree()
# and drops the live server mid-rollout. 0.0.0.0 is NOT covered by the usual
# NO_PROXY=localhost,127.0.0.1; 127.0.0.1 is, so the poll bypasses the proxy.
# Fail fast if something already answers on this port: the caller's readiness
# probe cannot tell a stale server from ours, so a leftover would silently
# serve all our traffic while our own launch dies on "address already in use".
if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
  echo "launch_serve: port $PORT is already serving /v1/models -- a stale" >&2
  echo "launch_serve: server survived cleanup. Kill it first (pkill -9 -f sglang.launch_server)." >&2
  exit 1
fi

CUDA_VISIBLE_DEVICES="$GPU_LIST" nohup \
  python -m sglang.launch_server \
    $SERVER_FLAGS \
    --model-path "$MODEL_PATH" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --dp-size "$NUM_GPUS" \
  > "$LOGFILE" 2>&1 &

echo $! > "$PIDFILE"
echo "launch_serve: pid=$(cat "$PIDFILE")  log=$LOGFILE"
echo "launch_serve: wait for '/v1/models' on port $PORT before using it."
