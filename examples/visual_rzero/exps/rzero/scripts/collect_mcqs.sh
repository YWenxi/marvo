#!/usr/bin/env bash
# R-Zero collection pass: serve the freshly-trained Challenger HF and the current
# Solver HF, then run collect_mcqs.py to generate MCQs, difficulty-filter them
# against the Solver, and write the Solver-training parquet.
#
# Required env:
#   CHALLENGER_HF   HF dir for the Challenger (this round's export) to serve.
#   SOLVER_HF       HF dir for the current Solver to serve (difficulty filter).
#   SOLVER_PARQUET  output parquet path.
#   IMAGES_JSONL    image pool.
# Optional env: IMAGE_ROOT, CHALLENGER_TYPE, CHALLENGER_MAX_TURNS, FILTER_K,
#   DIFF_LOW, DIFF_HIGH, COLLECT_SOLVER_GPUS, COLLECT_CHALLENGER_GPUS, LIMIT,
#   MAX_MCQS, MIN_OUTPUT_ROWS, CONCURRENCY, SS_MODE, SS_TOP_N, SAMPLE_K, TWO_PASS.
#   Monitoring: METRICS_OUTPUT (per-round difficulty metrics JSON), PROBE_OUTPUT
#   + PROBE_COUNT (fixed-image probe JSONL over the first PROBE_COUNT images),
#   PROBE_IMAGES_JSONL (fixed probe pool; defaults to IMAGES_JSONL).

if [ -f .env ]; then source .env; fi
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../../../.." &>/dev/null && pwd)"

CHALLENGER_HF=${CHALLENGER_HF:?set CHALLENGER_HF}
SOLVER_HF=${SOLVER_HF:?set SOLVER_HF}
SOLVER_PARQUET=${SOLVER_PARQUET:?set SOLVER_PARQUET}
IMAGES_JSONL=${IMAGES_JSONL:?set IMAGES_JSONL}

IMAGE_ROOT=${IMAGE_ROOT:-}
# Per-side model families + serve configs (challenger and solver may differ).
CHALLENGER_FAMILY=${CHALLENGER_FAMILY:-qwen3_vl}
SOLVER_FAMILY=${SOLVER_FAMILY:-qwen3_vl}
CHAL_SERVE_CONFIG=${CHAL_SERVE_CONFIG:-}
SOLV_SERVE_CONFIG=${SOLV_SERVE_CONFIG:-}
CHALLENGER_TYPE=${CHALLENGER_TYPE:-tool_zoom_in_sample}
CHALLENGER_MAX_TURNS=${CHALLENGER_MAX_TURNS:-6}
FILTER_K=${FILTER_K:-8}
DIFF_LOW=${DIFF_LOW:-0.25}
DIFF_HIGH=${DIFF_HIGH:-0.75}
CONCURRENCY=${CONCURRENCY:-8}
MIN_OUTPUT_ROWS=${MIN_OUTPUT_ROWS:-1}
SS_MODE=${SS_MODE:-fast}
SS_TOP_N=${SS_TOP_N:-128}
SAMPLE_K=${SAMPLE_K:-2}
MCQS_PER_IMAGE=${MCQS_PER_IMAGE:-1}
TWO_PASS=${TWO_PASS:-0}

CHAL_PORT=30002
SOLV_PORT=30001
CHAL_API="http://127.0.0.1:${CHAL_PORT}/v1"
SOLV_API="http://127.0.0.1:${SOLV_PORT}/v1"
CHAL_PID=/tmp/rzero_collect_challenger.pid; CHAL_LOG=/tmp/rzero_collect_challenger.log
SOLV_PID=/tmp/rzero_collect_solver.pid;     SOLV_LOG=/tmp/rzero_collect_solver.log

TOTAL_GPUS=$(nvidia-smi -L | wc -l)
COLLECT_SOLVER_GPUS=${COLLECT_SOLVER_GPUS:-$(( (TOTAL_GPUS + 1) / 2 ))}
COLLECT_CHALLENGER_GPUS=${COLLECT_CHALLENGER_GPUS:-$(( TOTAL_GPUS / 2 ))}

CONFIG_DIR="$SCRIPT_DIR/../configs"
CHAL_SERVE_CONFIG=${CHAL_SERVE_CONFIG:-$CONFIG_DIR/serve_challenger_qwen3_vl_4b.yaml}
SOLV_SERVE_CONFIG=${SOLV_SERVE_CONFIG:-$CONFIG_DIR/serve_solver_qwen3_vl_4b.yaml}

build_collect_args() {
  COLLECT_ARGS=(
    --images-jsonl "$IMAGES_JSONL"
    --output "$SOLVER_PARQUET"
    --challenger-type "$CHALLENGER_TYPE"
    --challenger-family "$CHALLENGER_FAMILY"
    --solver-family "$SOLVER_FAMILY"
    --challenger-api-url "$CHAL_API"
    --solver-api-url "$SOLV_API"
    --challenger-max-turns "$CHALLENGER_MAX_TURNS"
    --filter-k "$FILTER_K"
    --difficulty-low "$DIFF_LOW"
    --difficulty-high "$DIFF_HIGH"
    --concurrency "$CONCURRENCY"
    --min-output-rows "$MIN_OUTPUT_ROWS"
    --ss-mode "$SS_MODE"
    --ss-top-n "$SS_TOP_N"
    --sample-k "$SAMPLE_K"
    --mcqs-per-image "$MCQS_PER_IMAGE"
  )
  [ -n "$IMAGE_ROOT" ] && COLLECT_ARGS+=(--image-root "$IMAGE_ROOT")
  [ -n "${LIMIT:-}" ] && COLLECT_ARGS+=(--limit "$LIMIT")
  [ -n "${MAX_MCQS:-}" ] && COLLECT_ARGS+=(--max-mcqs "$MAX_MCQS")
  # Optional monitoring outputs (see train_rzero.sh): per-round difficulty
  # metrics JSON and a fixed-image probe (first PROBE_COUNT images of the pool).
  [ -n "${METRICS_OUTPUT:-}" ] && COLLECT_ARGS+=(--metrics-output "$METRICS_OUTPUT")
  if [ -n "${PROBE_OUTPUT:-}" ] && [ "${PROBE_COUNT:-0}" -gt 0 ]; then
    # Probe a FIXED image set (default the collection pool) so its first PROBE_COUNT
    # images stay constant across rounds even when collection scans a per-round slice.
    COLLECT_ARGS+=(--probe-output "$PROBE_OUTPUT" \
                   --probe-images-jsonl "${PROBE_IMAGES_JSONL:-$IMAGES_JSONL}" \
                   --probe-limit "$PROBE_COUNT")
  fi
  # Explicit success: the trailing `[ -n ... ] && ...` returns non-zero when its
  # optional var is unset, which under `set -e` would silently kill the script at
  # the `build_collect_args` call (e.g. when neither LIMIT nor MAX_MCQS is set,
  # as in the real train_rzero.sh collect step).
  # Solver training mode: controls prompt regime of output parquet rows.
  [ -n "${SOLVER_TRAIN_MODE:-}" ] && COLLECT_ARGS+=(--solver-train-mode "$SOLVER_TRAIN_MODE")
  [ -n "${SOLVER_TRAIN_DIRECT_RATIO:-}" ] && COLLECT_ARGS+=(--solver-train-direct-ratio "$SOLVER_TRAIN_DIRECT_RATIO")
  return 0
}

wait_for() {  # url
  for i in $(seq 1 600); do
    curl -sf "$1/models" >/dev/null 2>&1 && return 0
    sleep 1
  done
  echo "collect_mcqs: server $1 did not come up" >&2; return 1
}

echo "collect_mcqs: cleaning stale sglang/ray"
ray stop --force >/dev/null 2>&1 || true
pkill -9 sglang 2>/dev/null || true
# The name match above only catches the sglang WORKER subprocesses; the HTTP
# front-end that owns the port survives (its comm is plain `python`) and a
# leftover from a previous stage then answers our readiness probe while the
# real server dies on "address already in use". Match the launcher by cmdline
# too (same fix as train_challenger_phase.sh).
pkill -9 -f "sglang.launch_server" 2>/dev/null || true
sleep 2

build_collect_args

if [[ "$TWO_PASS" == "1" ]]; then
  echo "collect_mcqs: TWO_PASS mode is a manual fallback for scarce GPUs."
  echo "collect_mcqs: it requires running collect_mcqs.py twice with a cached raw-MCQ jsonl;"
  echo "collect_mcqs: not implemented as automatic. Use simultaneous mode (default) or reduce dp-size." >&2
  exit 2
fi

# Simultaneous: Solver on the low GPUs, Challenger on the high GPUs (disjoint).
if (( COLLECT_SOLVER_GPUS + COLLECT_CHALLENGER_GPUS > TOTAL_GPUS )); then
  echo "collect_mcqs: COLLECT_SOLVER_GPUS($COLLECT_SOLVER_GPUS)+COLLECT_CHALLENGER_GPUS($COLLECT_CHALLENGER_GPUS) > TOTAL($TOTAL_GPUS)" >&2
  exit 1
fi
SOLVER_GPU_LIST=$(seq -s, 0 $((COLLECT_SOLVER_GPUS - 1)))
CHAL_GPU_LIST=$(seq -s, $((TOTAL_GPUS - 1)) -1 $((TOTAL_GPUS - COLLECT_CHALLENGER_GPUS)))

cleanup() {
  bash "$SCRIPT_DIR/stop_serve.sh" "$CHAL_PID" || true
  bash "$SCRIPT_DIR/stop_serve.sh" "$SOLV_PID" || true
}
trap cleanup EXIT

echo "collect_mcqs: serving Solver ($SOLVER_FAMILY) on [$SOLVER_GPU_LIST]:$SOLV_PORT and Challenger ($CHALLENGER_FAMILY) on [$CHAL_GPU_LIST]:$CHAL_PORT"
bash "$SCRIPT_DIR/launch_serve.sh" "$SOLVER_GPU_LIST" "$SOLVER_HF" "$SOLV_PORT" \
  "$SOLV_SERVE_CONFIG" "$SOLV_PID" "$SOLV_LOG"
bash "$SCRIPT_DIR/launch_serve.sh" "$CHAL_GPU_LIST" "$CHALLENGER_HF" "$CHAL_PORT" \
  "$CHAL_SERVE_CONFIG" "$CHAL_PID" "$CHAL_LOG"

wait_for "$SOLV_API"
wait_for "$CHAL_API"

echo "collect_mcqs: running collector -> $SOLVER_PARQUET"
PYTHONPATH="$REPO_ROOT" python -m examples.visual_rzero.exps.rzero.collect_mcqs "${COLLECT_ARGS[@]}"

echo "collect_mcqs: done."
# trap cleanup stops both servers on exit.
