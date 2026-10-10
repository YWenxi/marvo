#!/usr/bin/env bash
# Evaluate a Solver checkpoint on a fixed external benchmark (V*-schema JSONL),
# to track whether the Solver is actually improving across R-Zero rounds.
#
# Serves the given Solver HF, runs the Solver n_samples x per question in BOTH
# tool and direct modes (reusing challenger_explore/eval_solver.py), scores them
# with challenger_explore/compute_metrics.py, and appends one row (accuracy +
# uncertainty margins) to a cross-round summary CSV. The server is torn down on
# exit. train_rzero.sh calls this once for the baseline (round 0) and once after
# each round's Solver export.
#
# Required env:
#   SOLVER_HF       HF dir for the Solver to serve + evaluate.
#   EVAL_QUESTIONS  JSONL of MCQs in V* schema ({image,text,label,category,question_id}).
#   OUT_DIR         round-tagged output dir (responses + metrics land under OUT_DIR/solver).
# Optional env:
#   EVAL_IMAGE_ROOT (image root for EVAL_QUESTIONS), EVAL_N_SAMPLES (4),
#   EVAL_TEMPERATURE (0; 0 = greedy), EVAL_GPUS (all visible), EVAL_MODES (both),
#   ROUND_TAG (""), SUMMARY_CSV.

if [ -f .env ]; then source .env; fi
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../../../.." &>/dev/null && pwd)"

SOLVER_HF=${SOLVER_HF:?set SOLVER_HF}
EVAL_QUESTIONS=${EVAL_QUESTIONS:?set EVAL_QUESTIONS}
OUT_DIR=${OUT_DIR:?set OUT_DIR}

EVAL_IMAGE_ROOT=${EVAL_IMAGE_ROOT:-}
EVAL_N_SAMPLES=${EVAL_N_SAMPLES:-1}
EVAL_TEMPERATURE=${EVAL_TEMPERATURE:-0}
EVAL_MODES=${EVAL_MODES:-both}
EVAL_NUM_WORKERS=${EVAL_NUM_WORKERS:-64}
ROUND_TAG=${ROUND_TAG:-}
SUMMARY_CSV=${SUMMARY_CSV:-}
# Solver model family (tool prompt + bbox convention of the eval client) and
# the sglang serve config sized for it.
SOLVER_FAMILY=${SOLVER_FAMILY:-qwen3_vl}
SOLVER_SERVE_CONFIG=${SOLVER_SERVE_CONFIG:-}

TOTAL_GPUS=$(nvidia-smi -L | wc -l)
EVAL_GPUS=${EVAL_GPUS:-$TOTAL_GPUS}
GPU_LIST=$(seq -s, 0 $((EVAL_GPUS - 1)))

PORT=30001
API="http://127.0.0.1:${PORT}/v1"
PIDFILE=/tmp/rzero_eval_solver.pid
LOGFILE=/tmp/rzero_eval_solver.log
CONFIG_DIR="$SCRIPT_DIR/../configs"
RESP_DIR="$OUT_DIR/solver"   # eval_solver.py writes under OUT_DIR/<model_name=solver>

wait_for() {  # url
  for i in $(seq 1 600); do
    curl -sf "$1/models" >/dev/null 2>&1 && return 0
    sleep 1
  done
  echo "eval_solver: server $1 did not come up" >&2; return 1
}

# Kill whatever LISTENs on PORT and wait until it is actually free. Needed because
# this script launches a server on the SAME port once per benchmark; the main
# `python -m sglang.launch_server` HTTP front-end (process name "python") is NOT
# matched by `pkill -9 sglang` (that only hits the renamed worker procs), so the
# previous benchmark's front-end can still hold the port when the next one launches
# (-> "[Errno 98] address already in use"). lsof targets the port directly.
free_port() {  # port
  for _ in $(seq 1 30); do
    local pids
    pids=$(lsof -t -i "TCP:$1" -sTCP:LISTEN 2>/dev/null || true)
    [ -z "$pids" ] && return 0
    echo "eval_solver: port $1 still held by [${pids//$'\n'/ }]; killing"
    kill -9 $pids 2>/dev/null || true
    sleep 1
  done
  echo "eval_solver: port $1 still in use after 30s" >&2; return 1
}

echo "eval_solver: cleaning stale sglang/ray"
ray stop --force >/dev/null 2>&1 || true
pkill -9 sglang 2>/dev/null || true
# Also kill the launcher that owns the port (name match only catches workers;
# same stale-server failure mode as train_challenger_phase.sh).
pkill -9 -f "sglang.launch_server" 2>/dev/null || true
sleep 2
free_port "$PORT"

# Stop our server AND make sure the port is released, so the next benchmark's
# eval_solver.sh can bind the same port immediately.
cleanup() { bash "$SCRIPT_DIR/stop_serve.sh" "$PIDFILE" || true; free_port "$PORT" || true; }
trap cleanup EXIT

echo "eval_solver: round=$ROUND_TAG  Solver=$SOLVER_HF  questions=$EVAL_QUESTIONS"
SOLVER_SERVE_CONFIG=${SOLVER_SERVE_CONFIG:-$CONFIG_DIR/serve_solver_qwen3_vl_4b.yaml}
echo "eval_solver: serving on [$GPU_LIST]:$PORT (family=$SOLVER_FAMILY)"
bash "$SCRIPT_DIR/launch_serve.sh" "$GPU_LIST" "$SOLVER_HF" "$PORT" \
  "$SOLVER_SERVE_CONFIG" "$PIDFILE" "$LOGFILE"
wait_for "$API"

echo "eval_solver: running Solver inference (modes=$EVAL_MODES, n=$EVAL_N_SAMPLES, temp=$EVAL_TEMPERATURE)"
PYTHONPATH="$REPO_ROOT" python -m examples.visual_rzero.exps.challenger_explore.eval_solver \
  --api_url "$API" \
  --questions_path "$EVAL_QUESTIONS" \
  --image_root "${EVAL_IMAGE_ROOT:-.}" \
  --save_path "$OUT_DIR" \
  --model_name solver \
  --n_samples "$EVAL_N_SAMPLES" \
  --temperature "$EVAL_TEMPERATURE" \
  --modes "$EVAL_MODES" \
  --num_workers "$EVAL_NUM_WORKERS" \
  --model_family "$SOLVER_FAMILY"

echo "eval_solver: scoring -> $RESP_DIR/aggregate_metrics.json"
PYTHONPATH="$REPO_ROOT" python -m examples.visual_rzero.exps.challenger_explore.compute_metrics \
  --responses_dir "$RESP_DIR" \
  --save_path "$RESP_DIR"

# Append one overall row to the cross-round summary CSV.
if [ -n "$SUMMARY_CSV" ]; then
  PYTHONPATH="$REPO_ROOT" python3 - "$RESP_DIR/aggregate_metrics.json" "$SUMMARY_CSV" "$ROUND_TAG" <<'PY'
import json, os, sys
agg_path, csv_path, round_tag = sys.argv[1:4]
o = json.load(open(agg_path))["overall"]
float_cols = ["acc_tool_at_n", "acc_direct_at_n", "acc_margin_at_n",
              "uncertainty_tool_at_n", "uncertainty_direct_at_n", "uncertainty_margin_at_n"]
header = ["round", "num_questions"] + float_cols
row = [str(round_tag), str(o.get("num_questions", ""))] + [f"{o.get(c, 0.0):.4f}" for c in float_cols]
os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
# Idempotent by round: drop any existing row for this round before re-appending so
# a resumed re-run never duplicates the round's line.
kept = []
if os.path.exists(csv_path):
    with open(csv_path) as f:
        lines = [l.rstrip("\n") for l in f if l.strip()]
    if lines and lines[0].split(",") == header:
        lines = lines[1:]
    kept = [l for l in lines if l.split(",", 1)[0] != str(round_tag)]
kept.append(",".join(row))
with open(csv_path, "w") as f:
    f.write(",".join(header) + "\n")
    f.write("\n".join(kept) + "\n")
print(f"[eval_solver] round={round_tag} acc_tool={o.get('acc_tool_at_n', 0.0):.4f} "
      f"acc_direct={o.get('acc_direct_at_n', 0.0):.4f} -> {csv_path}")
PY
fi

echo "eval_solver: done (round=$ROUND_TAG)."
# trap cleanup stops the server on exit.
