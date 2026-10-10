#!/usr/bin/env bash
# R-Zero co-training master loop.
#
# Each round r in 1..R:
#   1. Challenger phase  : train Challenger m steps; served Solver = prev Solver HF.
#   2. Export Challenger : FSDP -> HF (vision-tower preserving).
#   3. Collect MCQs      : serve Challenger HF + Solver HF; generate + difficulty-filter.
#   4. Solver phase      : train Solver n steps on the round parquet (self-served rollout).
#   5. Export Solver     : FSDP -> HF; seeds the next round's Challenger phase + filter.
#
# Usage: train_rzero.sh [CONFIG_YAML]
#   CONFIG_YAML default: ../configs/rzero.yaml
#
# Single node. Each phase runs as a blocking `ray job submit`, so GPUs free before
# conversion / the next server launch.
#
# Resume / checkpoint: every step writes a sentinel under $CKPT_ROOT/state/ once it
# finishes, so re-running this script on a broken experiment fast-forwards past the
# steps that already completed (dataset builds, MCQ collection, eval) instead of
# recomputing them. Training phases are short (a few steps) and intentionally keep
# no intermediate FSDP checkpoints, so resume is per-step: a phase that didn't
# finish is simply re-run whole. Toggles:
#   RESUME=1 (default) honor sentinels; RESUME=0 recompute everything.
#   FRESH=1 wipe all sentinels first (force a clean run from round 1).
#   PRUNE_FSDP=1 (default) delete a phase's FSDP save dir once its HF export
#     finishes; HF is what seeds the next round, so the FSDP dir is intermediate.
#     PRUNE_FSDP=0 keeps every round's FSDP checkpoint on disk.
#   MAX_HF_KEEP=N keep only the N most recent per-round HF ckpts under each of
#     $HF_DIR/{challenger,solver}; unset/empty => no limit (keep all).

if [ -f .env ]; then source .env; fi
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../../../.." &>/dev/null && pwd)"
CONFIG_YAML=${1:-"$SCRIPT_DIR/../configs/rzero.yaml"}
CHALLENGER_RL_DIR="${REPO_ROOT}/examples/visual_rzero/exps/challenger_rl"

# --- Load config -------------------------------------------------------------
eval "$(python3 -c "
import yaml, shlex
d = yaml.safe_load(open('$CONFIG_YAML'))
for k, v in d.items():
    print(f'{k.upper()}={shlex.quote(str(v))}')
")"

echo "train_rzero: config=$CONFIG_YAML"
echo "train_rzero: ROUNDS=$ROUNDS  m=$CHALLENGER_STEPS  n=$SOLVER_STEPS  type=$CHALLENGER_TYPE"

CKPT_ROOT=${CKPT_ROOT}
HF_DIR="$CKPT_ROOT/hf"
DATA_DIR="$CKPT_ROOT/data"
mkdir -p "$HF_DIR/challenger" "$HF_DIR/solver" "$DATA_DIR/solver" \
         "$DATA_DIR/eval" "$DATA_DIR/metrics" "$DATA_DIR/probe"

export MODEL_NAME="$MODEL_NAME"

# --- Per-side model resolution -------------------------------------------------
# Challenger and Solver may be different models / families. Every per-side key
# is optional in the yaml (empty => fall back to the legacy single-model keys),
# so existing configs behave exactly as before.
CONFIG_DIR="$SCRIPT_DIR/../configs"
CHALLENGER_BASE_HF=${CHALLENGER_BASE_HF:-$BASE_HF}
SOLVER_BASE_HF=${SOLVER_BASE_HF:-$BASE_HF}
CHALLENGER_MODEL_NAME=${CHALLENGER_MODEL_NAME:-$MODEL_NAME}
SOLVER_MODEL_NAME=${SOLVER_MODEL_NAME:-$MODEL_NAME}

# Serve configs: empty => the legacy qwen3 4B yamls; a bare filename resolves
# under the configs dir; an absolute path is used as-is.
resolve_serve_config() {  # value default_filename
  local v="$1"
  [ -n "$v" ] || v="$2"
  case "$v" in
    /*) echo "$v" ;;
    *)  echo "$CONFIG_DIR/$v" ;;
  esac
}
CHALLENGER_SERVE_CONFIG=$(resolve_serve_config "${CHALLENGER_SERVE_CONFIG:-}" serve_challenger_qwen3_vl_4b.yaml)
SOLVER_SERVE_CONFIG=$(resolve_serve_config "${SOLVER_SERVE_CONFIG:-}" serve_solver_qwen3_vl_4b.yaml)

# Families: explicit yaml override wins; else read model_type from the side's
# base HF config.json (reliable even for per-round exports, since export_hf
# copies config.json from the per-side ORIGIN_HF).
detect_family() {  # hf_dir
  PYTHONPATH="$REPO_ROOT" python3 -c "
from examples.visual_rzero.exps.vlm_family import detect_family_from_hf
print(detect_family_from_hf('$1').name)
"
}
CHALLENGER_FAMILY=${CHALLENGER_FAMILY:-$(detect_family "$CHALLENGER_BASE_HF")}
SOLVER_FAMILY=${SOLVER_FAMILY:-$(detect_family "$SOLVER_BASE_HF")}
echo "train_rzero: challenger=$CHALLENGER_BASE_HF (family=$CHALLENGER_FAMILY)"
echo "train_rzero: solver=$SOLVER_BASE_HF (family=$SOLVER_FAMILY)"

# --- Resume / checkpoint state ----------------------------------------------
# Sentinels recording which steps finished; see the header for the contract.
STATE_DIR="$CKPT_ROOT/state"
RESUME=${RESUME:-1}
FRESH=${FRESH:-0}
if [ "$FRESH" = "1" ]; then
  echo "train_rzero: FRESH=1 -> clearing resume state $STATE_DIR"
  rm -rf "$STATE_DIR"
fi
mkdir -p "$STATE_DIR"

step_done() {  # name -> 0 (skip) iff resume is on AND this step's sentinel exists
  [ "$RESUME" = "1" ] && [ -f "$STATE_DIR/$1.done" ]
}
mark_done() { touch "$STATE_DIR/$1.done"; }

# Once a phase's FSDP save dir has been converted to HF (the weights that seed the
# next round), the FSDP/DCP dir is intermediate scratch -- drop it to reclaim disk.
# Called only after the HF-export sentinel is set, so a resumed run skips re-export
# and never needs the deleted dir. Idempotent: no-op if already gone or disabled.
PRUNE_FSDP=${PRUNE_FSDP:-1}
prune_fsdp() {  # dir
  [ "$PRUNE_FSDP" = "1" ] || return 0
  [ -d "$1" ] || return 0
  echo "train_rzero: pruning FSDP ckpt $1 (HF export done)"
  rm -rf "$1"
}

# Cap how many per-round HF checkpoints are retained under a side's HF dir
# ($HF_DIR/challenger, $HF_DIR/solver): keep the MAX_HF_KEEP most recent round_*
# subdirs, delete older ones. Empty/unset => keep all (no limit). The pipeline only
# ever reads the latest round's HF to seed the next round, so any MAX_HF_KEEP >= 1
# is safe. Idempotent; safe to call on resumed runs.
MAX_HF_KEEP=${MAX_HF_KEEP:-}
prune_hf_keep() {  # dir
  [ -n "$MAX_HF_KEEP" ] || return 0
  local dir="$1"
  [ -d "$dir" ] || return 0
  local dirs total remove i
  mapfile -t dirs < <(
    for d in "$dir"/round_*; do
      [ -d "$d" ] && printf '%s\t%s\n' "${d##*round_}" "$d"
    done | sort -n | cut -f2-
  )
  total=${#dirs[@]}
  remove=$(( total - MAX_HF_KEEP ))
  (( remove > 0 )) || return 0
  for (( i=0; i<remove; i++ )); do
    echo "train_rzero: pruning HF ckpt ${dirs[i]} (keep last $MAX_HF_KEEP)"
    rm -rf "${dirs[i]}"
  done
}

# --- Monitoring / eval config (all optional; features self-disable) ----------
EVAL_QUESTIONS=${EVAL_QUESTIONS:-}
EVAL_IMAGE_ROOT=${EVAL_IMAGE_ROOT:-${IMAGE_ROOT:-}}
EVAL_N_SAMPLES=${EVAL_N_SAMPLES:-1}   # samples/mode/question (1 is enough at temp 0)
EVAL_TEMPERATURE=${EVAL_TEMPERATURE:-0}   # eval sampling temperature (0 = greedy)
EVAL_SERVE_GPUS=${EVAL_SERVE_GPUS:-$(nvidia-smi -L | wc -l)}
PROBE_COUNT=${PROBE_COUNT:-0}
MAX_MCQS=${MAX_MCQS:-}   # cap kept MCQs per round's collection (empty => no cap)
MCQS_PER_IMAGE=${MCQS_PER_IMAGE:-1}   # MCQs generated per image in collection
METRICS_SUMMARY_CSV="$DATA_DIR/metrics/summary.csv"

# Eval benchmark registry. Each benchmark = (name, questions JSONL, image root)
# and is included only when its questions path is non-empty, so each self-disables.
# Every benchmark gets its own per-round output dir ($DATA_DIR/eval/<name>/round_<r>)
# and cross-round summary CSV ($DATA_DIR/eval/summary_<name>.csv). HR-Bench /
# RealWorldQA JSONLs are built by examples/visual_rzero/data/prepare_eval_data.py.
EVAL_HRBENCH4K_QUESTIONS=${EVAL_HRBENCH4K_QUESTIONS:-}
EVAL_HRBENCH4K_IMAGE_ROOT=${EVAL_HRBENCH4K_IMAGE_ROOT:-}
EVAL_HRBENCH8K_QUESTIONS=${EVAL_HRBENCH8K_QUESTIONS:-}
EVAL_HRBENCH8K_IMAGE_ROOT=${EVAL_HRBENCH8K_IMAGE_ROOT:-}
EVAL_REALWORLDQA_QUESTIONS=${EVAL_REALWORLDQA_QUESTIONS:-}
EVAL_REALWORLDQA_IMAGE_ROOT=${EVAL_REALWORLDQA_IMAGE_ROOT:-}
EVAL_MMMU_QUESTIONS=${EVAL_MMMU_QUESTIONS:-}
EVAL_MMMU_IMAGE_ROOT=${EVAL_MMMU_IMAGE_ROOT:-}

EVAL_NAMES=(); EVAL_QFILES=(); EVAL_IMGROOTS=()
add_eval_benchmark() {  # name questions_jsonl image_root
  [ -n "$2" ] || return 0
  EVAL_NAMES+=("$1"); EVAL_QFILES+=("$2"); EVAL_IMGROOTS+=("$3")
}
add_eval_benchmark vstar        "$EVAL_QUESTIONS"             "$EVAL_IMAGE_ROOT"
add_eval_benchmark hrbench4k    "$EVAL_HRBENCH4K_QUESTIONS"   "$EVAL_HRBENCH4K_IMAGE_ROOT"
# add_eval_benchmark hrbench8k    "$EVAL_HRBENCH8K_QUESTIONS"   "$EVAL_HRBENCH8K_IMAGE_ROOT"
add_eval_benchmark realworldqa  "$EVAL_REALWORLDQA_QUESTIONS" "$EVAL_REALWORLDQA_IMAGE_ROOT"
add_eval_benchmark mmmu  "$EVAL_MMMU_QUESTIONS"  "$EVAL_MMMU_IMAGE_ROOT"

# Eval the given Solver HF on every configured benchmark (see the registry above).
# Each benchmark writes to its own round dir + summary CSV and has a per-benchmark
# resume sentinel. Args: ROUND_TAG SOLVER_HF. No-op when no benchmark is configured.
maybe_eval() {
  local round_tag="$1" solver_hf="$2" i name qfile imgroot
  for i in "${!EVAL_NAMES[@]}"; do
    name="${EVAL_NAMES[$i]}"
    qfile="${EVAL_QFILES[$i]}"
    imgroot="${EVAL_IMGROOTS[$i]}"
    if step_done "eval_${name}_round_$round_tag"; then
      echo "train_rzero: [resume] eval $name (round=$round_tag) already done -> skipping"
      continue
    fi
    echo "train_rzero: eval Solver $name (round=$round_tag) -> $DATA_DIR/eval/$name/round_$round_tag"
    SOLVER_HF="$solver_hf" \
    SOLVER_FAMILY="$SOLVER_FAMILY" \
    SOLVER_SERVE_CONFIG="$SOLVER_SERVE_CONFIG" \
    EVAL_QUESTIONS="$qfile" \
    EVAL_IMAGE_ROOT="$imgroot" \
    EVAL_N_SAMPLES="$EVAL_N_SAMPLES" \
    EVAL_TEMPERATURE="$EVAL_TEMPERATURE" \
    EVAL_GPUS="$EVAL_SERVE_GPUS" \
    OUT_DIR="$DATA_DIR/eval/$name/round_$round_tag" \
    ROUND_TAG="$round_tag" \
    SUMMARY_CSV="$DATA_DIR/eval/summary_$name.csv" \
      bash "$SCRIPT_DIR/eval_solver.sh"
    mark_done "eval_${name}_round_$round_tag"
  done
}

# Append the collect-stage difficulty metrics (round + aggregate) to a CSV.
# Args: ROUND_TAG METRICS_JSON.
append_metrics_summary() {
  local round_tag="$1" metrics_json="$2"
  [ -f "$metrics_json" ] || return 0
  python3 - "$metrics_json" "$METRICS_SUMMARY_CSV" "$round_tag" <<'PY'
import json, os, sys
m_path, csv_path, round_tag = sys.argv[1:4]
m = json.load(open(m_path))
agg = m.get("all_generated", {})
header = ["round", "n_generated", "n_kept", "yield", "mean_pass_rate",
          "mean_uncertainty", "mean_margin", "no_commit_rate"]
row = [str(round_tag), str(m.get("n_generated", "")), str(m.get("n_kept", "")),
       f"{m.get('yield', 0.0):.4f}", f"{agg.get('mean_pass_rate', 0.0):.4f}",
       f"{agg.get('mean_uncertainty', 0.0):.4f}", f"{agg.get('mean_margin', 0.0):.4f}",
       f"{agg.get('no_commit_rate', 0.0):.4f}"]
# Idempotent by round: drop any existing row for this round, then re-append, so a
# resumed re-run of the collect step never duplicates the round's summary line.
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
PY
}

# --- Run snapshot ------------------------------------------------------------
# Every invocation records an immutable snapshot under $CKPT_ROOT/snapshots/<ts>/
# capturing (1) a verbatim copy of the config file, (2) the resolved key params,
# and (3) the git commit + branch + working-tree diff, so any finished or failed
# run can be traced back to the exact code and configuration that produced it.
# The config copy + git diff together fully reconstruct the run (the per-phase
# scripts and their hardcoded hyperparams are tracked files, captured by the diff).
# Best-effort: git failures never abort the run. Resume re-runs append new
# snapshots (history is kept; FRESH only wipes $STATE_DIR, not snapshots/).
write_run_snapshot() {
  local ts snap_dir sha branch dirty gpus host
  ts=$(date -u +%Y%m%dT%H%M%SZ)
  snap_dir="$CKPT_ROOT/snapshots/$ts"
  mkdir -p "$snap_dir"

  cp "$CONFIG_YAML" "$snap_dir/config.yaml"

  sha=$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)
  branch=$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)
  if git -C "$REPO_ROOT" diff --quiet 2>/dev/null \
     && git -C "$REPO_ROOT" diff --cached --quiet 2>/dev/null; then
    dirty=clean
  else
    dirty=dirty
    git -C "$REPO_ROOT" diff HEAD > "$snap_dir/working_tree.diff" 2>/dev/null || true
  fi
  git -C "$REPO_ROOT" status --short > "$snap_dir/git_status.txt" 2>/dev/null || true

  gpus=$(nvidia-smi -L 2>/dev/null | wc -l || echo 0)
  host=$(hostname 2>/dev/null || echo unknown)
  cat > "$snap_dir/manifest.txt" <<EOF
timestamp_utc=$ts
config_yaml=$CONFIG_YAML
git_commit=$sha
git_branch=$branch
git_state=$dirty
host=$host
gpus=$gpus
rounds=$ROUNDS
challenger_steps=$CHALLENGER_STEPS
solver_steps=$SOLVER_STEPS
model_name=$MODEL_NAME
base_hf=$BASE_HF
challenger_base_hf=$CHALLENGER_BASE_HF
solver_base_hf=$SOLVER_BASE_HF
challenger_family=$CHALLENGER_FAMILY
solver_family=$SOLVER_FAMILY
challenger_serve_config=$CHALLENGER_SERVE_CONFIG
solver_serve_config=$SOLVER_SERVE_CONFIG
challenger_type=$CHALLENGER_TYPE
reward_type=$REWARD_TYPE
solver_primary_mode=$SOLVER_PRIMARY_MODE
challenger_max_turns=$CHALLENGER_MAX_TURNS
solver_max_turns=$SOLVER_MAX_TURNS
mcqs_per_image=$MCQS_PER_IMAGE
max_mcqs=$MAX_MCQS
filter_k=$FILTER_K
difficulty_low=$DIFFICULTY_LOW
difficulty_high=$DIFFICULTY_HIGH
challenger_rollout_batch_size=$CHALLENGER_ROLLOUT_BATCH_SIZE
challenger_pool_size=$POOL_SIZE
challenger_slice_distinct=$DISTINCT
ckpt_root=$CKPT_ROOT
images_jsonl=$IMAGES_JSONL
prune_fsdp=$PRUNE_FSDP
max_hf_keep=$MAX_HF_KEEP
solver_train_mode=${SOLVER_TRAIN_MODE:-tool}
solver_train_direct_ratio=${SOLVER_TRAIN_DIRECT_RATIO:-0.5}
logprob_chunk_size=${LOGPROB_CHUNK_SIZE:-0}
eval_benchmarks=${EVAL_NAMES[*]}
eval_temperature=$EVAL_TEMPERATURE
eval_n_samples=$EVAL_N_SAMPLES
EOF

  ln -sfn "$ts" "$CKPT_ROOT/snapshots/latest"
  echo "train_rzero: run snapshot -> $snap_dir (commit=${sha:0:12} $dirty)"
}

# --- Per-round Challenger image slices ---------------------------------------
# Each round trains the Challenger on its own slice of the deduped, deterministically
# shuffled pool, advancing the offset by the slice size each round so consecutive
# rounds are disjoint. When the offset runs past the end it wraps to the start
# (--cycle), reusing images from the beginning. By default a round's slice is
# exactly the number of distinct prompts it consumes (rollout_batch_size *
# challenger_steps): one pass, no repeats within or across rounds until the pool
# wraps. Set challenger_images_per_round to a SMALLER S to train multiple epochs on
# the same S-image subset, or a larger S for a wider pass.
CHALLENGER_SHUFFLE_SEED=${CHALLENGER_SHUFFLE_SEED:-42}
CHALLENGER_ROLLOUT_BATCH_SIZE=${CHALLENGER_ROLLOUT_BATCH_SIZE:-8}
DATA_PREP_WORKERS=${DATA_PREP_WORKERS:-32}   # parallel workers for per-round data_prep
POOL_SIZE=$(PYTHONPATH="$REPO_ROOT" python3 -c "
from pathlib import Path
from examples.visual_rzero.exps.challenger_rl.data_prep import _read_jsonl, _pick_image_path
seen = set()
for rec in _read_jsonl(Path('$IMAGES_JSONL')):
    p = _pick_image_path(rec, None)
    if p:
        seen.add(p)
print(len(seen))
")
FULL_POOL_JSONL="$IMAGES_JSONL"   # whole pool; used for the fixed cross-round probe
NEEDED=$(( CHALLENGER_ROLLOUT_BATCH_SIZE * CHALLENGER_STEPS ))   # distinct prompts a round consumes
if [ -n "${CHALLENGER_IMAGES_PER_ROUND:-}" ]; then
  PER_ROUND=$CHALLENGER_IMAGES_PER_ROUND
else
  PER_ROUND=$NEEDED
fi
# A round can't hold more DISTINCT images than the pool; if it needs more prompts
# than its slice holds, slime cycles within the slice (multiple epochs).
DISTINCT=$(( PER_ROUND < POOL_SIZE ? PER_ROUND : POOL_SIZE ))
echo "train_rzero: Challenger pool=$POOL_SIZE; round needs $NEEDED prompts; slice=$PER_ROUND distinct=$DISTINCT (seed=$CHALLENGER_SHUFFLE_SEED, cyclic across rounds)"

# Record config + git state for this run before any phase touches GPUs.
write_run_snapshot

# --- Round 0 seed: each side starts from its own base HF ----------------------
SOLVER_HF_PREV="$SOLVER_BASE_HF"        # served Solver during the Challenger phase
CHALLENGER_HF_PREV="$CHALLENGER_BASE_HF"  # Challenger starting weights

# Baseline: eval the untrained Solver before round 1, so improvement is measured
# against a fixed reference (GPUs are free here, before the first phase).
maybe_eval 0 "$SOLVER_BASE_HF"

for (( r=1; r<=ROUNDS; r++ )); do
  echo "==================== ROUND $r / $ROUNDS ===================="

  CHAL_SAVE="$CKPT_ROOT/challenger/round_$r"
  SOLV_SAVE="$CKPT_ROOT/solver/round_$r"
  CHAL_HF_OUT="$HF_DIR/challenger/round_$r"
  SOLV_HF_OUT="$HF_DIR/solver/round_$r"
  ROUND_PARQUET="$DATA_DIR/solver/round_$r.parquet"
  mkdir -p "$CHAL_SAVE" "$SOLV_SAVE"

  # --- 0. Build this round's Challenger parquet (cyclic disjoint slice) -------
  CHAL_PARQUET="$DATA_DIR/challenger_${CHALLENGER_TYPE}_round_$r.parquet"
  OFFSET=$(( ((r - 1) * DISTINCT) % POOL_SIZE ))
  if step_done "r${r}_chal_parquet"; then
    echo "train_rzero[r$r]: [resume] reusing Challenger slice $CHAL_PARQUET"
  else
    echo "train_rzero[r$r]: building Challenger slice (offset=$OFFSET, $DISTINCT imgs, cyclic) -> $CHAL_PARQUET"
    PREP_ARGS=(
      --input "$IMAGES_JSONL"
      --output "$CHAL_PARQUET"
      --challenger-type "$CHALLENGER_TYPE"
      --model-family "$CHALLENGER_FAMILY"
      --shuffle-seed "$CHALLENGER_SHUFFLE_SEED"
      --offset "$OFFSET"
      --limit "$DISTINCT"
      --cycle
      --num-workers "$DATA_PREP_WORKERS"
    )
    [ -n "${IMAGE_ROOT:-}" ] && PREP_ARGS+=(--image-root "$IMAGE_ROOT")
    PYTHONPATH="$REPO_ROOT" python -m examples.visual_rzero.exps.challenger_rl.data_prep "${PREP_ARGS[@]}"
    mark_done "r${r}_chal_parquet"
  fi

  # The collection pass proposes/filters MCQs on exactly the images this round's
  # Challenger trained on, so extract that image list from the round parquet.
  # Cheap (reads parquet metadata); rebuilt only when missing so resume is robust.
  ROUND_IMAGES="$DATA_DIR/solver/round_${r}_images.jsonl"
  if [ ! -f "$ROUND_IMAGES" ]; then
  PYTHONPATH="$REPO_ROOT" python3 -c "
import json, pandas as pd
df = pd.read_parquet('$CHAL_PARQUET')
n = 0
with open('$ROUND_IMAGES', 'w') as f:
    for md in df['metadata']:
        ip = (md or {}).get('image_path')
        if ip:
            f.write(json.dumps({'image_path': ip}) + '\n'); n += 1
print(f'[train_rzero] round $r image list -> $ROUND_IMAGES ({n} images)')
"
  fi

  # --- 1. Challenger phase ---------------------------------------------------
  if step_done "r${r}_chal_train"; then
    echo "train_rzero[r$r]: [resume] Challenger phase already done -> $CHAL_SAVE"
  else
    echo "train_rzero[r$r]: Challenger phase (m=$CHALLENGER_STEPS), served Solver=$SOLVER_HF_PREV"
    HF_CHECKPOINT="$CHALLENGER_HF_PREV" \
    SAVE_DIR="$CHAL_SAVE" \
    M_STEPS="$CHALLENGER_STEPS" \
    ROLLOUT_BATCH_SIZE="$CHALLENGER_ROLLOUT_BATCH_SIZE" \
    SOLVER_SERVE_HF="$SOLVER_HF_PREV" \
    SOLVER_NUM_GPUS="$SOLVER_SERVE_GPUS" \
    MODEL_NAME="$CHALLENGER_MODEL_NAME" \
    CHALLENGER_FAMILY="$CHALLENGER_FAMILY" \
    SOLVER_FAMILY="$SOLVER_FAMILY" \
    SOLVER_SERVE_CONFIG="$SOLVER_SERVE_CONFIG" \
    SGLANG_MEM_FRACTION="${CHALLENGER_SGLANG_MEM_FRACTION:-0.6}" \
    N_SAMPLES_PER_PROMPT="${CHALLENGER_N_SAMPLES_PER_PROMPT:-16}" \
    ROLLOUT_MAX_RESPONSE_LEN="${CHALLENGER_MAX_RESPONSE_LEN:-}" \
    LOGPROB_CHUNK_SIZE="${LOGPROB_CHUNK_SIZE:-0}" \
    CHALLENGER_TYPE="$CHALLENGER_TYPE" \
    CHALLENGER_MAX_TURNS="$CHALLENGER_MAX_TURNS" \
    REWARD_TYPE="$REWARD_TYPE" \
    SOLVER_PRIMARY_MODE="$SOLVER_PRIMARY_MODE" \
    SOLVER_MODE="${SOLVER_MODE:-}" \
    SOLVER_N_TOOL="${SOLVER_N_TOOL:-}" \
    SOLVER_N_DIRECT="${SOLVER_N_DIRECT:-}" \
    PROMPT_DATA="$CHAL_PARQUET" \
      bash "$SCRIPT_DIR/train_challenger_phase.sh"
    mark_done "r${r}_chal_train"
  fi

  # --- 2. Export Challenger HF ----------------------------------------------
  if step_done "r${r}_chal_hf"; then
    echo "train_rzero[r$r]: [resume] Challenger HF already exported -> $CHAL_HF_OUT"
  else
    echo "train_rzero[r$r]: exporting Challenger HF -> $CHAL_HF_OUT"
    bash "$SCRIPT_DIR/export_hf.sh" "$CHAL_SAVE" "$CHAL_HF_OUT" "$CHALLENGER_BASE_HF"
    mark_done "r${r}_chal_hf"
  fi
  CHALLENGER_HF_PREV="$CHAL_HF_OUT"
  prune_fsdp "$CHAL_SAVE"
  prune_hf_keep "$HF_DIR/challenger"

  # --- 3. Collect + difficulty-filter MCQs -----------------------------------
  ROUND_METRICS="$DATA_DIR/metrics/round_$r.json"
  ROUND_PROBE="$DATA_DIR/probe/round_$r.jsonl"
  if step_done "r${r}_collect"; then
    echo "train_rzero[r$r]: [resume] MCQ collection already done -> $ROUND_PARQUET"
  else
    echo "train_rzero[r$r]: collecting MCQs -> $ROUND_PARQUET"
    CHALLENGER_HF="$CHAL_HF_OUT" \
    SOLVER_HF="$SOLVER_HF_PREV" \
    SOLVER_PARQUET="$ROUND_PARQUET" \
    IMAGES_JSONL="$ROUND_IMAGES" \
    IMAGE_ROOT="${IMAGE_ROOT:-}" \
    CHALLENGER_FAMILY="$CHALLENGER_FAMILY" \
    SOLVER_FAMILY="$SOLVER_FAMILY" \
    CHAL_SERVE_CONFIG="$CHALLENGER_SERVE_CONFIG" \
    SOLV_SERVE_CONFIG="$SOLVER_SERVE_CONFIG" \
    CHALLENGER_TYPE="$CHALLENGER_TYPE" \
    CHALLENGER_MAX_TURNS="$CHALLENGER_MAX_TURNS" \
    FILTER_K="$FILTER_K" \
    DIFF_LOW="$DIFFICULTY_LOW" \
    DIFF_HIGH="$DIFFICULTY_HIGH" \
    COLLECT_SOLVER_GPUS="$COLLECT_SOLVER_GPUS" \
    COLLECT_CHALLENGER_GPUS="$COLLECT_CHALLENGER_GPUS" \
    MCQS_PER_IMAGE="$MCQS_PER_IMAGE" \
    MAX_MCQS="$MAX_MCQS" \
    METRICS_OUTPUT="$ROUND_METRICS" \
    PROBE_OUTPUT="$ROUND_PROBE" \
    PROBE_COUNT="$PROBE_COUNT" \
    PROBE_IMAGES_JSONL="$FULL_POOL_JSONL" \
    SOLVER_TRAIN_MODE="${SOLVER_TRAIN_MODE:-tool}" \
    SOLVER_TRAIN_DIRECT_RATIO="${SOLVER_TRAIN_DIRECT_RATIO:-0.5}" \
      bash "$SCRIPT_DIR/collect_mcqs.sh"
    append_metrics_summary "$r" "$ROUND_METRICS"
    mark_done "r${r}_collect"
  fi

  # --- 4. Solver phase -------------------------------------------------------
  if step_done "r${r}_solv_train"; then
    echo "train_rzero[r$r]: [resume] Solver phase already done -> $SOLV_SAVE"
  else
    echo "train_rzero[r$r]: Solver phase (n=$SOLVER_STEPS) on $ROUND_PARQUET"
    HF_CHECKPOINT="$SOLVER_HF_PREV" \
    SAVE_DIR="$SOLV_SAVE" \
    N_STEPS="$SOLVER_STEPS" \
    SOLVER_PARQUET="$ROUND_PARQUET" \
    SOLVER_MAX_TURNS="$SOLVER_MAX_TURNS" \
    MODEL_NAME="$SOLVER_MODEL_NAME" \
    LOGPROB_CHUNK_SIZE="${LOGPROB_CHUNK_SIZE:-0}" \
      bash "$SCRIPT_DIR/train_solver.sh"
    mark_done "r${r}_solv_train"
  fi

  # --- 5. Export Solver HF ---------------------------------------------------
  if step_done "r${r}_solv_hf"; then
    echo "train_rzero[r$r]: [resume] Solver HF already exported -> $SOLV_HF_OUT"
  else
    echo "train_rzero[r$r]: exporting Solver HF -> $SOLV_HF_OUT"
    bash "$SCRIPT_DIR/export_hf.sh" "$SOLV_SAVE" "$SOLV_HF_OUT" "$SOLVER_BASE_HF"
    mark_done "r${r}_solv_hf"
  fi
  SOLVER_HF_PREV="$SOLV_HF_OUT"
  prune_fsdp "$SOLV_SAVE"
  prune_hf_keep "$HF_DIR/solver"

  # --- 6. Eval the new Solver (GPUs free after the blocking phase) ------------
  maybe_eval "$r" "$SOLVER_HF_PREV"

  echo "train_rzero[r$r]: done. Challenger=$CHALLENGER_HF_PREV  Solver=$SOLVER_HF_PREV"
done

echo "train_rzero: complete. Final Challenger=$CHALLENGER_HF_PREV  Final Solver=$SOLVER_HF_PREV"
for name in "${EVAL_NAMES[@]}"; do
  echo "train_rzero: eval trend ($name) -> $DATA_DIR/eval/summary_$name.csv"
done
echo "train_rzero: collect metrics -> $METRICS_SUMMARY_CSV (+ per-round $DATA_DIR/metrics/round_*.json)"
if [ "$PROBE_COUNT" -gt 0 ]; then
  echo "train_rzero: probe snapshots -> $DATA_DIR/probe/round_*.jsonl"
fi
