#!/usr/bin/env bash
# Solver-only single-mode training on a PRIOR experiment's questions.
#
# A stripped, single-pass analogue of train_rzero.sh: NO Challenger, NO round
# loop, NO collection. It reuses the MCQs an existing run already generated
# (its data/solver/round_*.parquet) and trains ONLY the Solver, in ONE prompt
# regime (train_mode: tool|direct). Four phases, each sentinel-gated for resume:
#
#   1. Prep   : prep_solver_from_exp.py rebuilds a single-mode parquet from the
#               source run's MCQ metadata (offline; no GPU).
#   2. Train  : train_solver.sh (unchanged) GRPO-trains the Solver on it.
#   3. Export : export_hf.sh converts the FSDP checkpoint to a servable HF dir.
#   4. Eval   : eval_solver.sh on each configured benchmark, in BOTH modes
#               (measures cross-mode transfer), appending to a summary CSV.
#
# Usage: train_solver_from_exp.sh [CONFIG_YAML]
#   CONFIG_YAML default: ../configs/solver_from_exp-qwen2_5_3b-tool.yaml
#
# Resume (same contract as train_rzero.sh):
#   RESUME=1 (default) honor $CKPT_ROOT/state/*.done sentinels; RESUME=0 recompute.
#   FRESH=1 wipe sentinels first.

if [ -f .env ]; then source .env; fi
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../../../.." &>/dev/null && pwd)"
CONFIG_YAML=${1:-"$SCRIPT_DIR/../configs/solver_from_exp-qwen2_5_3b-tool.yaml"}
CONFIG_DIR="$SCRIPT_DIR/../configs"

# --- Load config (flatten yaml -> UPPERCASE env, as in train_rzero.sh) --------
eval "$(python3 -c "
import yaml, shlex
d = yaml.safe_load(open('$CONFIG_YAML'))
for k, v in d.items():
    print(f'{k.upper()}={shlex.quote(str(v))}')
")"

echo "train_solver_from_exp: config=$CONFIG_YAML"

# --- Required / resolved config ----------------------------------------------
TRAIN_MODE=${TRAIN_MODE:-tool}
SOURCE_GLOB=${SOURCE_GLOB:?set source_glob to a prior run data/solver/round_*.parquet glob}
INIT_SOLVER_HF=${INIT_SOLVER_HF:?set init_solver_hf (starting Solver HF weights)}
BASE_HF=${BASE_HF:?set base_hf (HF assets for the FSDP->HF export origin)}
MODEL_NAME=${MODEL_NAME:-Qwen2.5-VL-3B-solver-from-exp-$TRAIN_MODE}
SOLVER_STEPS=${SOLVER_STEPS:?set solver_steps (--num-rollout for the Solver phase)}
SOLVER_MAX_TURNS=${SOLVER_MAX_TURNS:-8}
MAX_MCQS=${MAX_MCQS:-}
LOGPROB_CHUNK_SIZE=${LOGPROB_CHUNK_SIZE:-0}
CKPT_ROOT=${CKPT_ROOT:?set ckpt_root}

HF_DIR="$CKPT_ROOT/hf"
DATA_DIR="$CKPT_ROOT/data"
STATE_DIR="$CKPT_ROOT/state"
SAVE_DIR="$CKPT_ROOT/solver"
mkdir -p "$HF_DIR/solver" "$DATA_DIR/solver" "$DATA_DIR/eval" "$STATE_DIR"

# Solver serve config: bare filename resolves under configs/, absolute as-is.
resolve_serve_config() {  # value default_filename
  local v="$1"
  [ -n "$v" ] || v="$2"
  case "$v" in
    /*) echo "$v" ;;
    *)  echo "$CONFIG_DIR/$v" ;;
  esac
}
SOLVER_SERVE_CONFIG=$(resolve_serve_config "${SOLVER_SERVE_CONFIG:-}" serve_solver_qwen3_vl_4b.yaml)

# Solver family: explicit override wins; else detect from the export-origin HF.
detect_family() {  # hf_dir
  PYTHONPATH="$REPO_ROOT" python3 -c "
from examples.visual_rzero.exps.vlm_family import detect_family_from_hf
print(detect_family_from_hf('$1').name)
"
}
SOLVER_FAMILY=${SOLVER_FAMILY:-$(detect_family "$BASE_HF")}

echo "train_solver_from_exp: mode=$TRAIN_MODE family=$SOLVER_FAMILY init=$INIT_SOLVER_HF"
echo "train_solver_from_exp: source_glob=$SOURCE_GLOB"

# --- Resume sentinels (same contract as train_rzero.sh) ----------------------
RESUME=${RESUME:-1}
FRESH=${FRESH:-0}
if [ "$FRESH" = "1" ]; then
  echo "train_solver_from_exp: FRESH=1 -> clearing resume state $STATE_DIR"
  rm -rf "$STATE_DIR"; mkdir -p "$STATE_DIR"
fi
step_done() { [ "$RESUME" = "1" ] && [ -f "$STATE_DIR/$1.done" ]; }
mark_done() { touch "$STATE_DIR/$1.done"; }

# --- Eval registry (each benchmark self-disables when its questions are empty) -
EVAL_IMAGE_ROOT=${EVAL_IMAGE_ROOT:-${IMAGE_ROOT:-}}
EVAL_N_SAMPLES=${EVAL_N_SAMPLES:-1}
EVAL_TEMPERATURE=${EVAL_TEMPERATURE:-0}
EVAL_SERVE_GPUS=${EVAL_SERVE_GPUS:-$(nvidia-smi -L | wc -l)}
EVAL_QUESTIONS=${EVAL_QUESTIONS:-}
EVAL_HRBENCH4K_QUESTIONS=${EVAL_HRBENCH4K_QUESTIONS:-}
EVAL_HRBENCH4K_IMAGE_ROOT=${EVAL_HRBENCH4K_IMAGE_ROOT:-}
EVAL_REALWORLDQA_QUESTIONS=${EVAL_REALWORLDQA_QUESTIONS:-}
EVAL_REALWORLDQA_IMAGE_ROOT=${EVAL_REALWORLDQA_IMAGE_ROOT:-}

EVAL_NAMES=(); EVAL_QFILES=(); EVAL_IMGROOTS=()
add_eval_benchmark() {  # name questions_jsonl image_root
  [ -n "$2" ] || return 0
  EVAL_NAMES+=("$1"); EVAL_QFILES+=("$2"); EVAL_IMGROOTS+=("$3")
}
add_eval_benchmark vstar        "$EVAL_QUESTIONS"             "$EVAL_IMAGE_ROOT"
add_eval_benchmark hrbench4k    "$EVAL_HRBENCH4K_QUESTIONS"   "$EVAL_HRBENCH4K_IMAGE_ROOT"
add_eval_benchmark realworldqa  "$EVAL_REALWORLDQA_QUESTIONS" "$EVAL_REALWORLDQA_IMAGE_ROOT"

# --- 1. Prep: rebuild a single-mode parquet from the source run's MCQs --------
SOLVER_PARQUET="$DATA_DIR/solver/from_exp_${TRAIN_MODE}.parquet"
if step_done "prep"; then
  echo "train_solver_from_exp: [resume] prep done -> $SOLVER_PARQUET"
else
  echo "train_solver_from_exp: prep -> $SOLVER_PARQUET"
  PREP_ARGS=(
    --source-glob "$SOURCE_GLOB"
    --mode "$TRAIN_MODE"
    --family "$SOLVER_FAMILY"
    --output "$SOLVER_PARQUET"
  )
  [ -n "$MAX_MCQS" ] && PREP_ARGS+=(--max-mcqs "$MAX_MCQS")
  PYTHONPATH="$REPO_ROOT" python3 -m examples.visual_rzero.exps.rzero.prep_solver_from_exp "${PREP_ARGS[@]}"
  mark_done "prep"
fi

# --- 2. Solver GRPO phase (train_solver.sh unchanged) ------------------------
if step_done "solv_train"; then
  echo "train_solver_from_exp: [resume] Solver phase done -> $SAVE_DIR"
else
  echo "train_solver_from_exp: Solver phase (n=$SOLVER_STEPS) on $SOLVER_PARQUET"
  HF_CHECKPOINT="$INIT_SOLVER_HF" \
  SAVE_DIR="$SAVE_DIR" \
  N_STEPS="$SOLVER_STEPS" \
  SOLVER_PARQUET="$SOLVER_PARQUET" \
  SOLVER_MAX_TURNS="$SOLVER_MAX_TURNS" \
  MODEL_NAME="$MODEL_NAME" \
  LOGPROB_CHUNK_SIZE="$LOGPROB_CHUNK_SIZE" \
    bash "$SCRIPT_DIR/train_solver.sh"
  mark_done "solv_train"
fi

# --- 3. Export Solver FSDP -> HF ---------------------------------------------
SOLVER_HF_OUT="$HF_DIR/solver/final"
if step_done "solv_hf"; then
  echo "train_solver_from_exp: [resume] Solver HF exported -> $SOLVER_HF_OUT"
else
  echo "train_solver_from_exp: exporting Solver HF -> $SOLVER_HF_OUT"
  bash "$SCRIPT_DIR/export_hf.sh" "$SAVE_DIR" "$SOLVER_HF_OUT" "$BASE_HF"
  mark_done "solv_hf"
fi

# --- 4. Eval the trained Solver in BOTH modes --------------------------------
for i in "${!EVAL_NAMES[@]}"; do
  name="${EVAL_NAMES[$i]}"
  qfile="${EVAL_QFILES[$i]}"
  imgroot="${EVAL_IMGROOTS[$i]}"
  if step_done "eval_${name}_final"; then
    echo "train_solver_from_exp: [resume] eval $name already done -> skipping"
    continue
  fi
  echo "train_solver_from_exp: eval Solver $name -> $DATA_DIR/eval/$name/final"
  SOLVER_HF="$SOLVER_HF_OUT" \
  SOLVER_FAMILY="$SOLVER_FAMILY" \
  SOLVER_SERVE_CONFIG="$SOLVER_SERVE_CONFIG" \
  EVAL_QUESTIONS="$qfile" \
  EVAL_IMAGE_ROOT="$imgroot" \
  EVAL_N_SAMPLES="$EVAL_N_SAMPLES" \
  EVAL_TEMPERATURE="$EVAL_TEMPERATURE" \
  EVAL_GPUS="$EVAL_SERVE_GPUS" \
  EVAL_MODES=both \
  OUT_DIR="$DATA_DIR/eval/$name/final" \
  ROUND_TAG=final \
  SUMMARY_CSV="$DATA_DIR/eval/summary_$name.csv" \
    bash "$SCRIPT_DIR/eval_solver.sh"
  mark_done "eval_${name}_final"
done

echo "train_solver_from_exp: complete. Solver HF=$SOLVER_HF_OUT"
for name in "${EVAL_NAMES[@]}"; do
  echo "train_solver_from_exp: eval ($name) -> $DATA_DIR/eval/summary_$name.csv"
done
