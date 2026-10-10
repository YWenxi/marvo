#!/usr/bin/env bash
# Build a Challenger-RL training parquet for a given Challenger variant.
#
# Superset of prepare_vstar_data.sh: one script preps data for any registered
# challenger, selected with CHALLENGER_TYPE. The output path defaults to the one
# train_configurable.sh reads (datasets/challenger_rl/${CHALLENGER_TYPE}.parquet),
# so the two compose:
#
#   CHALLENGER_TYPE=tool_zoom_in bash .../scripts/prepare_data.sh
#   CHALLENGER_TYPE=tool_zoom_in bash .../scripts/train_configurable.sh
#
# CHALLENGER_TYPE may also be passed as the first positional arg.
#
# What gets baked into the prompt depends on the type:
#   naive / tool_zoom_in_free  -> no region proposals.
#   tool_zoom_in               -> selective-search + info_intensity proposals.
#   tool_zoom_in_sample        -> same, then a per-row random SAMPLE_K subset.
#
# Knobs (all overridable via env):
#   CHALLENGER_TYPE  naive | tool_zoom_in | tool_zoom_in_sample |
#                    tool_zoom_in_free. Default: tool_zoom_in_free.
#   INPUT            JSONL of {image_path|image, ...}.
#                    Default: datasets/vstar_bench/test_questions.jsonl
#   IMAGE_ROOT       Prefix for relative image paths. Default: datasets/vstar_bench
#   OUTPUT           Parquet path. Default:
#                    datasets/challenger_rl/${CHALLENGER_TYPE}.parquet
#   SS_MODE          fast | quality (selective search). Default: fast
#   SS_TOP_N         raw SS proposals before filtering. Default: 64
#                    (tool_zoom_in), 128 (tool_zoom_in_sample).
#   SS_THUMBNAIL_MAX SS speed/quality knob. Default: 500
#   SAMPLE_K         proposals kept per row (tool_zoom_in_sample). Default: 4
#   SAMPLE_SEED      RNG seed for the per-row subsample. Default: 0
#   LIMIT            cap rows (smoke testing). Default: unset (all rows).
#
# Invoked as a python module (-m) with cwd=repo root so that the
# `examples.visual_rzero.exps.challenger_rl.*` import path resolves.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../../../.." &>/dev/null && pwd)"

CHALLENGER_TYPE=${1:-${CHALLENGER_TYPE:-tool_zoom_in_free}}

INPUT=${INPUT:-datasets/vstar_bench/test_questions.jsonl}
IMAGE_ROOT=${IMAGE_ROOT:-datasets/vstar_bench}
OUTPUT=${OUTPUT:-datasets/challenger_rl/${CHALLENGER_TYPE}.parquet}

SS_MODE=${SS_MODE:-fast}
SS_THUMBNAIL_MAX=${SS_THUMBNAIL_MAX:-500}
SAMPLE_K=${SAMPLE_K:-2}
SAMPLE_SEED=${SAMPLE_SEED:-0}

cd "${REPO_ROOT}"

DATA_PREP_ARGS=(
  --input "$INPUT"
  --image-root "$IMAGE_ROOT"
  --output "$OUTPUT"
  --challenger-type "$CHALLENGER_TYPE"
)

# Proposal knobs only matter for the SS-backed variants; skip them otherwise so
# naive / free preps stay fast and don't import the SS path needlessly.
case "$CHALLENGER_TYPE" in
  tool_zoom_in)
    DATA_PREP_ARGS+=(
      --ss-mode "$SS_MODE"
      --ss-top-n "${SS_TOP_N:-64}"
      --ss-thumbnail-max "$SS_THUMBNAIL_MAX"
    )
    ;;
  tool_zoom_in_sample)
    DATA_PREP_ARGS+=(
      --ss-mode "$SS_MODE"
      --ss-top-n "${SS_TOP_N:-128}"
      --ss-thumbnail-max "$SS_THUMBNAIL_MAX"
      --sample-k "$SAMPLE_K"
      --sample-seed "$SAMPLE_SEED"
    )
    ;;
esac

if [ -n "${LIMIT:-}" ]; then
  DATA_PREP_ARGS+=(--limit "$LIMIT")
fi

echo "prepare_data: CHALLENGER_TYPE=$CHALLENGER_TYPE  INPUT=$INPUT  OUTPUT=$OUTPUT"
python -m examples.visual_rzero.exps.challenger_rl.data_prep "${DATA_PREP_ARGS[@]}"
