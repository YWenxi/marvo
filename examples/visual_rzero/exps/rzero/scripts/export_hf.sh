#!/usr/bin/env bash
# Convert the latest FSDP(DCP) checkpoint under SAVE_DIR to a servable HF dir.
#
# Usage: export_hf.sh SAVE_DIR OUTPUT_DIR [ORIGIN_HF]
#
#   SAVE_DIR    a slime --save dir containing latest_checkpointed_iteration.txt
#               and iter_XXXXXXX/ subdirs.
#   OUTPUT_DIR  where to write the HF checkpoint (config + safetensors + tokenizer).
#   ORIGIN_HF   base HF model for config/tokenizer/processor assets.
#               Default: /root/slime-rzero/pretrained_models/Qwen3-VL-4B-Instruct
#
# Uses the VLM-aware converter (rzero.convert_fsdp_to_hf_vlm) so the vision tower
# is preserved (the stock tools/convert_fsdp_to_hf.py would drop it).

set -euo pipefail

SAVE_DIR=${1:?usage: export_hf.sh SAVE_DIR OUTPUT_DIR [ORIGIN_HF]}
OUTPUT_DIR=${2:?missing OUTPUT_DIR}
ORIGIN_HF=${3:-/root/slime-rzero/pretrained_models/Qwen3-VL-4B-Instruct}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../../../.." &>/dev/null && pwd)"

TRACKER="$SAVE_DIR/latest_checkpointed_iteration.txt"
if [[ ! -f "$TRACKER" ]]; then
  echo "export_hf: no checkpoint tracker at $TRACKER" >&2
  exit 1
fi
ITER=$(cat "$TRACKER")
ITER_DIR=$(printf "%s/iter_%07d" "$SAVE_DIR" "$ITER")
if [[ ! -d "$ITER_DIR" ]]; then
  echo "export_hf: missing checkpoint dir $ITER_DIR" >&2
  exit 1
fi

echo "export_hf: converting $ITER_DIR -> $OUTPUT_DIR (origin=$ORIGIN_HF)"
PYTHONPATH="$REPO_ROOT" python -m examples.visual_rzero.exps.rzero.convert_fsdp_to_hf_vlm \
  --input-dir "$ITER_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --origin-hf-dir "$ORIGIN_HF" \
  -f
echo "export_hf: done -> $OUTPUT_DIR"
