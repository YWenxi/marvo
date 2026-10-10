#!/usr/bin/env bash
# End-to-end Challenger smoke test for the info_intensity + tool_zoom_in_sample
# combo on the figs/ reference images: SS proposes a wide top_n, the
# info_intensity filter keeps mid-sized / edge-rich / textured boxes, then the
# challenger randomly subsamples sample_k regions per roll and feeds them to a
# multi-turn image_zoom_in_tool loop. Mirrors run_tool_zoom_in_e2e.bash; kept
# separate because the recall-heavy proposer/filter and per-roll sampling have
# their own knobs.
#
# Serve the model first:
#   bash examples/visual_rzero/scripts/serve_qwen3_vl.sh
# (config: examples/visual_rzero/configs/serve_qwen3_vl_4b.yaml; port 30000)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
cd "$REPO_ROOT"

# --- candidates -----------------------------------------------------------
proposer=selective_search
# Cast a wide net at the SS stage; info_intensity will trim it down.
proposer_kwargs='{"mode": "fast", "top_n": 128}'
filter=info_intensity
# Defaults mirror the notebook's `info_intensity` pipeline; tighten/loosen
# `min_edge_density` and `min_grad_var` for stricter/looser filtering.
filter_kwargs='{"min_area_frac": 0.005, "max_area_frac": 0.5, "min_edge_density": 0.04, "min_grad_var": 50.0, "nms_iou_thresh": 0.4}'
challenger=tool_zoom_in_sample
# tool_zoom_in_sample knobs:
#   sample_k           -- # of bboxes randomly sampled and shown to the model
#                         per roll (each roll picks a fresh subset).
#   max_turns          -- hard cap on tool_call <-> tool_response cycles.
#   max_tokens         -- per-turn budget; bumped vs naive since tool-use
#                         responses contain reasoning + JSON tool calls.
#   include_proposals  -- list bbox hints (in 0-1000 scale) in the first
#                         user turn; flip to false for an unguided baseline.
challenger_kwargs='{"temperature": 1.0, "max_turns": 10, "max_tokens": 4096, "include_proposals": true, "sample_k": 4}'
n_rolls=4

# --- server ---------------------------------------------------------------
model_name=Qwen3-VL-4B-Instruct
api_url=http://127.0.0.1:30000/v1
api_key=EMPTY

# --- paths ----------------------------------------------------------------
exp_dir=examples/visual_rzero/exps/challenger_explore
image_root=examples/visual_rzero/exps/figs
run_name=${challenger}__${proposer}__${filter}
work_dir=$exp_dir/results/e2e_info_intensity_sample/$run_name
mkdir -p "$work_dir"

# Enumerate every image in figs/ as the input set.
sample_images=$work_dir/sample_images.jsonl
python - "$image_root" "$sample_images" <<'PY'
import json, os, sys
src_dir, dst = sys.argv[1], sys.argv[2]
exts = {".jpg", ".jpeg", ".png", ".webp"}
imgs = sorted(
    f for f in os.listdir(src_dir)
    if os.path.splitext(f)[1].lower() in exts
)
with open(dst, "w") as f:
    for img in imgs:
        f.write(json.dumps({"image": img}) + "\n")
print(f"[sample_images] wrote {len(imgs)} -> {dst}")
PY

echo "[run_info_intensity_sample_e2e] generating MCQs (info_intensity + sampled tool-use loop)..."
python $exp_dir/run_challenger.py \
    --images_jsonl "$sample_images" \
    --image_root "$image_root" \
    --proposer "$proposer" \
    --proposer_kwargs "$proposer_kwargs" \
    --filter "$filter" \
    --filter_kwargs "$filter_kwargs" \
    --challenger "$challenger" \
    --challenger_kwargs "$challenger_kwargs" \
    --api_url $api_url \
    --api_key $api_key \
    --eval_model_name $model_name \
    --save_path "$work_dir" \
    --num_workers 32 \
    --n_rolls $n_rolls

echo "[run_info_intensity_sample_e2e] running Solver..."
python $exp_dir/eval_solver.py \
    --model_name $model_name \
    --api_key $api_key \
    --api_url $api_url \
    --eval_model_name $model_name \
    --questions_path "$work_dir/mcq_questions.jsonl" \
    --image_root "$image_root" \
    --save_path "$work_dir" \
    --n_samples 8 \
    --temperature 1.0 \
    --modes both \
    --num_workers 64

# eval_solver.py nests output under <save_path>/<model_name>/.
responses_dir=$work_dir/$model_name

echo "[run_info_intensity_sample_e2e] computing metrics..."
python $exp_dir/compute_metrics.py \
    --responses_dir $responses_dir \
    --save_path $responses_dir
