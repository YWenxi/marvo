#!/usr/bin/env bash
# End-to-end Challenger smoke test on the figs/ reference images:
# generate MCQs, run Solver, compute metrics.
# Swap a candidate by editing proposer= / filter= / challenger= below.
#
# Serve the model first:
#   bash examples/visual_rzero/scripts/serve_qwen3_vl.sh
# (config: examples/visual_rzero/configs/serve_qwen3_vl_4b.yaml; port 30000)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
cd "$REPO_ROOT"

# --- candidates -----------------------------------------------------------
proposer=selective_search
proposer_kwargs='{"mode": "fast", "top_n": 8}'
filter=passthrough
filter_kwargs='{}'
# Choose one of:
#   'naive'                    -- one VLM call, no proposal hint
#   'naive_proposal_in_prompt' -- one VLM call, bboxes listed in prompt
#   'tool_zoom_in'             -- multi-turn loop with image_zoom_in_tool
challenger=naive
# tool_zoom_in extras: max_turns (default 8), include_proposals (default true).
challenger_kwargs='{"temperature": 1.0}'
n_rolls=4

# --- server ---------------------------------------------------------------
model_name=Qwen3-VL-4B-Instruct
api_url=http://127.0.0.1:30000/v1
api_key=EMPTY

# --- paths ----------------------------------------------------------------
exp_dir=examples/visual_rzero/exps/challenger_explore
image_root=examples/visual_rzero/exps/figs
run_name=${challenger}__${proposer}__${filter}
work_dir=$exp_dir/results/e2e_naive/$run_name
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

echo "[run_naive_e2e] generating MCQs..."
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
    --num_workers 4 \
    --n_rolls $n_rolls

echo "[run_naive_e2e] running Solver..."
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
    --num_workers 32

# eval_solver.py nests output under <save_path>/<model_name>/.
responses_dir=$work_dir/$model_name

echo "[run_naive_e2e] computing metrics..."
python $exp_dir/compute_metrics.py \
    --responses_dir $responses_dir \
    --save_path $responses_dir
