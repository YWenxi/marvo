#!/usr/bin/env bash
# A test run for eval_solver.py + compute_metrics.py on the V* benchmark using
# Qwen3-VL-4B-Instruct.
#
# please serve the model first using
#   bash examples/visual_rzero/scripts/serve_qwen3_vl.sh
# (config: examples/visual_rzero/configs/serve_qwen3_vl_4b.yaml; port 30000)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
cd "$REPO_ROOT"

model_name=Qwen3-VL-4B-Instruct
api_url=http://127.0.0.1:30000/v1
api_key=EMPTY

vstar_bench_path=datasets/vstar_bench
exp_dir=examples/visual_rzero/exps/challenger_explore
work_dir=$exp_dir/results/test_vstar
mkdir -p "$work_dir"

python $exp_dir/eval_solver.py \
    --model_name $model_name \
    --api_key $api_key \
    --api_url $api_url \
    --eval_model_name $model_name \
    --questions_path $vstar_bench_path/test_questions.jsonl \
    --image_root $vstar_bench_path \
    --save_path $work_dir \
    --n_samples 8 \
    --temperature 1.0 \
    --modes both \
    --num_workers 64

# eval_solver.py nests its output under <save_path>/<model_name>/.
responses_dir=$work_dir/$model_name

python $exp_dir/compute_metrics.py \
    --responses_dir $responses_dir \
    --save_path $responses_dir
