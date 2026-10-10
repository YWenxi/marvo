model_name=Qwen3-VL-4B-Instruct
api_key=EMPTY
api_url=http://127.0.0.1:30000/v1
vstar_bench_path=/root/slime-rzero/datasets/vstar_bench
save_path=/root/slime-rzero/examples/visual_rzero/eval/vstar/results
eval_model_name=$model_name
repetition_penalty=1.05
temperature=0.0
num_workers=64

# Proper V* regime: prompts come from test_questions.jsonl (shuffled options +
# explicit label letter), not from the per-image *.json files where options[0]
# is always correct. See examples/r_zero_thinking_with_images/eval/vstar/eval_vstar.py.
#
# Qwen3-VL-specific: bbox_2d is emitted in relative coordinates (0-1000) and
# cropped images are smart-resized with factor=32. See
# eval_vstar_think_with_images_qwen3_vl.py.
python examples/visual_rzero/eval/vstar/eval_vstar_think_with_images_qwen3_vl.py \
    --model_name $model_name \
    --api_key $api_key \
    --api_url $api_url \
    --vstar_bench_path $vstar_bench_path \
    --save_path $save_path \
    --eval_model_name ${eval_model_name} \
    --repetition_penalty $repetition_penalty \
    --temperature $temperature \
    --num_workers $num_workers

python examples/visual_rzero/eval/vstar/check_multiple_choices.py $save_path

# The direct-answer eval has no model-specific image handling, so we reuse
# the qwen2.5-vl script for Qwen3-VL as well.
python examples/visual_rzero/eval/vstar/eval_vstar_direct_qwen2_5_vl.py \
    --model_name $model_name \
    --api_key $api_key \
    --api_url $api_url \
    --vstar_bench_path $vstar_bench_path \
    --save_path $save_path \
    --eval_model_name ${eval_model_name} \
    --repetition_penalty $repetition_penalty \
    --temperature $temperature \
    --num_workers $num_workers

python examples/visual_rzero/eval/vstar/check_multiple_choices.py $save_path
