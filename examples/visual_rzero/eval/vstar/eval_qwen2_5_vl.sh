model_name=Qwen2.5-VL-7B-Instruct
api_key=EMPTY
api_url=http://127.0.0.1:30000/v1
vstar_bench_path=/root/slime-rzero/datasets/vstar_bench
save_path=/root/slime-rzero/examples/visual_rzero/eval/vstar/results
eval_model_name=Qwen2.5-VL-7B-Instruct
num_workers=32

# Proper V* regime: prompts come from test_questions.jsonl (shuffled options +
# explicit label letter), not from the per-image *.json files where options[0]
# is always correct. See examples/visual_rzero/eval/vstar/eval_vstar.py.
python examples/visual_rzero/eval/vstar/eval_vstar_think_with_images_qwen2_5_vl.py \
    --model_name $model_name \
    --api_key $api_key \
    --api_url $api_url \
    --vstar_bench_path $vstar_bench_path \
    --save_path $save_path \
    --eval_model_name ${eval_model_name} \
    --num_workers $num_workers

python examples/visual_rzero/eval/vstar/check_multiple_choices.py $save_path

python examples/visual_rzero/eval/vstar/eval_vstar_direct_qwen2_5_vl.py \
    --model_name $model_name \
    --api_key $api_key \
    --api_url $api_url \
    --vstar_bench_path $vstar_bench_path \
    --save_path $save_path \
    --eval_model_name ${eval_model_name} \
    --num_workers $num_workers

python examples/visual_rzero/eval/vstar/check_multiple_choices.py $save_path