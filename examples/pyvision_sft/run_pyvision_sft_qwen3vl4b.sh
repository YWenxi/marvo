#!/bin/bash
# SFT Qwen3-VL-4B-Instruct on PyVision-Image-SFT-Data (agentic tool-use episodes).
#
# Adapted from examples/geo3k_vlm/run_geo3k_vlm_sft.sh with repo-specific fixes:
#   * custom rollout slime.rollout.sft_rollout_vlm (stock sft_rollout is
#     text-only; upstream's get_loss_mask_with_multimodal_alignment misaligns
#     when images appear in mid-conversation turns, which PyVision episodes do)
#   * NO --use-dynamic-batch-size: dynamic packing poisons VLM gradients
#     (exps/REPORT_dynamic_batching_vlm_logprob.md)
#   * NO --apply-chat-template (upstream fix 887fba11): the rollout renders
#     the template itself after the Dataset splices image content parts
#   * local model + pre-converted parquet (examples/pyvision_sft/prep_data.py)
#
# Run:
#   WANDB_MODE=online WANDB_API_KEY=$WANDB_API_KEY bash examples/pyvision_sft/run_pyvision_sft_qwen3vl4b.sh

set -ex

NUM_GPUS=${SLIME_SCRIPT_NUM_GPUS:-8}
MODEL_DIR=/root/slime-rzero/pretrained_models/Qwen3-VL-4B-Instruct
PARQUET=/root/slime-rzero/datasets/PyVision-Image-SFT-Data/train_qwen3vl.parquet
SAVE_DIR=${SAVE_DIR:-/root/slime-rzero/checkpoints/pyvision-sft-qwen3vl-4b}
SLIME_DIR=/root/slime-rzero

# Cleanup stale processes (repo convention: pkill for our own runs)
pkill -9 sglang || true
sleep 3
ray stop --force || true
pkill -9 ray || true
pkill -9 slime || true
pkill -9 redis || true
sleep 3

export PYTHONBUFFERED=16

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
HAS_NVLINK=$([ "$NVLINK_COUNT" -gt 0 ] && echo 1 || echo 0)
echo "HAS_NVLINK: $HAS_NVLINK"

CKPT_ARGS=(
   --hf-checkpoint ${MODEL_DIR}
   --load ${MODEL_DIR}
   --save ${SAVE_DIR}
   --save-interval 100
)

SFT_ARGS=(
   --rollout-function-path slime.rollout.sft_rollout_vlm.generate_rollout
   --prompt-data ${PARQUET}
   --input-key messages
   --rollout-shuffle
   --num-epoch 1
   --rollout-batch-size 16
   --global-batch-size 16

   --loss-type sft_loss
   --loss-mask-type qwen3
   --calculate-per-token-loss
   --disable-compute-advantages-and-returns
   --debug-train-only
)

# required for vlm datasets: splice <image> placeholders with the images column
MULTIMODAL_KEYS='{"image": "images"}'

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-5
   --lr-decay-style cosine
   --min-lr 1e-6
   --lr-warmup-fraction 0.1
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.95
)

if [ -n "$WANDB_API_KEY" ]; then
    WANDB_ARGS=(
        --use-wandb
        --wandb-project slime-pyvision-sft
        --wandb-group qwen3-vl-4b-megatron
        --wandb-key ${WANDB_API_KEY}
        --disable-wandb-random-suffix
    )
else
    WANDB_ARGS=()
fi

BACKEND_ARGS=(
   --train-backend megatron
   --tensor-model-parallel-size 4
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
   --seq-length 16384
   --micro-batch-size 1
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
   --megatron-to-hf-mode bridge
)

# Qwen3-VL-4B text config; VL models require rotary-base 5000000
MODEL_ARGS_ROTARY_BASE=5000000 source "${SLIME_DIR}/scripts/models/qwen3-4B.sh"

if [ -z "$SLIME_SCRIPT_EXTERNAL_RAY" ] || [ "$SLIME_SCRIPT_EXTERNAL_RAY" = "0" ]; then
   # RZ2-SECURITY: loopback Ray only (this box has a run_shell intrusion
   # history via public GCS). PYTHONPATH must include the repo BEFORE
   # `ray start` so sitecustomize.py's resolve_ip_for_localhost identity
   # patch is active in the CLI itself; otherwise Ray 2.53 promotes
   # 127.0.0.1 to the outward IP. Force MASTER_ADDR loopback too.
   export PYTHONPATH="/root/slime-rzero:${PYTHONPATH}"
   export MASTER_ADDR="127.0.0.1"
   export no_proxy="127.0.0.1,${MASTER_ADDR}"
   ray start --head --node-ip-address 127.0.0.1 --num-gpus ${NUM_GPUS} --disable-usage-stats --dashboard-host=127.0.0.1 --dashboard-port=8265
fi

# PYTHONPATH ordering: repo FIRST so sitecustomize.py (loopback-ray identity
# patch) is imported in every driver/worker — with only Megatron-LM here the
# workers promote the GCS address to the public IP and hang connecting.
RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"/root/slime-rzero:/root/Megatron-LM/\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"PYTORCH_CUDA_ALLOC_CONF\": \"expandable_segments:True\",
    \"SLIME_FREEZE_VISION_MODEL\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\"
  }
}"

ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 train_async.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node ${NUM_GPUS} \
   --multimodal-keys "${MULTIMODAL_KEYS}" \
   ${MODEL_ARGS[@]} \
   ${CKPT_ARGS[@]} \
   ${SFT_ARGS[@]} \
   ${OPTIMIZER_ARGS[@]} \
   ${WANDB_ARGS[@]} \
   ${BACKEND_ARGS[@]}
