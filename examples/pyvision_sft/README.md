# PyVision SFT for Qwen3-VL-4B-Instruct

SFT `pretrained_models/Qwen3-VL-4B-Instruct` on
`datasets/PyVision-Image-SFT-Data` (6,880 agentic tool-use episodes, 22k
interleaved images — the data that produced PyVision-Image-7B-SFT).

## Pieces

| file | role |
|---|---|
| `prep_data.py` | ShareGPT JSON -> parquet: role map (`human->user`, `gpt->assistant`, `observation->user`), `file://` image URIs, exact per-image Qwen3-VL token counts (smart_resize), over-length filter |
| `slime/rollout/sft_rollout_vlm.py` | VLM SFT rollout: runs the processor (expanded `<|image_pad|>`, `pixel_values`/`image_grid_thw` into `multimodal_train_inputs`), exact loss-mask alignment for images in ANY turn |
| `run_pyvision_sft_qwen3vl4b.sh` | megatron launch (TP4, no dynamic packing, no `--apply-chat-template`) |
| `test_sft_rollout_offline.py` | GPU-free end-to-end check of loader + rollout (token/mask/grid alignment, supervised spans = assistant turns only) |

## Why not the stock recipe

`examples/geo3k_vlm/run_geo3k_vlm_sft.sh` almost works, but for this dataset:

1. `slime.rollout.sft_rollout` is text-only — never runs the processor, so no
   `multimodal_train_inputs` reach training.
2. The Qwen3-VL chat template **silently drops `observation` turns** (and any
   image they carry). Roles must be mapped in data prep.
3. Upstream's `get_loss_mask_with_multimodal_alignment` left-pads the text
   mask by the image-token surplus — wrong when images appear in
   mid-conversation observation/user turns (PyVision episodes do exactly
   that). `sft_rollout_vlm` aligns per-token instead.
4. `--use-dynamic-batch-size` poisons VLM gradients
   (`exps/REPORT_dynamic_batching_vlm_logprob.md`) — removed.
5. Image token counts are NOT estimable from text length (InfoVQA scans hit
   ~6k tokens/image; one sample is 19k tokens total). Prep computes exact
   counts; `--seq-length 30720` covers everything (1 sample dropped).

## Run

```bash
python3 examples/pyvision_sft/prep_data.py \
  --json datasets/PyVision-Image-SFT-Data/pyvision_image_sft_data.json \
  --image-root datasets/PyVision-Image-SFT-Data/images \
  --out datasets/PyVision-Image-SFT-Data/train_qwen3vl.parquet \
  --max-est-tokens 29000

python3 examples/pyvision_sft/test_sft_rollout_offline.py   # sanity, no GPU

WANDB_MODE=offline bash examples/pyvision_sft/run_pyvision_sft_qwen3vl4b.sh
```

6,879 rows, global batch 128 -> 53 steps/epoch, 3 epochs. Checkpoints under
`checkpoints/pyvision-sft-qwen3vl-4b` (megatron dist format; export to HF with
`slime/backends/megatron_utils/megatron_to_hf`).
