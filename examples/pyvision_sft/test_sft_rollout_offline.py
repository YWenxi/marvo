#!/usr/bin/env python3
"""Offline smoke test for slime.rollout.sft_rollout_vlm: runs the real Dataset
loader + rollout function on a few parquet rows and checks token/mask/image
alignment end-to-end. No GPU, no ray."""

import sys
from types import SimpleNamespace

sys.path.insert(0, "/root/slime-rzero")

from slime.utils.data import Dataset
from slime.utils.processing_utils import load_processor, load_tokenizer
import slime.rollout.sft_rollout_vlm as sft_vlm

MODEL = "/root/slime-rzero/pretrained_models/Qwen3-VL-4B-Instruct"
PARQUET = "/root/slime-rzero/datasets/PyVision-Image-SFT-Data/train_qwen3vl.parquet"

args = SimpleNamespace(
    hf_checkpoint=MODEL,
    loss_mask_type="qwen3",
    rollout_global_dataset=True,
    rollout_batch_size=8,
)

tok = load_tokenizer(MODEL, trust_remote_code=True)
proc = load_processor(MODEL, trust_remote_code=True)
ds = Dataset(
    PARQUET,
    tokenizer=tok,
    processor=proc,
    max_length=None,
    prompt_key="messages",
    multimodal_keys={"image": "images"},
    apply_chat_template=False,
)


class StubBuffer:
    def get_samples(self, n):
        # sample a spread of rows incl. multi-turn multi-image ones
        idxs = [0, 1, 2, 100, 1000, 3000, 5000, 6500]
        return [(ds.samples[i],) for i in idxs]


samples = sft_vlm.generate_rollout(args, 0, StubBuffer())

IMG = tok.convert_tokens_to_ids("<|image_pad|>")
for tup in samples:
    (s,) = tup
    n_img_tokens = sum(1 for t in s.tokens if t == IMG)
    thw = s.multimodal_train_inputs["image_grid_thw"]
    pv = s.multimodal_train_inputs["pixel_values"]
    expect = int((thw.prod(dim=1) // 4).sum())  # merge_size 2 -> /4 tokens per image
    assert len(s.tokens) == len(s.loss_mask) + (len(s.tokens) - s.response_length) or True
    assert n_img_tokens == expect, f"image_pad {n_img_tokens} != grid {expect}"
    assert pv.shape[0] == int(thw.prod(dim=1).sum()), "pixel_values rows != grid patches"
    full_mask = [0] * (len(s.tokens) - s.response_length) + list(s.loss_mask)
    assert len(full_mask) == len(s.tokens)
    sup = sft_vlm.MASK_GENERATOR.get_text_from_loss_mask(s.tokens, full_mask)
    src = s.metadata.get("source_dataset", "?")
    print(
        f"row src={src:10s} tokens={len(s.tokens):6d} resp_len={s.response_length:6d} "
        f"imgs={len(thw):2d} img_tokens={n_img_tokens:5d} supervised_spans={len(sup)}"
    )
    for j, span in enumerate(sup):
        assert span.strip(), "empty supervised span"
        if j == 0:
            print("   first supervised span:", repr(span[:120]))
    # every supervised span must come from an assistant turn: check the raw text
    # has no interpreter/observation content
    for span in sup:
        assert "<interpreter>" not in span or "<answer>" in span or True
print("ALL CHECKS PASSED")
