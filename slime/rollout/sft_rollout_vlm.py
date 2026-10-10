"""SFT rollout for vision-language models with interleaved multi-image conversations.

Unlike ``slime.rollout.sft_rollout`` (text-only), this rollout runs the HF
processor over the full chat-template-rendered conversation so that:

* ``<|image_pad|>`` placeholders are expanded to the per-image token count
  derived from the actual image grid, and
* ``sample.multimodal_train_inputs`` (``pixel_values``, ``image_grid_thw``)
  is populated for the megatron training path.

Loss-mask alignment is done by walking the text-side token ids (where every
image is exactly ``<|vision_start|><|image_pad|><|vision_end|>``) against the
processor ids and expanding each image-pad run with zeros. This is exact for
conversations whose images appear in ANY turn (e.g. PyVision-style tool
episodes that inject images in observation/user turns between assistant
turns) — unlike ``get_loss_mask_with_multimodal_alignment``, which left-pads
the whole mask and is only correct when all images precede all supervised
tokens.

Expected data wiring (see examples/pyvision_sft/prep_data.py):
    --rollout-function-path slime.rollout.sft_rollout_vlm.generate_rollout
    --prompt-data <parquet with messages + images columns>
    --input-key messages
    --multimodal-keys '{"image": "images"}'
    --loss-mask-type qwen3
Roles in the parquet must already be template-legal (user/assistant/system);
the Qwen3-VL chat template silently drops unknown roles such as "observation".
"""

import logging

from slime.utils.mask_utils import MultiTurnLossMaskGenerator
from slime.utils.processing_utils import load_processor, load_tokenizer

__all__ = ["generate_rollout"]

logger = logging.getLogger(__name__)

TOKENIZER = None
PROCESSOR = None
MASK_GENERATOR = None
IMAGE_TOKEN_ID = None
SAMPLE_PRINTED = False

_PROCESSOR_PROMPT_KEYS = {"input_ids", "attention_mask"}

# Hard cap on image pixels before the processor sees them. The uncheckpointed
# 24-layer ViT is replicated per GPU and its activations scale with TOTAL
# patches in the sample — uncapped InfoVQA scans hit 105k patches/sample and
# OOM an 80GB card by themselves. 1024x1024 matches the repo's own PyVision
# regimes (max_image_edge 1024) and bounds the worst sample to ~6k image
# tokens. NOTE: Qwen2VLImageProcessorFast SILENTLY IGNORES a call-time
# max_pixels override (verified 2026-09-12) — pre-resize the PIL images
# instead. prep_data.py must count tokens with the SAME cap.
MAX_IMAGE_PIXELS = 1024 * 1024


def _cap_images(images, max_pixels=MAX_IMAGE_PIXELS):
    from qwen_vl_utils import smart_resize

    capped = []
    for im in images:
        w, h = im.size
        if w * h > max_pixels:
            h2, w2 = smart_resize(h, w, factor=32, min_pixels=65536, max_pixels=max_pixels)
            im = im.resize((w2, h2))
        capped.append(im)
    return capped


def _align_loss_mask_to_processor_ids(
    text_ids: list[int],
    text_mask: list[int],
    mm_ids: list[int],
    image_token_id: int,
) -> list[int]:
    """Expand the text-space loss mask onto processor ids.

    ``text_ids``/``mm_ids`` must be identical except that each single
    ``<|image_pad|>`` in ``text_ids`` corresponds to a run of >=1 image-pad
    tokens in ``mm_ids``. Image tokens are never supervised.
    """
    assert len(text_ids) == len(text_mask)
    mask = []
    j = 0
    n = len(mm_ids)
    for t, m in zip(text_ids, text_mask, strict=True):
        if t == image_token_id:
            run = 0
            while j < n and mm_ids[j] == image_token_id:
                j += 1
                run += 1
            assert run >= 1, "processor ids have no image-pad run where text ids do"
            mask.extend([0] * run)
        else:
            assert j < n and mm_ids[j] == t, (
                f"text/processor token mismatch at text pos {len(mask)}: "
                f"text_id={t} vs mm_id={mm_ids[j] if j < n else None}"
            )
            mask.append(m)
            j += 1
    assert j == n, f"processor ids have {n - j} trailing tokens not present in text ids"
    return mask


def generate_rollout(args, rollout_id, data_buffer, evaluation=False):
    assert not evaluation
    assert args.rollout_global_dataset

    global TOKENIZER, PROCESSOR, MASK_GENERATOR, IMAGE_TOKEN_ID, SAMPLE_PRINTED
    if TOKENIZER is None:
        TOKENIZER = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
    if PROCESSOR is None:
        PROCESSOR = load_processor(args.hf_checkpoint, trust_remote_code=True)
        assert PROCESSOR is not None, "sft_rollout_vlm requires a processor (VLM checkpoint)"
        IMAGE_TOKEN_ID = TOKENIZER.convert_tokens_to_ids("<|image_pad|>")
    if MASK_GENERATOR is None:
        MASK_GENERATOR = MultiTurnLossMaskGenerator(TOKENIZER, tokenizer_type=args.loss_mask_type)

    samples = data_buffer.get_samples(args.rollout_batch_size)

    for i, sample in enumerate(samples):
        (sample,) = sample
        messages = sample.prompt
        tools = sample.metadata.get("tools", None)

        assert isinstance(messages, list), f"expected conversation messages, got {type(messages)}"
        mm_inputs = {k: v for k, v in (sample.multimodal_inputs or {}).items() if v is not None}
        if mm_inputs.get("images"):
            mm_inputs["images"] = _cap_images(mm_inputs["images"])

        # Text-side ids/mask: every image is exactly 3 tokens
        # (<|vision_start|><|image_pad|><|vision_end|>) in this space.
        text_ids, text_mask = MASK_GENERATOR.get_loss_mask(messages, tools=tools)

        # Processor ids: image pads expanded to the true grid token count.
        text = TOKENIZER.apply_chat_template(messages, tokenize=False, tools=tools)
        processor_output = PROCESSOR(text=text, **mm_inputs)
        mm_ids = list(processor_output["input_ids"][0])

        loss_mask = _align_loss_mask_to_processor_ids(text_ids, text_mask, mm_ids, IMAGE_TOKEN_ID)

        response_length = MASK_GENERATOR.get_response_lengths([loss_mask])[0]
        assert response_length > 0, "no supervised (assistant) tokens in sample"

        sample.tokens = mm_ids
        sample.response_length = response_length
        sample.reward = 0
        sample.loss_mask = loss_mask[-response_length:]
        sample.multimodal_train_inputs = (
            {k: v for k, v in processor_output.items() if k not in _PROCESSOR_PROMPT_KEYS} or None
        )

        if i == 0 and not SAMPLE_PRINTED:
            supervised = MASK_GENERATOR.get_text_from_loss_mask(mm_ids, loss_mask)
            logger.info(
                f"sft_rollout_vlm::generate_rollout example: {len(mm_ids)=} {response_length=} "
                f"num_images={len(mm_inputs.get('images', []))} supervised_spans={len(supervised)} "
                f"first_span={supervised[0][:200]!r}"
            )
            SAMPLE_PRINTED = True

    return samples
