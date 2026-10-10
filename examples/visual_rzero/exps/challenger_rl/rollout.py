"""Dedicated multi-turn rollout for the tool-using Challenger.

Wired via
``--custom-generate-function-path examples.visual_rzero.exps.challenger_rl.rollout.generate``.

The tool challengers (``tool_zoom_in`` / ``tool_zoom_in_sample`` /
``tool_zoom_in_free``) are the *policy*: at training time they must run the
``image_zoom_in_tool`` loop themselves, and every generated token across turns
is part of the GRPO trajectory. This function drives that loop:

    turn 0: prompt (system + first user turn, baked by data_prep) -> model turn
    if the model emitted <tool_call>{... "bbox_2d": [...] ...}</tool_call>:
        crop the *original* image to that bbox, feed it back as a
        <tool_response> user turn, and let the model continue (loop)
    else: the model committed to the final MCQ -> stop

Model-generated tokens get ``loss_mask = 1``; injected observation (tool
response) tokens get ``loss_mask = 0`` so we never train on them.

The token/image/loss-mask bookkeeping mirrors the generic VLM multi-turn
rollout in ``examples/geo3k_vlm_multi_turn/rollout.py``; the only
challenger-specific logic is the ``<tool_call>`` parse + crop. The reward
(``reward.py``) reads the final committing turn from
``sample.metadata["final_mcq_raw"]`` so an intermediate turn's JSON cannot
shadow the final MCQ.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import torch

from slime.rollout.sglang_rollout import GenerateState
from slime.utils.http_utils import post
from slime.utils.processing_utils import encode_image_for_rollout_engine
from slime.utils.types import Sample

from examples.visual_rzero.exps import vlm_family as _vlm
from examples.visual_rzero.exps.challenger_explore.challenger import _ZOOM_IN_USER_REMINDER

logger = logging.getLogger(__name__)

# Policy family cache: resolved once per (explicit flag, checkpoint) pair. The
# policy's family decides how ITS tool-call bboxes are interpreted and how
# crops are resized before being fed back.
_FAMILY_CACHE: dict[tuple, _vlm.VLMFamily] = {}


def resolve_policy_family(args: Any) -> _vlm.VLMFamily:
    """The trained policy's VLM family: --model-family when given, else
    auto-detected from --hf-checkpoint's config.json model_type."""
    explicit = getattr(args, "model_family", None)
    key = (explicit, getattr(args, "hf_checkpoint", None))
    if key not in _FAMILY_CACHE:
        if explicit:
            _FAMILY_CACHE[key] = _vlm.get_family(explicit)
        else:
            _FAMILY_CACHE[key] = _vlm.detect_family_from_hf(args.hf_checkpoint)
    return _FAMILY_CACHE[key]

_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", flags=re.DOTALL)

# Dummy preamble used to measure (and trim) the chat-template's system header so
# only an observation turn's tokens are appended. Mirrors the geo3k rollout.
_DUMMY_MESSAGES = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "I am a user."},
]


# --- tool-call parsing --------------------------------------------------------
def _extract_tool_bboxes(raw: str) -> list[list[float]]:
    """Return the ``bbox_2d`` of every ``<tool_call>`` in ``raw``, in order.

    The model may emit several ``image_zoom_in_tool`` calls in a single turn
    (parallel tool calls); we crop and feed back all of them in one
    ``<tool_response>`` so the model actually sees every region it asked for.
    Malformed individual calls are skipped (and logged). An empty list means
    "no usable tool call" -- the caller treats that as the model committing to a
    final MCQ.
    """
    bboxes: list[list[float]] = []
    for match in _TOOL_CALL_RE.finditer(raw):
        try:
            call = json.loads(match.group(1).strip())
            bbox = call["arguments"]["bbox_2d"]
        except Exception as e:
            logger.warning("challenger_rl.rollout: malformed tool_call (%s); skipping", e)
            continue
        if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
            logger.warning("challenger_rl.rollout: bbox_2d malformed %r; skipping", bbox)
            continue
        bboxes.append(list(bbox))
    return bboxes


def _tool_response_message(crops: list, reminder: str = _ZOOM_IN_USER_REMINDER) -> dict:
    """Build the user turn replying to one assistant turn's tool calls.

    Each crop gets its own ``<tool_response>...</tool_response>`` block, paired
    1:1 with the ``<tool_call>`` it answers, so N parallel tool calls produce N
    tool responses in the single following user turn. The workflow ``reminder``
    is appended once at the end (default: the standard zoom-loop reminder).
    """
    content: list[dict] = []
    for crop in crops:
        content.append({"type": "text", "text": "<tool_response>"})
        content.append({"type": "image", "image": crop})
        content.append({"type": "text", "text": "</tool_response>"})
    content.append({"type": "text", "text": reminder})
    return {"role": "user", "content": content}


# --- VLM token/image bookkeeping (mirrors geo3k rollout) ----------------------
def _prepare_initial_inputs(sample: Sample, processor, tokenizer):
    if processor:
        processor_output = processor(text=sample.prompt, **(sample.multimodal_inputs or {}))
        prompt_ids = processor_output["input_ids"][0]
        sample.multimodal_train_inputs = {
            k: v for k, v in processor_output.items() if k not in ["input_ids", "attention_mask"]
        } or None
    else:
        prompt_ids = tokenizer.encode(sample.prompt, add_special_tokens=False)

    image_data = []
    if sample.multimodal_inputs and sample.multimodal_inputs.get("images"):
        image_data = [encode_image_for_rollout_engine(img) for img in sample.multimodal_inputs["images"]]
    return prompt_ids, image_data, sample.multimodal_train_inputs


def _encode_observation(tokenizer, processor, message: dict, apply_chat_template: bool, apply_kwargs: dict | None):
    """Encode one observation turn; trim the chat-template system preamble so
    only the observation's tokens (and the following assistant header) remain."""
    apply_kwargs = apply_kwargs or {}
    trim_length = 0
    if apply_chat_template:
        dummy_prompt = tokenizer.apply_chat_template(
            _DUMMY_MESSAGES, tokenize=False, add_generation_prompt=False, **apply_kwargs
        )
        formatted_prompt = tokenizer.apply_chat_template(
            _DUMMY_MESSAGES + [message], tokenize=False, add_generation_prompt=True, **apply_kwargs
        )
        trim_length = len(tokenizer.encode(dummy_prompt, add_special_tokens=False))
    else:
        formatted_prompt = [message]

    multimodal_inputs = None
    multimodal_train_inputs = None
    if processor:
        from qwen_vl_utils import process_vision_info

        images, videos = process_vision_info([message])
        multimodal_inputs = {"images": images, "videos": videos}
        processor_output = processor(text=formatted_prompt, **multimodal_inputs)
        obs_ids = processor_output["input_ids"][0]
        multimodal_train_inputs = {
            k: v for k, v in processor_output.items() if k not in ["input_ids", "attention_mask"]
        } or None
    else:
        obs_ids = tokenizer.encode(formatted_prompt, add_special_tokens=False)

    if trim_length:
        obs_ids = obs_ids[trim_length:]
    bos_id = tokenizer.bos_token_id
    if bos_id is not None and len(obs_ids) and obs_ids[0] == bos_id:
        obs_ids = obs_ids[1:]

    image_data = []
    if multimodal_inputs and multimodal_inputs.get("images"):
        image_data = [encode_image_for_rollout_engine(img) for img in multimodal_inputs["images"]]
    return obs_ids, image_data, multimodal_inputs, multimodal_train_inputs


def _merge_multimodal_train_inputs(chunks: list[dict | None]) -> dict | None:
    """Concat per-turn multimodal_train_inputs (tensor fields only)."""
    values_by_key: dict[str, list] = {}
    for chunk in chunks:
        if not chunk:
            continue
        for key, val in chunk.items():
            if val is None:
                continue
            values_by_key.setdefault(key, []).append(val)
    merged = {}
    for key, values in values_by_key.items():
        if all(isinstance(v, torch.Tensor) for v in values):
            merged[key] = torch.cat(values, dim=0)
    return merged or None


def _merge_obs_multimodal_inputs(sample: Sample, obs_multimodal_inputs: dict | None) -> None:
    if not obs_multimodal_inputs:
        return
    if not sample.multimodal_inputs:
        sample.multimodal_inputs = obs_multimodal_inputs
        return
    for key, val in obs_multimodal_inputs.items():
        if val is None:
            continue
        cur = sample.multimodal_inputs.get(key)
        if isinstance(cur, list) and isinstance(val, list):
            cur.extend(val)
        else:
            sample.multimodal_inputs[key] = val


def _append(sample: Sample, response_tokens: list[int], new_tokens: list[int], logprobs, loss_mask_val: int) -> None:
    sample.tokens.extend(new_tokens)
    response_tokens.extend(new_tokens)
    sample.loss_mask.extend([loss_mask_val] * len(new_tokens))
    sample.rollout_log_probs.extend(logprobs)
    sample.response_length = len(response_tokens)


async def _inference_step(url: str, tokens: list[int], sampling_params: dict, image_data: list):
    payload = {"input_ids": tokens, "sampling_params": sampling_params, "return_logprob": True}
    if image_data:
        payload["image_data"] = image_data
    output = await post(url, payload)
    meta = output["meta_info"]
    if "output_token_logprobs" in meta:
        new_tokens = [item[1] for item in meta["output_token_logprobs"]]
        new_logprobs = [item[0] for item in meta["output_token_logprobs"]]
    else:
        new_tokens, new_logprobs = [], []
    return output["text"], new_tokens, new_logprobs, meta["finish_reason"]["type"]


async def generate(args: Any, sample: Sample, sampling_params) -> Sample:
    """Multi-turn image_zoom_in_tool rollout for the tool-using Challenger."""
    assert not args.partial_rollout, "Partial rollout is not supported for the challenger tool rollout."

    state = GenerateState(args)
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    sampling_params = sampling_params.copy()
    sample.metadata = sample.metadata or {}
    family = resolve_policy_family(args)

    prompt_ids, image_data, init_mm_train = _prepare_initial_inputs(sample, state.processor, state.tokenizer)
    # The original full image is always index 0; every crop is taken from it
    # (matching challenger_explore, which crops the full image, not prior crops).
    orig_image = None
    if sample.multimodal_inputs and sample.multimodal_inputs.get("images"):
        orig_image = sample.multimodal_inputs["images"][0]

    sample.tokens = list(prompt_ids)
    sample.loss_mask = []
    sample.rollout_log_probs = []
    sample.response_length = 0
    response_tokens: list[int] = []
    mm_train_buffer: list[dict | None] = [init_mm_train] if init_mm_train else []
    num_model_turns = 0  # model generations (incl. the final commit); metrics.py
    num_tool_calls = 0   # zoom-in crops actually fed back; metrics.py

    # Budget caps the whole transcript (prompt + every appended token). Prefer
    # the explicit context cap; fall back to the per-call response cap.
    if getattr(args, "rollout_max_context_len", None) is not None:
        budget = args.rollout_max_context_len - len(sample.tokens)
    else:
        budget = sampling_params.get("max_new_tokens")

    apply_kwargs = getattr(args, "apply_chat_template_kwargs", None)
    max_turns = getattr(args, "challenger_max_turns", 8)

    for turn_idx in range(max_turns):
        if budget is not None:
            if budget <= 0:
                sample.status = Sample.Status.TRUNCATED
                break
            sampling_params["max_new_tokens"] = budget

        text, new_tokens, new_logprobs, finish_type = await _inference_step(
            url, sample.tokens, sampling_params, image_data
        )
        num_model_turns += 1
        _append(sample, response_tokens, new_tokens, new_logprobs, loss_mask_val=1)
        if budget is not None:
            budget -= len(new_tokens)

        if finish_type == "length":
            sample.status = Sample.Status.TRUNCATED
            break
        if finish_type == "abort":
            sample.status = Sample.Status.ABORTED
            break

        bboxes = _extract_tool_bboxes(text)
        if not bboxes or orig_image is None:
            # Model committed to the final MCQ (or no usable tool call / image):
            # stash this turn so the reward parses the right JSON, then stop.
            sample.metadata["final_mcq_raw"] = text
            sample.status = Sample.Status.COMPLETED
            break

        # Crop every region the model requested this turn; skip any individually
        # degenerate bbox (the source guard raises on these) rather than dropping
        # the whole turn. One <tool_response> per surviving crop is fed back.
        crops = []
        for bbox in bboxes:
            try:
                crop, _abs = _vlm.crop_for_zoom_in_tool(orig_image, bbox, family)
            except Exception as e:
                logger.warning("challenger_rl.rollout: crop failed (%s); skipping this bbox", e)
                continue
            crops.append(crop)
        if not crops:
            # Every requested crop was degenerate -- nothing to feed back; end.
            logger.warning("challenger_rl.rollout: no usable crops this turn; ending episode")
            sample.metadata["final_mcq_raw"] = text
            sample.status = Sample.Status.COMPLETED
            break
        num_tool_calls += len(crops)

        # On the last crop feedback before the final generation, families with
        # a finalize nudge (qwen2.5: never commits unprompted) get it instead
        # of the standard reminder; qwen3's nudge is None -> unchanged.
        reminder = _ZOOM_IN_USER_REMINDER
        if family.challenger_finalize_nudge and turn_idx >= max_turns - 2:
            reminder = family.challenger_finalize_nudge
        try:
            obs_ids, obs_image_data, obs_mm_inputs, obs_mm_train = _encode_observation(
                state.tokenizer, state.processor, _tool_response_message(crops, reminder), args.apply_chat_template, apply_kwargs
            )
        except Exception as e:
            # Encoding the crop can still fail (e.g. qwen_vl_utils rejecting an
            # extreme-aspect crop the source guard didn't catch). Treat it like a
            # crop failure -- end this episode gracefully rather than letting it
            # propagate through asyncio.gather and crash the whole rollout.
            logger.warning("challenger_rl.rollout: observation encode failed (%s); ending episode", e)
            sample.metadata["final_mcq_raw"] = text
            sample.status = Sample.Status.COMPLETED
            break
        _append(sample, response_tokens, obs_ids, [0.0] * len(obs_ids), loss_mask_val=0)
        if budget is not None:
            budget -= len(obs_ids)
        if obs_image_data:
            image_data = image_data + obs_image_data
        _merge_obs_multimodal_inputs(sample, obs_mm_inputs)
        if obs_mm_train:
            mm_train_buffer.append(obs_mm_train)

        if turn_idx + 1 >= max_turns:
            # Ran the loop out without a final MCQ; let the reward apply its
            # parse-fail penalty.
            sample.status = Sample.Status.COMPLETED

    sample.multimodal_train_inputs = _merge_multimodal_train_inputs(mm_train_buffer)
    sample.response = state.tokenizer.decode(response_tokens, skip_special_tokens=False)
    sample.response_length = len(response_tokens)
    # Stash for the rollout metrics logger (metrics.py). The reward (reward.py)
    # runs after this and merges its own keys into the same dict via setdefault.
    rl_metrics = sample.metadata.setdefault("rl_metrics", {})
    rl_metrics["challenger_num_turns"] = num_model_turns
    rl_metrics["challenger_num_tool_calls"] = num_tool_calls
    if sample.status == Sample.Status.PENDING:
        sample.status = Sample.Status.COMPLETED
    return sample
