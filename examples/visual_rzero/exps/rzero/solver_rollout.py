"""On-policy multi-turn ``image_zoom_in_tool`` rollout for the R-Zero Solver.

Wired via
``--custom-generate-function-path examples.visual_rzero.exps.rzero.solver_rollout.generate``.

The Solver is the *policy*: at training time it runs the zoom loop itself while
*solving* an MCQ, and every generated token across turns is part of the GRPO
trajectory. This is the SOLVE-side twin of ``challenger_rl/rollout.py`` (which
*writes* MCQs). It reuses that module's token/image/loss-mask bookkeeping
verbatim and only changes the control flow:

    turn 0: prompt (system tool prompt + user "<image> + MCQ + USER_PROMPT_TOOL",
            baked by solver_data_prep) -> model turn
    if the model emitted <answer>...</answer>:   commit -> stop
    elif it emitted <tool_call>{... "bbox_2d": [...] ...}</tool_call>:
            crop the *original* image to that bbox, feed it back as a
            <tool_response> user turn, and let the model continue (loop)
    else:   no answer and no tool call -> malformed terminal turn; stop and let
            the reward apply its format penalty

Model-generated tokens get ``loss_mask = 1``; injected observation (tool
response) tokens get ``loss_mask = 0`` so we never train on them. The reward
(``solver_reward.py``) reads the final committing turn from
``sample.metadata["final_answer_raw"]``.

The tool-response turn deliberately uses ``USER_PROMPT_TOOL`` (the same reminder
the HTTP Solver sees in ``solver_client._solve_tool``) rather than the
challenger's ``_ZOOM_IN_USER_REMINDER``, so on-policy training and the
collection-time difficulty filter present identical tool-response framing.
"""

from __future__ import annotations

import logging
from typing import Any

from slime.rollout.sglang_rollout import GenerateState
from slime.utils.types import Sample

from examples.visual_rzero.exps import vlm_family as _vlm
from examples.visual_rzero.exps.challenger_rl.rollout import (
    _append,
    _encode_observation,
    _extract_tool_bboxes,
    _inference_step,
    _merge_multimodal_train_inputs,
    _merge_obs_multimodal_inputs,
    _prepare_initial_inputs,
    resolve_policy_family,
)
from examples.visual_rzero.exps.challenger_rl.solver_client import USER_PROMPT_DIRECT, USER_PROMPT_TOOL

logger = logging.getLogger(__name__)


def _solver_tool_response_message(crops: list) -> dict:
    """Build the <tool_response> user turn carrying the zoomed-in crops.

    Mirrors ``challenger_rl.rollout._tool_response_message`` but uses
    ``USER_PROMPT_TOOL`` as the reminder so the on-policy rollout matches the
    HTTP solve loop in ``solver_client._solve_tool``. Each crop gets its own
    ``<tool_response>...</tool_response>`` block, paired 1:1 with the
    ``<tool_call>`` it answers, so N parallel tool calls produce N tool
    responses; the workflow reminder is appended once at the end.
    """
    content: list[dict] = []
    for crop in crops:
        content.append({"type": "text", "text": "<tool_response>"})
        content.append({"type": "image", "image": crop})
        content.append({"type": "text", "text": "</tool_response>"})
    content.append({"type": "text", "text": USER_PROMPT_TOOL})
    return {"role": "user", "content": content}


def _has_answer(text: str) -> bool:
    return "<answer>" in text and "</answer>" in text


async def _generate_tool(args: Any, sample: Sample, sampling_params) -> Sample:
    """Multi-turn image_zoom_in_tool rollout for the on-policy Solver (original path)."""
    assert not args.partial_rollout, "Partial rollout is not supported for the solver tool rollout."

    state = GenerateState(args)
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    sampling_params = sampling_params.copy()
    sample.metadata = sample.metadata or {}
    family = resolve_policy_family(args)

    prompt_ids, image_data, init_mm_train = _prepare_initial_inputs(sample, state.processor, state.tokenizer)
    # The original full image is always index 0; every crop is taken from it
    # (matching challenger_explore / solver_client, which crop the full image).
    orig_image = None
    if sample.multimodal_inputs and sample.multimodal_inputs.get("images"):
        orig_image = sample.multimodal_inputs["images"][0]

    sample.tokens = list(prompt_ids)
    sample.loss_mask = []
    sample.rollout_log_probs = []
    sample.response_length = 0
    response_tokens: list[int] = []
    mm_train_buffer: list[dict | None] = [init_mm_train] if init_mm_train else []

    # Budget caps the whole transcript (prompt + every appended token). Prefer
    # the explicit context cap; fall back to the per-call response cap. (We do
    # NOT set --rollout-max-context-len for the VLM run -- see train_solver.sh.)
    if getattr(args, "rollout_max_context_len", None) is not None:
        budget = args.rollout_max_context_len - len(sample.tokens)
    else:
        budget = sampling_params.get("max_new_tokens")

    apply_kwargs = getattr(args, "apply_chat_template_kwargs", None)
    max_turns = getattr(args, "solver_max_turns", 10)

    for turn_idx in range(max_turns):
        if budget is not None:
            if budget <= 0:
                sample.status = Sample.Status.TRUNCATED
                break
            sampling_params["max_new_tokens"] = budget

        text, new_tokens, new_logprobs, finish_type = await _inference_step(
            url, sample.tokens, sampling_params, image_data
        )
        _append(sample, response_tokens, new_tokens, new_logprobs, loss_mask_val=1)
        if budget is not None:
            budget -= len(new_tokens)

        if finish_type == "length":
            sample.status = Sample.Status.TRUNCATED
            break
        if finish_type == "abort":
            sample.status = Sample.Status.ABORTED
            break

        # Solver terminal condition: a committed <answer> ends the episode. We
        # check this *before* the tool-call parse so a turn that both zooms and
        # answers is treated as final.
        if _has_answer(text):
            sample.metadata["final_answer_raw"] = text
            sample.status = Sample.Status.COMPLETED
            break

        bboxes = _extract_tool_bboxes(text)
        if not bboxes or orig_image is None:
            # No answer and no usable tool call: malformed terminal turn. Stash
            # it so the reward applies its format penalty, then stop.
            sample.metadata["final_answer_raw"] = text
            sample.status = Sample.Status.COMPLETED
            break

        # Crop every region the model requested this turn; skip any individually
        # degenerate bbox rather than dropping the whole turn. One
        # <tool_response> per surviving crop is fed back.
        crops = []
        for bbox in bboxes:
            try:
                crop, _abs = _vlm.crop_for_zoom_in_tool(orig_image, bbox, family)
            except Exception as e:
                logger.warning("rzero.solver_rollout: crop failed (%s); skipping this bbox", e)
                continue
            crops.append(crop)
        if not crops:
            # Every requested crop was degenerate -- nothing to feed back; end.
            logger.warning("rzero.solver_rollout: no usable crops this turn; ending episode")
            sample.metadata["final_answer_raw"] = text
            sample.status = Sample.Status.COMPLETED
            break

        obs_ids, obs_image_data, obs_mm_inputs, obs_mm_train = _encode_observation(
            state.tokenizer, state.processor, _solver_tool_response_message(crops), args.apply_chat_template, apply_kwargs
        )
        _append(sample, response_tokens, obs_ids, [0.0] * len(obs_ids), loss_mask_val=0)
        if budget is not None:
            budget -= len(obs_ids)
        if obs_image_data:
            image_data = image_data + obs_image_data
        _merge_obs_multimodal_inputs(sample, obs_mm_inputs)
        if obs_mm_train:
            mm_train_buffer.append(obs_mm_train)

        if turn_idx + 1 >= max_turns:
            # Ran the loop out without a committed <answer>; stash the last turn
            # so the reward applies its format penalty.
            sample.metadata["final_answer_raw"] = text
            sample.status = Sample.Status.COMPLETED

    sample.multimodal_train_inputs = _merge_multimodal_train_inputs(mm_train_buffer)
    sample.response = state.tokenizer.decode(response_tokens, skip_special_tokens=False)
    sample.response_length = len(response_tokens)
    if sample.status == Sample.Status.PENDING:
        sample.status = Sample.Status.COMPLETED
    return sample


async def _generate_direct(args: Any, sample: Sample, sampling_params) -> Sample:
    """Single-turn direct-answer rollout (no tools, no multi-turn loop).

    The prompt is a simple system message + user message with
    ``USER_PROMPT_DIRECT`` suffix (baked by ``solver_data_prep.build_solver_row``
    with ``mode="direct"``).  One inference call, then the reward checks
    ``<answer>...</answer>`` against the gold label.
    """
    state = GenerateState(args)
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    sampling_params = sampling_params.copy()
    sample.metadata = sample.metadata or {}

    prompt_ids, image_data, init_mm_train = _prepare_initial_inputs(
        sample, state.processor, state.tokenizer,
    )

    sample.tokens = list(prompt_ids)
    sample.loss_mask = []
    sample.rollout_log_probs = []
    sample.response_length = 0
    response_tokens: list[int] = []

    # Single inference call -- no tool loop.
    text, new_tokens, new_logprobs, _finish_type = await _inference_step(
        url, sample.tokens, sampling_params, image_data,
    )
    _append(sample, response_tokens, new_tokens, new_logprobs, loss_mask_val=1)

    sample.metadata["final_answer_raw"] = text
    sample.status = Sample.Status.COMPLETED
    sample.multimodal_train_inputs = _merge_multimodal_train_inputs(
        [init_mm_train] if init_mm_train else [],
    )
    sample.response = state.tokenizer.decode(response_tokens, skip_special_tokens=False)
    sample.response_length = len(response_tokens)
    return sample


async def generate(args: Any, sample: Sample, sampling_params) -> Sample:
    """Dispatch to the tool or direct rollout based on ``sample.metadata["mode"]``.

    The mode is set during data preparation (``solver_data_prep.build_solver_row``)
    and defaults to ``"tool"`` for backward compatibility with existing parquets.
    """
    mode = (sample.metadata or {}).get("mode", "tool")
    if mode == "direct":
        return await _generate_direct(args, sample, sampling_params)
    return await _generate_tool(args, sample, sampling_params)
