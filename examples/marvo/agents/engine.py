"""The generic on-policy multi-turn tool-loop rollout engine.

Ported from ``examples/visual_rzero/exps/challenger_rl/rollout.py`` (whose
bookkeeping mirrors ``examples/geo3k_vlm_multi_turn/rollout.py``) and
generalized so an *agent* only declares behavior hooks — tools, terminal
condition, reminders, metadata stashing — while this module owns all the
token / image / loss-mask machinery:

    turn 0: prompt (baked by data prep) -> model turn
    if the turn is terminal (agent-defined) or has no usable tool call:
        stash the committing turn (agent-defined) -> stop
    else:
        execute every tool call against the episode's original image,
        feed the observations back as one user turn (loss_mask = 0), loop

Model-generated tokens get ``loss_mask = 1``; injected observation tokens get
``loss_mask = 0`` so we never train on them.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from slime.rollout.sglang_rollout import GenerateState
from slime.utils.http_utils import post
from slime.utils.processing_utils import encode_image_for_rollout_engine
from slime.utils.types import Sample

from examples.marvo.models.base import ModelPlugin
from examples.marvo.tools import Tool, ToolContext

logger = logging.getLogger(__name__)

# Policy model-plugin cache: resolved once per (explicit name, checkpoint) pair.
_MODEL_CACHE: dict[tuple, ModelPlugin] = {}


def resolve_policy_model(args: Any) -> ModelPlugin:
    """The trained policy's model plugin: explicit ``--model-plugin`` when
    given, else auto-detected from ``--hf-checkpoint``'s config.json."""
    from examples.marvo.models import detect_model, get_model

    explicit = getattr(args, "model_plugin", None)
    key = (explicit, getattr(args, "hf_checkpoint", None))
    if key not in _MODEL_CACHE:
        if explicit:
            _MODEL_CACHE[key] = get_model(explicit)
        else:
            _MODEL_CACHE[key] = detect_model(args.hf_checkpoint)
    return _MODEL_CACHE[key]


# Dummy preamble used to measure (and trim) the chat-template's system header so
# only an observation turn's tokens are appended. Mirrors the geo3k rollout.
_DUMMY_MESSAGES = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "I am a user."},
]


# --- VLM token/image bookkeeping (ported verbatim from v1) --------------------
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


# --- episode hooks --------------------------------------------------------------
@dataclass
class EpisodeHooks:
    """Agent-declared behavior for one tool-loop episode."""

    model: ModelPlugin                       # the policy's model plugin
    tools: list[Tool] = field(default_factory=list)
    max_turns: int = 8
    # text -> True when the model committed (checked BEFORE tool parsing, so a
    # turn that both calls a tool and commits is treated as final).
    is_terminal: Callable[[str], bool] = lambda text: False
    # Stash the committing turn's text on the sample (for the reward).
    on_terminal: Callable[[Sample, str], None] = lambda sample, text: None
    # Optional: called with the last model turn when the loop exhausts its
    # budget without committing (None => leave the sample untouched, so the
    # reward falls back to the full response).
    on_budget_exhausted: Callable[[Sample, str], None] | None = None
    # Optional: intercept a tool-call turn AFTER parsing, BEFORE execution.
    # Receives (turn text, [(tool, arguments)], ToolContext) and returns
    # ("steer", message) — skip execution and feed message as the observation
    # (loss_mask 0) — or ("stop", None) — end the episode through
    # on_budget_exhausted. None / "execute" => run the calls normally.
    # Used by the pyvision regime's loop guards (tools/pyvision_code.py).
    intercept: Callable[[str, list, ToolContext], tuple[str, str | None] | None] | None = None
    # Optional: intercept a COMMIT turn (no tool calls) before it is stashed.
    # Receives (turn text, ToolContext) and returns a steering message to feed
    # as the observation (the episode continues), or None to let the commit
    # stand. Used by the pyvision challenger's no-crop commit guard
    # (PyvisionSession.check_commit_challenger); deadlock-safe by contract —
    # the underlying guard steers at most once per episode.
    intercept_commit: Callable[[str, ToolContext], str | None] | None = None
    # Optional: checked AFTER tool execution/observation append; True ends the
    # episode through on_budget_exhausted (the reward prices it). Used by the
    # official pyvision regime's image-count episode cap.
    should_stop: Callable[[ToolContext], bool] | None = None
    # Regenerate a finish_type=="length" turn up to this many times WITHOUT
    # appending the truncated tokens before declaring the episode TRUNCATED
    # (official vis_inference_demo_gpt.py 5x length-retry; 0 = end at once).
    length_retries: int = 0
    # turn_idx -> the reminder text appended to the observation user turn.
    reminder: Callable[[int], str] = lambda turn_idx: ""
    # When set, the engine records f"{metrics_prefix}num_turns" and
    # f"{metrics_prefix}num_tool_calls" into this dict.
    metrics: dict | None = None
    metrics_prefix: str = ""


def _observation_message(blocks: list[dict], reminder: str) -> dict:
    content = list(blocks)
    if reminder:
        content.append({"type": "text", "text": reminder})
    return {"role": "user", "content": content}


async def run_tool_episode(args: Any, sample: Sample, sampling_params, hooks: EpisodeHooks) -> Sample:
    """Run one multi-turn tool-loop episode under the agent's hooks."""
    assert not args.partial_rollout, "Partial rollout is not supported for tool-loop episodes."

    state = GenerateState(args)
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    sampling_params = sampling_params.copy()
    sample.metadata = sample.metadata or {}

    prompt_ids, image_data, init_mm_train = _prepare_initial_inputs(sample, state.processor, state.tokenizer)
    # The original full image is always index 0; every tool observation is
    # derived from it (never from prior observations).
    orig_image = None
    if sample.multimodal_inputs and sample.multimodal_inputs.get("images"):
        orig_image = sample.multimodal_inputs["images"][0]

    sample.tokens = list(prompt_ids)
    sample.loss_mask = []
    sample.rollout_log_probs = []
    sample.response_length = 0
    response_tokens: list[int] = []
    mm_train_buffer: list[dict | None] = [init_mm_train] if init_mm_train else []
    num_model_turns = 0
    num_tool_calls = 0

    # Budget caps the whole transcript (prompt + every appended token). Prefer
    # the explicit context cap; fall back to the per-call response cap.
    if getattr(args, "rollout_max_context_len", None) is not None:
        budget = args.rollout_max_context_len - len(sample.tokens)
    else:
        budget = sampling_params.get("max_new_tokens")

    apply_kwargs = getattr(args, "apply_chat_template_kwargs", None)
    ctx = ToolContext(model=hooks.model, image=orig_image, episode_key=uuid.uuid4().hex)

    try:
        for turn_idx in range(hooks.max_turns):
            if budget is not None:
                if budget <= 0:
                    sample.status = Sample.Status.TRUNCATED
                    break
                sampling_params["max_new_tokens"] = budget

            for _attempt in range(1 + hooks.length_retries):
                text, new_tokens, new_logprobs, finish_type = await _inference_step(
                    url, sample.tokens, sampling_params, image_data
                )
                if finish_type != "length":
                    break
                # Length-retry (official protocol): the truncated generation
                # is DISCARDED — never appended, never budgeted — and the turn
                # regenerates over the same context.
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

            # Terminal check first: a turn that both calls a tool and commits is final.
            if hooks.is_terminal(text):
                hooks.on_terminal(sample, text)
                sample.status = Sample.Status.COMPLETED
                break

            calls: list[tuple[Tool, dict]] = []
            for tool in hooks.tools:
                calls.extend((tool, arguments) for arguments in tool.parse_calls(text))

            # Optional agent interception. "steer" replaces execution feedback
            # with a steering observation (no execution, no tool budget spent);
            # "stop" ends the episode through the budget-exhausted path so the
            # reward prices it. Two entry points: intercept() guards tool-call
            # turns (pyvision loop guards); intercept_commit() guards commit
            # turns (pyvision challenger's no-crop steer) — a steered commit
            # continues the episode instead of stashing it.
            steer_text: str | None = None
            if not calls or orig_image is None:
                if not calls and orig_image is not None and hooks.intercept_commit is not None:
                    steer_text = hooks.intercept_commit(text, ctx)
                if steer_text is None:
                    # No usable tool call: the model committed (or stalled) — stash and stop.
                    hooks.on_terminal(sample, text)
                    sample.status = Sample.Status.COMPLETED
                    break
            elif hooks.intercept is not None:
                intercepted = hooks.intercept(text, calls, ctx)
                if intercepted:
                    decision, message = intercepted
                    if decision == "stop":
                        if hooks.on_budget_exhausted is not None:
                            hooks.on_budget_exhausted(sample, text)
                        sample.status = Sample.Status.COMPLETED
                        break
                    if decision == "steer" and message:
                        steer_text = message

            # Execute every call this turn; skip individually failing ones rather
            # than dropping the whole turn. Execution runs off the event loop:
            # crop/resize is pure CPU and code_interpreter blocks for seconds.
            if steer_text is not None:
                blocks = [{"type": "text", "text": steer_text}]
            else:
                blocks = []
                n_observations = 0
                for tool, arguments in calls:
                    try:
                        obs = await asyncio.to_thread(tool.execute, arguments, ctx)
                    except Exception as e:
                        logger.warning("tool_episode: %s failed (%s); skipping this call", tool.name, e)
                        continue
                    blocks.extend(tool.render_blocks(obs))
                    n_observations += 1
                if not blocks:
                    logger.warning("tool_episode: no usable observations this turn; ending episode")
                    hooks.on_terminal(sample, text)
                    sample.status = Sample.Status.COMPLETED
                    break
                num_tool_calls += n_observations

            try:
                obs_ids, obs_image_data, obs_mm_inputs, obs_mm_train = _encode_observation(
                    state.tokenizer, state.processor,
                    _observation_message(blocks, hooks.reminder(turn_idx)),
                    args.apply_chat_template, apply_kwargs,
                )
            except Exception as e:
                # Encoding the observation can still fail (e.g. qwen_vl_utils
                # rejecting an extreme-aspect crop). End the episode gracefully
                # rather than crashing the whole rollout via asyncio.gather.
                logger.warning("tool_episode: observation encode failed (%s); ending episode", e)
                hooks.on_terminal(sample, text)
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

            if hooks.should_stop is not None and hooks.should_stop(ctx):
                # Post-execution episode cap (official image-count cap): end
                # through the budget-exhausted path so the reward prices the
                # last model turn (no commit -> format penalty).
                if hooks.on_budget_exhausted is not None:
                    hooks.on_budget_exhausted(sample, text)
                sample.status = Sample.Status.COMPLETED
                break

            if turn_idx + 1 >= hooks.max_turns:
                # Ran the loop out without committing.
                if hooks.on_budget_exhausted is not None:
                    hooks.on_budget_exhausted(sample, text)
                sample.status = Sample.Status.COMPLETED
    finally:
        # Release per-episode tool resources (e.g. code_interpreter's sandbox
        # process) no matter how the episode ended.
        for tool in hooks.tools:
            try:
                tool.close(ctx)
            except Exception:  # noqa: BLE001 - close must never mask the episode
                logger.warning("tool_episode: %s close failed", tool.name, exc_info=True)

    sample.multimodal_train_inputs = _merge_multimodal_train_inputs(mm_train_buffer)
    sample.response = state.tokenizer.decode(response_tokens, skip_special_tokens=False)
    sample.response_length = len(response_tokens)
    if hooks.metrics is not None and hooks.metrics_prefix:
        hooks.metrics[f"{hooks.metrics_prefix}num_turns"] = num_model_turns
        hooks.metrics[f"{hooks.metrics_prefix}num_tool_calls"] = num_tool_calls
    if sample.status == Sample.Status.PENDING:
        sample.status = Sample.Status.COMPLETED
    return sample


async def run_single_turn_episode(
    args: Any, sample: Sample, sampling_params,
    on_terminal: Callable[[Sample, str], None],
) -> Sample:
    """Single inference call, no tool loop (direct-answer / naive behaviors)."""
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

    text, new_tokens, new_logprobs, _finish_type = await _inference_step(
        url, sample.tokens, sampling_params, image_data,
    )
    _append(sample, response_tokens, new_tokens, new_logprobs, loss_mask_val=1)

    on_terminal(sample, text)
    sample.status = Sample.Status.COMPLETED
    sample.multimodal_train_inputs = _merge_multimodal_train_inputs(
        [init_mm_train] if init_mm_train else [],
    )
    sample.response = state.tokenizer.decode(response_tokens, skip_special_tokens=False)
    sample.response_length = len(response_tokens)
    return sample
