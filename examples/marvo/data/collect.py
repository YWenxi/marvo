"""Collect + difficulty-filter MCQs for the Solver phase.

Ported from ``examples/visual_rzero/exps/rzero/collect_mcqs.py`` onto the v2
plugins: the Challenger side is driven by the challenger *agent* (prompt
building + response parsing) and model plugin (bbox convention, crops), the
difficulty filter by a ``SolverClient`` on the solver's model plugin. Pure
async HTTP — no Ray / no slime training engine. The orchestrator serves both
models on disjoint GPU halves before calling this.

    1. Per image: cap + encode the data URL (same resolution the Solver's
       rollout will crop from) and run the proposer/filter ONCE.
    2. Per MCQ: run the Challenger's tool loop over HTTP, parse -> {text, label}.
    3. Difficulty filter (R-Zero curriculum): solve each MCQ ``filter_k`` times
       with the current Solver; keep pass-rate in [difficulty_low, high].
    4. Emit Solver-training rows via ``data.solver_rows``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from openai import AsyncOpenAI
from PIL import Image
from tqdm import tqdm

from examples.marvo.client import (
    SolverClient,
    autodetect_served_model,
)
from examples.marvo.data.images import (
    cap_image_edge,
    pick_image_path,
    pil_to_data_url,
    read_jsonl,
    resolve_image_path,
)
from examples.marvo.data.solver_rows import (
    build_mixed_rows,
    build_solver_row,
    write_parquet,
)
from examples.marvo.mcq import CODE_USER_REMINDER, ZOOM_IN_USER_REMINDER
from examples.marvo.models import geometry
from examples.marvo.models.base import (
    PROMPT_CHALLENGER_CODE_FINALIZE_NUDGE,
    PROMPT_CHALLENGER_PYVISION_FINALIZE_NUDGE,
    ModelPlugin,
)
from examples.marvo.tools.code_interpreter import (
    CodeInterpreterTool,
    arun_code_feedback,
)
from examples.marvo.tools.pyvision_code import (
    STEER,
    STOP,
    PyvisionSession,
    extract_code_block,
    extract_code_block_official,
    parts_to_http_content,
)
from examples.marvo.tools.sandbox import EpisodeSandbox, prime_pool
from examples.marvo.tools.zoom_in import TOOL_CALL_START, ZoomInTool

logger = logging.getLogger(__name__)

_IMAGE_PLACEHOLDER = "<image>"

# Module-level tool instance used only for lenient first-call parsing on the
# HTTP challenger path (execution goes through per-MCQ EpisodeSandboxes).
_CODE_TOOL = CodeInterpreterTool()


@dataclass
class CollectJob:
    """One collection pass; the orchestrator constructs this from the config."""

    images_jsonl: str
    output: str
    # Plugin wiring.
    challenger_model: str | ModelPlugin
    solver_model: str | ModelPlugin
    agent: str = "mcq_challenger"
    agent_params: dict = field(default_factory=dict)
    # Servers (already up).
    challenger_api_url: str = "http://127.0.0.1:30002/v1"
    challenger_api_key: str = "EMPTY"
    challenger_model_name: str = ""
    solver_api_url: str = "http://127.0.0.1:30001/v1"
    solver_api_key: str = "EMPTY"
    solver_model_name: str = ""
    request_timeout: float = 300.0
    # Image pool.
    image_root: str = ""
    image_key: str = ""
    max_image_edge: int = 1024
    keep_duplicates: bool = False
    limit: int | None = None
    # Proposal pipeline (only for proposal-surfacing variants).
    proposer_spec: dict = field(default_factory=lambda: {
        "name": "selective_search", "mode": "fast", "top_n": 128, "thumbnail_max": 500,
    })
    filter_spec: dict = field(default_factory=lambda: {"name": "info_intensity"})
    sample_k: int = 2
    sample_seed: int | None = None
    # Challenger generation sampling.
    challenger_max_turns: int = 6
    challenger_temperature: float = 1.0
    challenger_max_tokens: int = 4096
    challenger_repetition_penalty: float = 1.05
    # Difficulty filter (R-Zero curriculum).
    filter_k: int = 8
    difficulty_low: float = 0.25
    difficulty_high: float = 0.75
    solver_temperature: float = 1.0
    solver_repetition_penalty: float = 1.05
    solver_max_tokens: int = 10240
    solver_max_tool_turns: int = 5
    solver_concurrency: int = 32
    # Run control.
    mcqs_per_image: int = 1
    concurrency: int = 8
    max_mcqs: int | None = None
    min_output_rows: int = 1
    # Solver row regime.
    solver_train_mode: str = "tool"       # tool | direct | both | code | code_both | pyvision | pyvision_both
    solver_train_direct_ratio: float = 0.5
    # Reference-faithful pyvision regime (challenger loop + difficulty-filter
    # solves + baked training-row prompts): no grounding hint, no injection,
    # no guards, no force-commit/finalize. Must match the training agents'
    # strict_reference and the reward/eval pyvision_strict.
    pyvision_strict: bool = False
    # Released-protocol tier for the difficulty-filter solves (implies
    # strict): <tool_response> wire, permissive sandbox, 5x length-retry,
    # image-count episode cap at solver_max_images (official 50; tightened
    # in training so the filter sees the on-policy rollout's cap).
    pyvision_official: bool = False
    solver_max_images: int = 50
    # Challenger-authoring hybrid (matches the training agent's params):
    # official wire/sandbox but the code-turn budget kept (image_cap=False)
    # and a 30s sandbox timeout (not the official 300s).
    challenger_official: bool = False
    # Training-label source for kept MCQs: the Challenger's own answer
    # (default) or the Solver's majority vote over the filter_k probes
    # (R-Zero self-labeling; pass_rate becomes the majority share, so the
    # difficulty band filters self-consistency instead of gold correctness).
    label_source: str = "challenger"      # challenger | solver_vote
    # Mode the difficulty filter solves in. Should match the reward's primary
    # mode so the kept-MCQ curriculum signal is the one the Challenger is
    # rewarded for (orchestrator passes reward_solver_primary_mode).
    solver_filter_mode: str = "tool"      # tool | code | pyvision | direct
    # Keep rule (see CollectionConfig): "pass_band" = primary-mode pass_rate
    # in [difficulty_low, difficulty_high]; "margin" = additionally probe the
    # direct mode and keep iff (primary - direct) pass_rate >= margin_delta
    # and primary pass_rate >= margin_min_tool_pass (no primary upper bound).
    filter_kind: str = "pass_band"        # pass_band | margin
    margin_delta: float = 0.25
    margin_min_tool_pass: float = 0.25
    # Monitoring outputs (optional).
    metrics_output: str = ""
    probe_output: str = ""
    probe_images_jsonl: str = ""
    probe_limit: int = 8


def _build_challenger_user_content(user_text: str, data_url: str) -> list[dict]:
    """Convert a ``build_messages`` user string (with a leading ``<image>``
    placeholder) into an OpenAI content list with the image as an image_url."""
    text = user_text.replace(_IMAGE_PLACEHOLDER, "", 1).lstrip("\n")
    return [
        {"type": "image_url", "image_url": {"url": data_url}},
        {"type": "text", "text": text},
    ]


async def _challenge_tool(
    client: AsyncOpenAI,
    model: str,
    data_url: str,
    pil_img: Image.Image,
    system_prompt: str,
    user_text: str,
    *,
    max_turns: int,
    temperature: float,
    max_tokens: int,
    repetition_penalty: float,
    plugin: ModelPlugin,
    zoom: ZoomInTool,
) -> str:
    """Run the Challenger's multi-turn tool loop over HTTP and return the final
    committing turn (the one without a ``<tool_call>``)."""
    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": _build_challenger_user_content(user_text, data_url)},
    ]
    final_text = ""
    for turn_idx in range(max_turns + 1):
        resp = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stop=["<|im_end|>"],
            extra_body={"repetition_penalty": repetition_penalty},
        )
        final_text = resp.choices[0].message.content or ""

        if TOOL_CALL_START in final_text:
            try:
                call = zoom.parse_first_call_lenient(final_text)
                crop_b64 = await asyncio.to_thread(
                    zoom.crop_b64, pil_img, call["arguments"]["bbox_2d"], plugin,
                )
            except Exception:
                # Malformed tool call: treat the current turn as final and let
                # parse_response decide whether it holds a usable MCQ.
                break
            # On the last allowed tool turn, models with a finalize nudge
            # (qwen2.5: never commits unprompted) get it in place of the
            # standard reminder; nudge=None -> reminder unchanged.
            reminder = ZOOM_IN_USER_REMINDER
            if plugin.challenger_finalize_nudge and turn_idx >= max_turns - 1:
                reminder = plugin.challenger_finalize_nudge
            messages.append({"role": "assistant", "content": final_text})
            messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": "<tool_response>"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{crop_b64}"}},
                    {"type": "text", "text": "</tool_response>"},
                    {"type": "text", "text": reminder},
                ],
            })
            continue

        # No tool call -> the model committed to its final MCQ.
        break
    return final_text


async def _challenge_code(
    client: AsyncOpenAI,
    model: str,
    data_url: str,
    pil_img: Image.Image,
    system_prompt: str,
    user_text: str,
    *,
    max_turns: int,
    temperature: float,
    max_tokens: int,
    repetition_penalty: float,
    plugin: ModelPlugin,
) -> str:
    """The Challenger's multi-turn ``code_interpreter`` loop over HTTP; returns
    the final committing turn (the one without a ``<tool_call>``).

    Mirrors ``_challenge_tool`` with an ``EpisodeSandbox`` in place of the
    crop: one sandbox per MCQ (persistent namespace across its turns),
    always torn down. Sandbox stdout + ``plt.show()`` figures go back inside
    the ``<tool_response>`` wrapper.
    """
    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": _build_challenger_user_content(user_text, data_url)},
    ]
    final_text = ""
    sandbox = EpisodeSandbox(pil_img)
    try:
        for turn_idx in range(max_turns + 1):
            resp = await client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stop=["<|im_end|>"],
                extra_body={"repetition_penalty": repetition_penalty},
            )
            final_text = resp.choices[0].message.content or ""

            if TOOL_CALL_START in final_text:
                try:
                    call = _CODE_TOOL.parse_first_call_lenient(final_text)
                    code = call["arguments"]["code"]
                    if not (isinstance(code, str) and code.strip()):
                        raise ValueError(f"code argument not a non-empty string: {code!r}")
                    stdout, figure_b64s, error = await arun_code_feedback(sandbox, code)
                except Exception:
                    # Malformed tool call: treat the current turn as final and let
                    # parse_response decide whether it holds a usable MCQ.
                    break
                # Same finalize-nudge contract as the zoom loop, keyed on the
                # optional code-nudge prompt (absent => no nudge).
                reminder = CODE_USER_REMINDER
                nudge = plugin.prompts.get(PROMPT_CHALLENGER_CODE_FINALIZE_NUDGE)
                if nudge and turn_idx >= max_turns - 1:
                    reminder = nudge
                content: list[dict] = [{"type": "text", "text": "<tool_response>"}]
                if error is not None:
                    content.append({"type": "text", "text": f"Error:\n{error}"})
                else:
                    if stdout:
                        content.append({"type": "text", "text": stdout})
                    content.extend(
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
                        for b64 in figure_b64s
                    )
                    if not stdout and not figure_b64s:
                        content.append({"type": "text", "text": "(no output)"})
                content.append({"type": "text", "text": "</tool_response>"})
                content.append({"type": "text", "text": reminder})
                messages.append({"role": "assistant", "content": final_text})
                messages.append({"role": "user", "content": content})
                continue

            # No tool call -> the model committed to its final MCQ.
            break
    finally:
        # Synchronous on purpose — see client._solve_code's finally: a
        # to_thread close can be starved by executor threads blocked in
        # _acquire_slot, deadlocking the whole pool.
        sandbox.close()
    return final_text


def _build_challenger_pyvision_content(user_text: str, data_url: str) -> list[dict]:
    """Convert the pyvision challenger's single user string (with the
    ``<image>`` placeholder inside its ``<image_clue_0>`` wrapper) into an
    OpenAI content list — preserving the wire format's part ordering."""
    pre, post = user_text.split(_IMAGE_PLACEHOLDER, 1)
    return [
        {"type": "text", "text": pre},
        {"type": "image_url", "image_url": {"url": data_url}},
        {"type": "text", "text": post},
    ]


async def _challenge_pyvision(
    client: AsyncOpenAI,
    model: str,
    data_url: str,
    pil_img: Image.Image,
    user_text: str,
    *,
    max_turns: int,
    temperature: float,
    max_tokens: int,
    repetition_penalty: float,
    plugin: ModelPlugin,
    strict_reference: bool = False,
    official_reference: bool = False,
) -> str:
    """The Challenger's pyvision loop over HTTP; returns the final committing
    turn (the one without a ``<code>`` block).

    Mirrors ``client._solve_pyvision`` turn-for-turn (single user message,
    ``<code>`` blocks stopped at ``</code>``, ``<interpreter>`` feedback with
    real image_clue_N injection, guard chain) with the MCQ-JSON finalize
    contract in place of the boxed answer: a no-crop commit is steered once
    (``check_commit_challenger`` — fires even with zero code turns), and a
    guard STOP / generation cap triggers ONE force-finalize re-ask (the
    model's finalize nudge) whose text is returned for the parser, pass or
    fail. Training bakes the matching wire format via the agent's
    build_messages / engine hooks.

    ``strict_reference=True`` is the reference-faithful regime: no commit
    steer, no force-finalize — a premature commit or a capped episode stands
    as-is (usually unparseable; the reward prices it).
    """
    if official_reference:
        strict_reference = True
    messages: list[dict] = [
        {"role": "user", "content": _build_challenger_pyvision_content(user_text, data_url)},
    ]
    nudge = None if strict_reference else plugin.prompts.get(PROMPT_CHALLENGER_PYVISION_FINALIZE_NUDGE)

    async def _force_finalize() -> str:
        if not nudge:
            return ""
        messages.append({"role": "user", "content": nudge})
        resp = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stop=["<|im_end|>"],
            extra_body={"repetition_penalty": repetition_penalty},
        )
        return resp.choices[0].message.content or ""

    final_text = ""
    # Official hybrid: released wire/sandbox, but the code-turn budget and a
    # 30s sandbox timeout are kept (matches the training-time challenger).
    session = PyvisionSession(
        pil_img, max_code_turns=max_turns,
        strict_reference=strict_reference,
        official_reference=official_reference,
        image_cap=False if official_reference else None,
        timeout=30.0 if official_reference else None,
    )
    extract_block = (
        extract_code_block_official if official_reference else extract_code_block
    )
    num_gens = 0
    max_gens = 2 * max_turns + 4  # harness generation cap (steers don't count)
    try:
        while num_gens < max_gens:
            num_gens += 1
            resp = await client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stop=["</code>", "<|im_end|>"],
                extra_body={"repetition_penalty": repetition_penalty},
            )
            text = resp.choices[0].message.content or ""
            code = extract_block(text)
            if code is None:
                # No-crop commit steer: finalizing without a crop means
                # authoring from DOWNSCALED views — steer once, then let it.
                steer = session.check_commit_challenger()
                if steer is not None:
                    messages.append({"role": "assistant", "content": text})
                    messages.append({"role": "user", "content": steer})
                    continue
                final_text = text
                break

            # chat.completions trims the stop string; restore it so the
            # transcript matches the training-time wire format (slime rollout
            # keeps it via no_stop_trim).
            messages.append({"role": "assistant", "content": text + "</code>\n"})

            decision, message = session.check(code)
            if decision == STOP:
                break
            if decision == STEER:
                messages.append({"role": "user", "content": message})
                continue

            stdout, pil_figs, error = await session.arun(code)
            parts = session.render_feedback(stdout, pil_figs, error)
            messages.append({"role": "user", "content": parts_to_http_content(parts)})
        if not final_text:
            if strict_reference:
                # Reference fidelity: no force-finalize — the last generation
                # (a code turn) stands; the parser prices it pass-or-fail.
                final_text = text
            else:
                # Guard stop / generation cap without a commit: one force-finalize
                # re-ask; its text goes to the parser pass-or-fail.
                final_text = await _force_finalize()
    finally:
        # Synchronous on purpose — same reasoning as _challenge_code.
        session.close()
    return final_text


def effective_gold_label(results, challenger_label: str, label_source: str) -> str | None:
    """Pick the training label for one MCQ from its ``filter_k`` Solver solves.

    ``challenger``: the Challenger's own answer (the default; identical to the
    historical behavior). ``solver_vote``: the majority vote over committed
    Solver samples (R-Zero self-labeling) — ``solve_stats`` against that label
    makes pass_rate the majority share, so the difficulty band keeps MCQs the
    Solver is neither scattershot nor over-confident on. Ties break by first
    occurrence (``Counter.most_common``). Returns None when no sample
    committed: an un-labelable MCQ is dropped rather than mislabeled.
    """
    if label_source == "challenger":
        return challenger_label
    if label_source == "solver_vote":
        committed = [r.pred_letter for r in results if r.pred_letter is not None]
        if not committed:
            return None
        return Counter(committed).most_common(1)[0][0]
    raise ValueError(f"unknown label_source={label_source!r}")


def solve_stats(results, gold: str) -> dict:
    """Answer-distribution stats for one MCQ's ``filter_k`` Solver solves.

    All quantities are over the *committed* samples (``pred_letter`` set):
    pass_rate = correct / committed; uncertainty = 1 - 2*|p_hat - 0.5| (p_hat =
    majority share); margin = (top1 - top2 votes) / committed. An MCQ no sample
    committed on is treated as maximally hard: all 0.0.
    """
    committed = [r.pred_letter for r in results if r.pred_letter is not None]
    n_committed = len(committed)
    n_no_format = len(results) - n_committed
    if n_committed == 0:
        return {
            "n_committed": 0,
            "n_no_format": n_no_format,
            "pass_rate": 0.0,
            "uncertainty": 0.0,
            "margin": 0.0,
        }
    correct = sum(1 for l in committed if l == gold)
    counts = [c for _, c in Counter(committed).most_common()]
    top1 = counts[0]
    top2 = counts[1] if len(counts) > 1 else 0
    p_hat = top1 / n_committed
    return {
        "n_committed": n_committed,
        "n_no_format": n_no_format,
        "pass_rate": correct / n_committed,
        "uncertainty": 1.0 - 2.0 * abs(p_hat - 0.5),
        "margin": (top1 - top2) / n_committed,
    }


def keep_mcq(job: "CollectJob", st: dict) -> bool:
    """The keep decision for one probed MCQ (see CollectJob.filter_kind)."""
    if job.filter_kind == "margin":
        return (
            st["tool_direct_margin"] >= job.margin_delta
            and st["pass_rate"] >= job.margin_min_tool_pass
        )
    return job.difficulty_low <= st["pass_rate"] <= job.difficulty_high


def _aggregate_stats(stats: list[dict]) -> dict:
    """Summarize a population of per-MCQ stats (see :func:`solve_stats`)."""
    if not stats:
        return {"n": 0}
    pr = [s["pass_rate"] for s in stats]
    bands = {"=0": 0, "(0,0.25)": 0, "[0.25,0.75]": 0, "(0.75,1)": 0, "=1": 0}
    for p in pr:
        if p <= 0.0:
            bands["=0"] += 1
        elif p < 0.25:
            bands["(0,0.25)"] += 1
        elif p <= 0.75:
            bands["[0.25,0.75]"] += 1
        elif p < 1.0:
            bands["(0.75,1)"] += 1
        else:
            bands["=1"] += 1
    n_no_commit = sum(1 for s in stats if s["n_committed"] == 0)
    out = {
        "n": len(stats),
        "mean_pass_rate": statistics.mean(pr),
        "median_pass_rate": statistics.median(pr),
        "mean_uncertainty": statistics.mean(s["uncertainty"] for s in stats),
        "mean_margin": statistics.mean(s["margin"] for s in stats),
        "n_no_commit": n_no_commit,
        "no_commit_rate": n_no_commit / len(stats),
        "pass_rate_hist": bands,
    }
    # Margin-filter runs carry the contrast arm's stats per MCQ.
    if "tool_direct_margin" in stats[0]:
        out["mean_tool_direct_margin"] = statistics.mean(
            s["tool_direct_margin"] for s in stats
        )
        out["mean_direct_pass_rate"] = statistics.mean(
            s["direct_pass_rate"] for s in stats
        )
    return out


def _write_metrics(job: CollectJob, all_stats: list[dict], n_kept: int) -> None:
    payload = {
        "difficulty_band": [job.difficulty_low, job.difficulty_high],
        "filter_k": job.filter_k,
        "filter_kind": job.filter_kind,
        "label_source": job.label_source,
        "n_generated": len(all_stats),
        "n_kept": n_kept,
        "yield": (n_kept / len(all_stats)) if all_stats else 0.0,
        "all_generated": _aggregate_stats(all_stats),
        "kept": _aggregate_stats([s for s in all_stats if s.get("kept")]),
        "per_mcq": all_stats,
    }
    if job.filter_kind == "margin":
        payload["margin_delta"] = job.margin_delta
        payload["margin_min_tool_pass"] = job.margin_min_tool_pass
    out = Path(job.metrics_output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        json.dump(payload, f, indent=2)
    agg = payload["all_generated"]
    print(
        f"[collect] metrics: n_generated={payload['n_generated']} "
        f"n_kept={payload['n_kept']} yield={payload['yield']:.3f} | all-generated "
        f"mean_pass_rate={agg.get('mean_pass_rate', 0):.3f} "
        f"mean_uncertainty={agg.get('mean_uncertainty', 0):.3f} "
        f"mean_margin={agg.get('mean_margin', 0):.3f} "
        f"no_commit_rate={agg.get('no_commit_rate', 0):.3f} -> {out}"
    )


class _Collector:
    """Shared per-pass state for the main collection and the probe."""

    def __init__(self, job: CollectJob):
        from examples.marvo.agents import get_agent
        from examples.marvo.data.images import get_filter, get_proposer
        from examples.marvo.models import get_model

        self.job = job
        self.challenger_plugin = get_model(job.challenger_model)
        self.solver_plugin = get_model(job.solver_model)
        self.agent = get_agent(job.agent, self.challenger_plugin, **job.agent_params)
        self.zoom = ZoomInTool()

        self.proposer = self.filt = self.rng = None
        self.sample_k = None
        if self.agent.needs_proposals:
            pspec = dict(job.proposer_spec)
            fspec = dict(job.filter_spec)
            self.proposer = get_proposer(pspec.pop("name"), **pspec)
            self.filt = get_filter(fspec.pop("name"), **fspec)
            self.rng = random.Random(job.sample_seed)
            self.sample_k = job.sample_k if self.agent.subsample_proposals else None

        self.chal_model_name = job.challenger_model_name or autodetect_served_model(job.challenger_api_url)
        self.chal_client = AsyncOpenAI(
            api_key=job.challenger_api_key,
            base_url=job.challenger_api_url,
            timeout=httpx.Timeout(job.request_timeout),
        )
        self.solver_client = SolverClient(
            api_url=job.solver_api_url,
            api_key=job.solver_api_key,
            model_name=job.solver_model_name or None,
            mode=job.solver_filter_mode,
            n_samples=job.filter_k,
            temperature=job.solver_temperature,
            repetition_penalty=job.solver_repetition_penalty,
            max_tokens=job.solver_max_tokens,
            max_tool_turns=job.solver_max_tool_turns,
            concurrency=job.solver_concurrency,
            model=self.solver_plugin,
            pyvision_strict=job.pyvision_strict,
            pyvision_official=job.pyvision_official,
            pyvision_max_images=job.solver_max_images,
        )
        # Margin filter: the contrast arm probes the same MCQs in direct mode.
        # Direct solves are single cheap forwards (no sandbox, no tool turns),
        # so reusing solver_concurrency does not pressure the sandbox pool.
        self.direct_solver_client = None
        if job.filter_kind == "margin":
            if job.solver_filter_mode == "direct":
                raise ValueError(
                    "filter_kind=margin needs a non-direct solver_filter_mode "
                    "to contrast against direct"
                )
            self.direct_solver_client = SolverClient(
                api_url=job.solver_api_url,
                api_key=job.solver_api_key,
                model_name=job.solver_model_name or None,
                mode="direct",
                n_samples=job.filter_k,
                temperature=job.solver_temperature,
                repetition_penalty=job.solver_repetition_penalty,
                max_tokens=job.solver_max_tokens,
                concurrency=job.solver_concurrency,
                model=self.solver_plugin,
            )

    async def aclose(self) -> None:
        await self.chal_client.close()
        await self.solver_client.aclose()
        if self.direct_solver_client is not None:
            await self.direct_solver_client.aclose()

    def _prep_image(self, rec):
        """Load + cap + encode one image and run the (expensive) proposer +
        filter ONCE. Sync (CPU); call via ``asyncio.to_thread``."""
        job = self.job
        image_path = pick_image_path(rec, job.image_key or None)
        if not image_path:
            return None
        try:
            full = resolve_image_path(job.image_root or None, image_path)
            image = Image.open(full)
            if image.mode != "RGB":
                image = image.convert("RGB")
            image = cap_image_edge(image, job.max_image_edge)
            image.load()
            data_url = pil_to_data_url(image)
            px_bboxes_full = (
                self.filt.filter(image, self.proposer.propose(image))
                if self.proposer is not None else []
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("collect: skipping %s: %s", image_path, e)
            return None
        return data_url, image, px_bboxes_full

    def _sample_proposals_rel(self, px_bboxes_full, image_size):
        """Subsample the pre-computed proposals and convert into the challenger
        model's tool coordinate frame. Cheap; called once per generated MCQ so
        each MCQ on the same image gets a different region subset."""
        px_bboxes = px_bboxes_full
        if self.sample_k is not None and len(px_bboxes) > self.sample_k:
            px_bboxes = self.rng.sample(px_bboxes, self.sample_k)
        w, h = image_size
        return [
            list(b) for b in geometry.format_proposals_for_prompt(
                px_bboxes, w, h, self.challenger_plugin,
            )
        ]

    async def process_one(self, rec, sem: asyncio.Semaphore, gen_k: int = 1) -> list[dict]:
        """Generate ``gen_k`` MCQs for ``rec`` and solve each ``filter_k`` times.

        Returns one structured result per MCQ that generated, parsed and solved
        cleanly. The image + proposals are computed ONCE; each MCQ draws a
        fresh proposal subset so the questions differ.
        """
        job = self.job
        async with sem:
            prepped = await asyncio.to_thread(self._prep_image, rec)
            if prepped is None:
                return []
            data_url, pil_img, px_bboxes_full = prepped
            image_path = pick_image_path(rec, job.image_key or None)

            async def _one_mcq() -> dict | None:
                proposals_rel = (
                    self._sample_proposals_rel(px_bboxes_full, pil_img.size)
                    if self.proposer is not None else []
                )
                msgs = self.agent.build_messages(
                    proposals=proposals_rel or None, image_size=pil_img.size,
                )
                tool_names = {t.name for t in getattr(self.agent, "tools", [])}
                if "pyvision_code" in tool_names:
                    # Single-user wire: one message, no system.
                    system_prompt, user_text = "", msgs[0]["content"]
                else:
                    system_prompt = msgs[0]["content"]
                    user_text = msgs[1]["content"]

                try:
                    if "pyvision_code" in tool_names:
                        final_text = await _challenge_pyvision(
                            self.chal_client,
                            self.chal_model_name,
                            data_url,
                            pil_img,
                            user_text,
                            max_turns=job.challenger_max_turns,
                            temperature=job.challenger_temperature,
                            max_tokens=job.challenger_max_tokens,
                            repetition_penalty=job.challenger_repetition_penalty,
                            plugin=self.challenger_plugin,
                            strict_reference=job.pyvision_strict,
                            official_reference=job.challenger_official,
                        )
                    elif "code_interpreter" in tool_names:
                        final_text = await _challenge_code(
                            self.chal_client,
                            self.chal_model_name,
                            data_url,
                            pil_img,
                            system_prompt,
                            user_text,
                            max_turns=job.challenger_max_turns,
                            temperature=job.challenger_temperature,
                            max_tokens=job.challenger_max_tokens,
                            repetition_penalty=job.challenger_repetition_penalty,
                            plugin=self.challenger_plugin,
                        )
                    else:
                        final_text = await _challenge_tool(
                            self.chal_client,
                            self.chal_model_name,
                            data_url,
                            pil_img,
                            system_prompt,
                            user_text,
                            max_turns=job.challenger_max_turns,
                            temperature=job.challenger_temperature,
                            max_tokens=job.challenger_max_tokens,
                            repetition_penalty=job.challenger_repetition_penalty,
                            plugin=self.challenger_plugin,
                            zoom=self.zoom,
                        )
                except Exception as e:  # noqa: BLE001
                    logger.warning("collect: challenger generation failed: %s", e)
                    return None

                mcq = self.agent.parse_response(final_text)
                if mcq is None:
                    return None

                try:
                    if self.direct_solver_client is not None:
                        # Margin filter: probe both modes concurrently; the
                        # label (challenger or solver_vote) comes from the
                        # PRIMARY mode's probes, as in single-mode collection.
                        results, direct_results = await asyncio.gather(
                            self.solver_client.solve_many(data_url, mcq["text"]),
                            self.direct_solver_client.solve_many(data_url, mcq["text"]),
                        )
                    else:
                        results = await self.solver_client.solve_many(data_url, mcq["text"])
                        direct_results = None
                except Exception as e:  # noqa: BLE001
                    logger.warning("collect: solver difficulty-filter failed: %s", e)
                    return None

                label = effective_gold_label(results, mcq["label"], job.label_source)
                if label is None:
                    return None

                stats = solve_stats(results, label)
                if direct_results is not None:
                    direct_pass = solve_stats(direct_results, label)["pass_rate"]
                    stats["direct_pass_rate"] = direct_pass
                    stats["tool_direct_margin"] = stats["pass_rate"] - direct_pass

                return {
                    "image_path": image_path,
                    "data_url": data_url,
                    "mcq_text": mcq["text"],
                    "gold_label": label,
                    "challenger_label": mcq["label"],
                    "stats": stats,
                }

            out = await asyncio.gather(*[_one_mcq() for _ in range(gen_k)])
            return [r for r in out if r is not None]


async def _run_probe(collector: _Collector) -> None:
    """Fixed-image probe: generate+solve over the first ``probe_limit`` images
    with NO difficulty filter, so a fixed image's question can be diffed
    across rounds."""
    job = collector.job
    probe_jsonl = job.probe_images_jsonl or job.images_jsonl
    records = list(read_jsonl(probe_jsonl))[: job.probe_limit]

    sem = asyncio.Semaphore(job.concurrency)
    # The probe tracks how a FIXED image's question evolves across rounds, so it
    # generates exactly one MCQ per image (gen_k=1) regardless of mcqs_per_image.
    tasks = [collector.process_one(rec, sem, gen_k=1) for rec in records]
    out_rows: list[dict] = []
    for fut in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="probe"):
        for res in await fut:
            st = res["stats"]
            out_rows.append({
                "image_path": res["image_path"],
                "mcq_text": res["mcq_text"],
                "gold_label": res["gold_label"],
                "challenger_label": res["challenger_label"],
                "pass_rate": st["pass_rate"],
                "uncertainty": st["uncertainty"],
                "margin": st["margin"],
                "n_committed": st["n_committed"],
                "n_no_format": st["n_no_format"],
            })

    out = Path(job.probe_output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    print(f"[collect] probe: wrote {len(out_rows)} MCQs (from {len(records)} images) -> {out}")


async def collect_async(job: CollectJob) -> int:
    """Run the collection pass; returns the number of parquet rows written."""
    # Size the global sandbox pool deterministically BEFORE any episode starts:
    # challenger generation (concurrency x mcqs_per_image episodes) and the
    # solver filter (solver_concurrency sessions) share the pool, and sessions
    # that hit SandboxPoolBusy at construction are dropped (wasted generation).
    prime_pool(job.concurrency * job.mcqs_per_image + job.solver_concurrency)
    collector = _Collector(job)

    records = list(read_jsonl(job.images_jsonl))
    if job.limit is not None:
        records = records[: job.limit]
    if not job.keep_duplicates:
        seen: set[str] = set()
        deduped = []
        for rec in records:
            p = pick_image_path(rec, job.image_key or None)
            if p and p in seen:
                continue
            if p:
                seen.add(p)
            deduped.append(rec)
        records = deduped

    sem = asyncio.Semaphore(job.concurrency)
    tasks = [
        collector.process_one(rec, sem, gen_k=job.mcqs_per_image)
        for rec in records
    ]

    rows: list[dict] = []
    n_kept_mcqs = 0  # distinct MCQs (not rows — a cotrain MCQ produces 2 rows)
    all_stats: list[dict] = []  # one per solved MCQ (kept or dropped), for metrics
    for fut in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="collect"):
        for res in await fut:
            st = res["stats"]
            kept = keep_mcq(job, st)
            if kept:
                n_kept_mcqs += 1
                if job.solver_train_mode in ("both", "code_both", "pyvision_both"):
                    rows.extend(build_mixed_rows(
                        res["data_url"], res["mcq_text"], res["gold_label"],
                        st["pass_rate"], uncertainty=st["uncertainty"], margin=st["margin"],
                        direct_ratio=job.solver_train_direct_ratio,
                        model=collector.solver_plugin,
                        primary_mode={
                            "both": "tool",
                            "code_both": "code",
                            "pyvision_both": "pyvision",
                        }[job.solver_train_mode],
                        grounding_hint=not job.pyvision_strict,
                    ))
                else:
                    rows.append(build_solver_row(
                        res["data_url"], res["mcq_text"], res["gold_label"],
                        st["pass_rate"], uncertainty=st["uncertainty"], margin=st["margin"],
                        mode=job.solver_train_mode,
                        model=collector.solver_plugin,
                        grounding_hint=not job.pyvision_strict,
                    ))
            all_stats.append({
                "kept": kept,
                "gold_label": res["gold_label"],
                "challenger_label": res["challenger_label"],
                **st,
            })
        if job.max_mcqs is not None and n_kept_mcqs >= job.max_mcqs:
            break

    # Write metrics + run the probe *before* the min-output check / parquet
    # write, so an empty/short collection still leaves the diagnostics.
    if job.metrics_output:
        _write_metrics(job, all_stats, len(rows))
    if job.probe_output:
        await _run_probe(collector)

    await collector.aclose()

    if len(rows) < job.min_output_rows:
        raise RuntimeError(
            f"collect: only {len(rows)} MCQs survived the difficulty filter "
            f"[{job.difficulty_low}, {job.difficulty_high}] (need >= "
            f"{job.min_output_rows}). Widen the band, lower filter_k, or grow "
            f"the image pool. The Solver is likely too weak/strong early in "
            f"training; an empty parquet would crash slime's data loader."
        )

    write_parquet(rows, job.output)
    print(f"[collect] wrote {len(rows)} rows (from {len(records)} images) -> {job.output}")
    return len(rows)


def collect(job: CollectJob) -> int:
    return asyncio.run(collect_async(job))


__all__ = ["CollectJob", "collect", "collect_async", "effective_gold_label", "keep_mcq", "solve_stats"]
