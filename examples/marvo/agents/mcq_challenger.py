"""The MCQ-writing Challenger agent (R-Zero question author).

Ported from ``challenger_rl/challenger.py`` (prompt building / response
parsing per variant) and the challenger half of ``challenger_rl/rollout.py``
(episode hooks), re-expressed as one agent over the generic tool-loop engine.

Variants (``variant`` param):
  * ``naive`` — one-shot, no tools, single chat turn.
  * ``tool_zoom_in`` / ``tool_zoom_in_sample`` / ``tool_zoom_in_free`` —
    multi-turn ``image_zoom_in_tool`` challengers. ``build_messages`` only
    bakes the initial turn; the loop runs in the engine. The first two surface
    region proposals as hints (``_sample`` subsamples per row in data prep);
    ``_free`` surfaces none.
  * ``tool_code_free`` — multi-turn ``code_interpreter`` challenger (no
    proposals): the model inspects the image by writing Python against the
    pre-injected ``image_clue_0`` PIL variable.
  * ``tool_pyvision_free`` — multi-turn ``pyvision_code`` challenger: the
    reference PyVision-RL wire format (single user message, ``<code>`` blocks
    stopped at ``</code>``, ``<interpreter>`` feedback with real image_clue_N
    injection, the loop-guard chain via the engine's intercept hook, and a
    no-crop commit steer via intercept_commit), with the MCQ-JSON finalize
    contract in place of the solver's boxed answer. ``build_messages`` needs
    the image's pixel size (``image_size``) to fill the prompt template.
"""

from __future__ import annotations

from typing import Any, Iterable

from slime.utils.types import Sample

from examples.marvo import mcq as _mcq
from examples.marvo.agents import Agent, BBox, register_agent
from examples.marvo.agents.engine import (
    EpisodeHooks,
    run_single_turn_episode,
    run_tool_episode,
)
from examples.marvo.models.base import (
    PROMPT_CHALLENGER_CODE_FINALIZE_NUDGE,
    PROMPT_CHALLENGER_CODE_SYSTEM,
    PROMPT_CHALLENGER_CODE_USER,
    PROMPT_CHALLENGER_PROPOSAL_HINT_HEADER,
    PROMPT_CHALLENGER_PYVISION_GROUNDING_HINT,
    PROMPT_CHALLENGER_USER_PYVISION,
    PROMPT_CHALLENGER_ZOOM_FREE_SYSTEM,
    PROMPT_CHALLENGER_ZOOM_FREE_USER,
    PROMPT_CHALLENGER_ZOOM_SYSTEM,
)
from examples.marvo.tools import get_tool

# ``<image>`` is the placeholder slime substitutes during data loading.
_IMAGE_PLACEHOLDER = "<image>"

_NAIVE_SYSTEM_PROMPT = (
    "You are an expert at writing visual reasoning multiple-choice questions. "
    "Write a single, challenging multiple-choice question that requires "
    "fine-grained visual examination of the image to answer correctly."
)

# Mirrors the inline instruction in v1's challenger_rl.challenger: inspect with
# the tool before committing to an MCQ.
_ZOOM_IN_INSPECT_FIRST = (
    "Think first, then start by inspecting the image with image_zoom_in_tool -- "
    "do not propose the final MCQ in your first reply. Only after you have made "
    "at least one tool call and reviewed the result(s) should you finalize by "
    "emitting the JSON block."
)

_VARIANTS = ("naive", "tool_zoom_in", "tool_zoom_in_sample", "tool_zoom_in_free",
             "tool_code_free", "tool_pyvision_free")
_CODE_VARIANTS = ("tool_code_free",)
_PYVISION_VARIANTS = ("tool_pyvision_free",)


def _format_proposal_block(proposals: Iterable[BBox] | None, header: str) -> str:
    props = list(proposals or [])
    if not props:
        return ""
    lines = "\n".join(f"- [{x1}, {y1}, {x2}, {y2}]" for (x1, y1, x2, y2) in props)
    return f"{header}{lines}\n\n"


@register_agent
class McqChallengerAgent(Agent):
    """Writes one MCQ per episode; the served Solver scores it in the reward."""

    name = "mcq_challenger"

    def __init__(self, model, variant: str = "tool_zoom_in_free", max_turns: int = 5,
                 tools: list | None = None, strict_reference: bool = False,
                 official_reference: bool = False,
                 pyvision_max_code_turns: int | None = None,
                 pyvision_timeout: float | None = None,
                 pyvision_max_figure_edge: int | None = None,
                 image_cap: bool | None = None,
                 **params: Any) -> None:
        super().__init__(model, variant=variant, max_turns=max_turns, **params)
        if variant not in _VARIANTS:
            raise ValueError(f"unknown challenger variant {variant!r}; known: {_VARIANTS}")
        self.variant = variant
        self.max_turns = max_turns
        # pyvision regime only: strict_reference runs the reference-faithful
        # loop (no grounding hint, no injection/guards, no commit steer — the
        # episode ends at the model's own commit or the budget; the reward
        # prices it). pyvision_max_code_turns sizes the code budget (None =>
        # the tool's default of 8; strict runs usually want 15).
        # official_reference switches the wire/sandbox to the released
        # PyVision-RL-Eval protocol (<tool_response> wrapper, permissive
        # sandbox, official errors, last-block extraction). The challenger
        # hybrid keeps the CODE-TURN budget (image_cap=False) — authoring
        # episodes must stay short; a 50-image cap would ~6x their cost.
        self.strict_reference = strict_reference
        self.official_reference = official_reference
        pyv_params: dict = {
            "strict_reference": strict_reference,
            "official_reference": official_reference,
            "image_cap": image_cap,
        }
        if pyvision_max_code_turns is not None:
            pyv_params["max_code_turns"] = pyvision_max_code_turns
        # A 300s sandbox wedge would stall the sync-colocate challenger phase;
        # the hybrid passes an explicit 30s (None = the tool's auto default).
        if pyvision_timeout is not None:
            pyv_params["timeout"] = pyvision_timeout
        # Same trainer-memory cap as the solver (r4-challenger backward OOM
        # 2026-09-10: a monster raw savefig ballooned the transcript past the
        # colocate envelope). None = uncapped.
        if pyvision_max_figure_edge is not None:
            pyv_params["max_figure_edge"] = pyvision_max_figure_edge
        if tools is None:
            if variant in _PYVISION_VARIANTS:
                tools = [get_tool("pyvision_code", **pyv_params)]
            elif variant in _CODE_VARIANTS:
                tools = ["code_interpreter"]
            else:
                tools = ["image_zoom_in_tool"]
        self.tools = [get_tool(t) for t in tools]

    # --- data prep -------------------------------------------------------------
    @property
    def needs_proposals(self) -> bool:
        return self.variant in ("tool_zoom_in", "tool_zoom_in_sample")

    @property
    def subsample_proposals(self) -> bool:
        return self.variant == "tool_zoom_in_sample"

    def build_messages(self, proposals: Iterable[BBox] | None = None,
                       image_size: tuple[int, int] | None = None) -> list[dict]:
        if self.variant == "naive":
            user_text = (
                _IMAGE_PLACEHOLDER + "\n"
                + _mcq.MCQ_TASK_INSTRUCTION + "\n\n"
                + _mcq.MCQ_SCHEMA_INSTRUCTIONS
            )
            return [
                {"role": "system", "content": _NAIVE_SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ]
        if self.variant == "tool_zoom_in_free":
            user_text = (
                _IMAGE_PLACEHOLDER + "\n"
                + self.model.prompt(PROMPT_CHALLENGER_ZOOM_FREE_USER)
            )
            return [
                {"role": "system", "content": self.model.prompt(PROMPT_CHALLENGER_ZOOM_FREE_SYSTEM)},
                {"role": "user", "content": user_text},
            ]
        if self.variant == "tool_code_free":
            user_text = (
                _IMAGE_PLACEHOLDER + "\n"
                + self.model.prompt(PROMPT_CHALLENGER_CODE_USER)
            )
            return [
                {"role": "system", "content": self.model.prompt(PROMPT_CHALLENGER_CODE_SYSTEM)},
                {"role": "user", "content": user_text},
            ]
        if self.variant in _PYVISION_VARIANTS:
            # Reference PyVision-RL wire: ONE user message (no system), the
            # image wrapped in <image_clue_0> tags, then the challenger
            # template filled with the pixel size (+ grounding hint unless
            # strict-reference mode).
            if image_size is None:
                raise ValueError(
                    f"{self.variant} build_messages needs image_size=(w, h) "
                    "to fill the pyvision prompt template"
                )
            width, height = image_size
            user_text = (
                f"<image_clue_0>{_IMAGE_PLACEHOLDER}</image_clue_0>\n\n"
                + self.model.prompt(PROMPT_CHALLENGER_USER_PYVISION).format(
                    width=str(width), height=str(height),
                )
            )
            if not self.strict_reference:
                user_text += "\n" + self.model.prompt(PROMPT_CHALLENGER_PYVISION_GROUNDING_HINT)
            return [{"role": "user", "content": user_text}]
        # tool_zoom_in / tool_zoom_in_sample (proposals already subsampled for _sample).
        user_text = (
            _IMAGE_PLACEHOLDER + "\n"
            + _format_proposal_block(
                proposals, self.model.prompt(PROMPT_CHALLENGER_PROPOSAL_HINT_HEADER),
            )
            + _mcq.MCQ_TASK_INSTRUCTION + "\n\n"
            + _ZOOM_IN_INSPECT_FIRST + "\n\n"
            + _mcq.ZOOM_IN_MCQ_SCHEMA_HINT
        )
        return [
            {"role": "system", "content": self.model.prompt(PROMPT_CHALLENGER_ZOOM_SYSTEM)},
            {"role": "user", "content": user_text},
        ]

    def parse_response(self, raw: str) -> dict | None:
        return _mcq.parse_mcq_response(raw)

    # --- on-policy rollout -------------------------------------------------------
    def _hooks(self, sample: Sample) -> EpisodeHooks:
        rl_metrics = sample.metadata.setdefault("rl_metrics", {})

        def on_terminal(s: Sample, text: str) -> None:
            s.metadata["final_mcq_raw"] = text

        max_turns = self.max_turns
        intercept = None
        intercept_commit = None
        if self.variant in _PYVISION_VARIANTS:
            # Reference fidelity: no per-turn reminder. The loop guards live in
            # the tool's per-episode session; "stop" ends the episode and the
            # reward prices it (on_budget_exhausted=None => full-response
            # fallback), "steer" turns don't spend execution budget — so give
            # the episode the harness's generation cap (2 * code budget + 4),
            # same convention as the pyvision solver. The commit guard steers
            # ONE premature (no-crop) finalize per episode — except in
            # strict-reference mode, where a premature commit stands and the
            # reward prices it.
            tool = self.tools[0]
            max_turns = max(self.max_turns, 2 * tool.max_code_turns + 4)

            def intercept(text, calls, ctx, _tool=tool):
                for t, arguments in calls:
                    if t is _tool:
                        return _tool.guard_check(arguments["code"], ctx)
                return None

            if not self.strict_reference:
                def intercept_commit(text, ctx, _tool=tool):
                    return _tool.session_for(ctx).check_commit_challenger()

        def reminder(turn_idx: int) -> str:
            # On the last crop feedback before the final generation, models with
            # a finalize nudge (qwen2.5: never commits unprompted) get it instead
            # of the standard reminder; nudge=None => transcripts unchanged.
            if self.variant in _PYVISION_VARIANTS:
                return ""  # reference fidelity (same as the pyvision solver)
            if self.variant in _CODE_VARIANTS:
                # Optional prompt key: absent => no nudge (qwen3 behavior).
                nudge = self.model.prompts.get(PROMPT_CHALLENGER_CODE_FINALIZE_NUDGE)
                standard = _mcq.CODE_USER_REMINDER
            else:
                nudge = self.model.challenger_finalize_nudge
                standard = _mcq.ZOOM_IN_USER_REMINDER
            if nudge and turn_idx >= self.max_turns - 2:
                return nudge
            return standard

        return EpisodeHooks(
            model=self.model,
            tools=self.tools,
            max_turns=max_turns,
            is_terminal=lambda text: False,  # commits by NOT calling a tool
            on_terminal=on_terminal,
            on_budget_exhausted=None,  # reward falls back to the full response
            intercept=intercept,
            intercept_commit=intercept_commit,
            reminder=reminder,
            metrics=rl_metrics,
            metrics_prefix="challenger_",
        )

    async def generate(self, args: Any, sample: Sample, sampling_params) -> Sample:
        sample.metadata = sample.metadata or {}
        if self.variant == "naive":
            return await run_single_turn_episode(
                args, sample, sampling_params,
                on_terminal=lambda s, text: s.metadata.__setitem__("final_mcq_raw", text),
            )
        if self.variant in _PYVISION_VARIANTS:
            # Code turns end at the reference stop string; slime's
            # no_stop_trim keeps "</code>" in the transcript (mirrors the
            # pyvision solver's wiring in mcq_solver.py).
            sampling_params = {**sampling_params, "stop": ["</code>"]}
        return await run_tool_episode(args, sample, sampling_params, self._hooks(sample))


__all__ = ["McqChallengerAgent"]
