"""The MCQ-solving Solver agent (R-Zero "thinking with images" agent).

The SOLVE-side twin of ``mcq_challenger``: the policy solves an MCQ, ending
the episode by committing ``<answer>...</answer>``. Ported from
``examples/visual_rzero/exps/rzero/solver_rollout.py`` onto the generic
tool-loop engine, with the per-row prompt regime dispatched on
``sample.metadata["mode"]`` (baked by ``data.solver_rows``):

  * ``tool``     — multi-turn ``image_zoom_in_tool`` loop;
  * ``code``     — multi-turn ``code_interpreter`` loop (PyVision-style);
  * ``pyvision`` — multi-turn pyvision loop (reference PyVision-RL wire
    format: ``<code>`` blocks stopped at ``</code>``, ``<interpreter>``
    feedback, loop guards via the engine's intercept hook);
  * ``direct``   — single-turn answer, no tools.

The tool-response turn uses ``USER_PROMPT_TOOL`` / ``USER_PROMPT_CODE`` as the
reminder (not the challenger's reminder) so on-policy training matches the
collection-time difficulty filter's framing exactly; the pyvision regime
appends NO reminder (reference fidelity).
"""

from __future__ import annotations

from typing import Any

from slime.utils.types import Sample

from examples.marvo.agents import Agent, register_agent
from examples.marvo.agents.engine import (
    EpisodeHooks,
    run_single_turn_episode,
    run_tool_episode,
)
from examples.marvo.tools import get_tool

# Family-neutral solver prompt suffixes (shared with the HTTP SolverClient in
# client.py -- keep these imports, do not duplicate the literals).
from examples.marvo.client import USER_PROMPT_CODE, USER_PROMPT_TOOL


def _has_answer(text: str) -> bool:
    return "<answer>" in text and "</answer>" in text


@register_agent
class McqSolverAgent(Agent):
    """Solves MCQs on-policy; the gold_answer reward scores the commit."""

    name = "mcq_solver"

    def __init__(self, model, max_turns: int = 8, tools: list | None = None,
                 strict_reference: bool = False,
                 official_reference: bool = False,
                 pyvision_max_code_turns: int | None = None,
                 pyvision_max_images: int = 50,
                 pyvision_max_figure_edge: int | None = None,
                 image_cap: bool | None = None,
                 **params: Any) -> None:
        super().__init__(model, max_turns=max_turns, **params)
        self.max_turns = max_turns
        # pyvision regime knobs (ignored by other modes): strict_reference
        # runs the reference-faithful loop (no injection/guards/force-commit —
        # see tools/pyvision_code.py); pyvision_max_code_turns sizes the code
        # budget (None => the tool's default of 8; strict runs usually want
        # the reference safety cap of 15). official_reference runs the
        # RELEASED PyVision-RL-Eval protocol on-policy (tool_response wire,
        # last-block extraction, permissive sandbox, 5x length-retry); with
        # the default image_cap (None -> on when official) the episode is
        # capped at pyvision_max_images images instead of code turns.
        self.official_reference = official_reference
        self.pyvision_max_images = pyvision_max_images
        self.image_cap = image_cap if image_cap is not None else official_reference
        pyv_params: dict = {
            "strict_reference": strict_reference,
            "official_reference": official_reference,
            "max_images": pyvision_max_images,
            "image_cap": image_cap,
        }
        # Engine-path figure resolution cap (trainer memory: the vision tower
        # OOM'd at 24.78 GiB on a 20-image official episode with dpi-inflated
        # raw figures, 2026-09-09). None = uncapped (pre-3r-official behavior).
        if pyvision_max_figure_edge is not None:
            pyv_params["max_figure_edge"] = pyvision_max_figure_edge
        if pyvision_max_code_turns is not None:
            pyv_params["max_code_turns"] = pyvision_max_code_turns
        if tools is not None:
            # Explicit wiring: the same tool set serves every tool-loop mode.
            self.tools = [get_tool(t) for t in tools]
            self._tools_by_mode = None
        else:
            # Default: each tool-loop mode gets its natural tool, chosen per
            # row at episode time (a run may mix tool/code/direct rows).
            self.tools = None
            self._tools_by_mode = {
                "tool": [get_tool("image_zoom_in_tool")],
                "code": [get_tool("code_interpreter")],
                "pyvision": [get_tool("pyvision_code", **pyv_params)],
            }

    # Solver training rows are built by data.solver_rows (per-mode prompts).
    def build_messages(self, proposals=None) -> list[dict]:
        raise NotImplementedError(
            "mcq_solver rows are built by data.solver_rows.build_solver_row "
            "(per-mode prompts), not by the agent."
        )

    def _hooks(self, sample: Sample) -> EpisodeHooks:
        mode = (sample.metadata or {}).get("mode", "tool")

        def on_terminal(s: Sample, text: str) -> None:
            s.metadata["final_answer_raw"] = text

        if self._tools_by_mode is not None:
            tools = self._tools_by_mode.get(mode) or self._tools_by_mode["tool"]
        else:
            tools = self.tools
        reminder_text = USER_PROMPT_CODE if mode == "code" else USER_PROMPT_TOOL
        max_turns = self.max_turns
        intercept = None
        should_stop = None
        length_retries = 0
        if mode == "pyvision":
            # Reference fidelity: no per-turn reminder. The loop guards live in
            # the tool's per-episode session; "stop" (dup loop / budget) ends
            # the episode and the reward prices it — steered turns don't spend
            # execution budget, so give the episode the harness's generation
            # cap (2 * code budget + 4) instead of the raw turn count. Under
            # official_reference with the image cap active, the cap is the
            # image count (official --max_images; 2 * max_images + 4
            # generations as the runaway safety net) plus the official 5x
            # length-retry per generation.
            reminder_text = ""
            tool = tools[0]
            if self.image_cap:
                max_turns = max(self.max_turns, 2 * self.pyvision_max_images + 4)
                should_stop = lambda ctx, _tool=tool: _tool.session_for(ctx).over_image_cap()
            else:
                max_turns = max(self.max_turns, 2 * tool.max_code_turns + 4)
            if self.official_reference:
                length_retries = 5

            def intercept(text, calls, ctx, _tool=tool):
                for t, arguments in calls:
                    if t is _tool:
                        return _tool.guard_check(arguments["code"], ctx)
                return None

        return EpisodeHooks(
            model=self.model,
            tools=tools,
            max_turns=max_turns,
            is_terminal=_has_answer,
            on_terminal=on_terminal,
            on_budget_exhausted=on_terminal,  # reward applies its format penalty
            intercept=intercept,
            should_stop=should_stop,
            length_retries=length_retries,
            reminder=lambda turn_idx: reminder_text,
            # Record solver_num_turns/solver_num_tool_calls onto the sample so
            # the reward can price tool usage (gold_answer tool_bonus).
            metrics=sample.metadata,
            metrics_prefix="solver_",
        )

    async def generate(self, args: Any, sample: Sample, sampling_params) -> Sample:
        """Dispatch to the tool or direct episode on ``sample.metadata["mode"]``."""
        sample.metadata = sample.metadata or {}
        mode = sample.metadata.get("mode", "tool")
        if mode == "direct":
            return await run_single_turn_episode(
                args, sample, sampling_params,
                on_terminal=lambda s, text: s.metadata.__setitem__("final_answer_raw", text),
            )
        if mode == "pyvision":
            # Code turns end at the reference stop string; slime's
            # no_stop_trim keeps "</code>" in the transcript (the served
            # eval path re-appends it — same wire format).
            sampling_params = {**sampling_params, "stop": ["</code>"]}
        return await run_tool_episode(args, sample, sampling_params, self._hooks(sample))


__all__ = ["McqSolverAgent"]
