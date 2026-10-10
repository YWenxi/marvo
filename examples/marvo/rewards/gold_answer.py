"""``gold_answer``: the Solver reward — accuracy vs the gold MCQ letter.

Ported from ``examples/visual_rzero/exps/rzero/solver_reward.py``:

    1. Read the Solver's committing turn from ``metadata["final_answer_raw"]``
       (stashed by the agent); fall back to ``sample.response``.
    2. Extract the ``<answer>...</answer>`` span and the option letter.
    3. Compare to the gold letter the collector stored in
       ``metadata[gold_key]``: correct -> 1.0, wrong -> 0.0,
       no committed <answer> -> ``format_penalty``.

Optional process shaping (``tool_bonus``, default 0.0 = pure v1 parity):
the engine records ``metadata["solver_num_tool_calls"]`` for tool-loop
episodes (see agents/engine.py metrics plumbing); when it is at least
``tool_bonus_min_calls``, the episode earns an extra ``tool_bonus`` on top
of the outcome reward. Motivation: a binary correct/wrong signal cannot
distinguish "inspected, then committed" from "guessed immediately and got
lucky" — in the 4-round code_interpreter run (2026-07-25) the code-mode
policy collapsed from round 3 onward by short-circuiting inspection
(2.5 mean turns, confident wrong commits, no_format 6 -> 18 -> 28).
The bonus prices inspection itself, so fast-lucky commits no longer pay
the same as careful ones. Derailed/uncommitted episodes still get only
``format_penalty`` — tool calls without a commit earn nothing.
"""

from __future__ import annotations

import logging

from slime.utils.types import Sample

from examples.marvo.mcq import (
    content_letter_fallback,
    extract_answer_span,
    extract_mc_letter,
    extract_mc_letter_boxed,
)
from examples.marvo.rewards import Reward, RewardContext, register_reward

logger = logging.getLogger(__name__)


@register_reward
class GoldAnswerReward(Reward):
    name = "gold_answer"

    def __init__(
        self,
        format_penalty: float = -0.5,
        gold_key: str = "gold_label",
        tool_bonus: float = 0.0,
        tool_bonus_min_calls: int = 1,
        tool_bonus_requires_correct: bool = False,
    ):
        super().__init__(
            format_penalty=format_penalty,
            gold_key=gold_key,
            tool_bonus=tool_bonus,
            tool_bonus_min_calls=tool_bonus_min_calls,
            tool_bonus_requires_correct=tool_bonus_requires_correct,
        )
        self.format_penalty = float(format_penalty)
        self.gold_key = gold_key
        self.tool_bonus = float(tool_bonus)
        self.tool_bonus_min_calls = int(tool_bonus_min_calls)
        self.tool_bonus_requires_correct = bool(tool_bonus_requires_correct)

    async def __call__(self, ctx: RewardContext, sample: Sample) -> float:
        meta = sample.metadata or {}
        raw = meta.get("final_answer_raw") or sample.response or ""

        gold = meta.get(self.gold_key)
        if not gold:
            logger.warning(
                "gold_answer: sample.metadata.%s missing; did collection write "
                "the gold label? Staying neutral (0.0).",
                self.gold_key,
            )
            # Data/collection bug, not the Solver's fault: stay neutral rather
            # than applying the format penalty.
            return 0.0

        span = extract_answer_span(raw)
        if meta.get("mode") == "pyvision":
            # The pyvision contract is <answer>\boxed{...}</answer>; the model
            # also boxes quoted/parenthesized letters or the option content.
            # Same three-step chain as the eval scorer (eval/scoring.py
            # score_mcq): boxed-tolerant, then line-anchored content fallback,
            # then the strict letter patterns — train/eval extraction parity.
            letter = (
                extract_mc_letter_boxed(span, meta.get("mcq_text"))
                or content_letter_fallback(span, meta.get("mcq_text"))
                or extract_mc_letter(span)
            )
        else:
            letter = extract_mc_letter(span)
        if letter is None:
            # No commit: format penalty only. Tool calls in a derailed
            # episode earn no process bonus.
            meta.setdefault("rl_metrics", {})["solver_committed"] = 0.0
            return self.format_penalty

        correct = letter == str(gold).strip().upper()
        reward = 1.0 if correct else 0.0
        if self.tool_bonus and (correct or not self.tool_bonus_requires_correct):
            if (meta.get("solver_num_tool_calls") or 0) >= self.tool_bonus_min_calls:
                reward += self.tool_bonus
        # Per-step accuracy/commit curves for solver training (aggregated by
        # dispatch.log_rollout_metrics alongside solver_num_turns).
        metrics = meta.setdefault("rl_metrics", {})
        metrics["solver_committed"] = 1.0
        metrics["solver_gold_acc"] = 1.0 if correct else 0.0
        return reward


__all__ = ["GoldAnswerReward"]
