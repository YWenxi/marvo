"""Custom reward for the R-Zero Solver: accuracy vs the gold MCQ letter.

Wired via ``--custom-rm-path examples.visual_rzero.exps.rzero.solver_reward.custom_rm``.

Flow:
    1. Read the Solver's committing turn from ``sample.metadata["final_answer_raw"]``
       (stashed by ``solver_rollout.generate``); fall back to ``sample.response``.
    2. Extract the ``<answer>...</answer>`` span and the option letter.
    3. Compare to the gold letter the collector stored in
       ``sample.metadata[args.gold_key]`` (default ``gold_label``):
          - correct letter           -> 1.0
          - wrong letter             -> 0.0
          - no committed <answer>    -> args.solver_format_penalty (default -0.5)

The medium-difficulty curriculum lives in ``collect_mcqs.py`` (it keeps only
MCQs whose empirical Solver pass-rate is within a band), so this reward stays a
plain 0/1 accuracy and GRPO's per-group advantage normalization gets nonzero
variance on most prompts.
"""

from __future__ import annotations

import logging
from typing import Any

from slime.utils.types import Sample

from examples.visual_rzero.eval.utils.multiple_choice import extract_mc_letter
from examples.visual_rzero.exps.challenger_rl.solver_client import _extract_answer_span

logger = logging.getLogger(__name__)


async def custom_rm(args: Any, sample: Sample) -> float:
    meta = sample.metadata or {}
    raw = meta.get("final_answer_raw") or sample.response or ""

    gold = meta.get(args.gold_key)
    if not gold:
        logger.warning(
            "rzero.solver_reward: sample.metadata.%s missing; did collect_mcqs.py "
            "write the gold label? Staying neutral (0.0).",
            args.gold_key,
        )
        # Data/collection bug, not the Solver's fault: stay neutral rather than
        # applying the format penalty.
        return 0.0

    span = _extract_answer_span(raw)
    letter = extract_mc_letter(span)
    if letter is None:
        return float(args.solver_format_penalty)
    return 1.0 if letter == str(gold).strip().upper() else 0.0


__all__ = ["custom_rm"]
