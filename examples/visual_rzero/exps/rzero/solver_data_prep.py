"""Solver-training parquet schema for the R-Zero loop.

Owns the row shape so it lives in one place (and is unit-testable). Consumed by
``collect_mcqs.py``, which produces ``{image_data_url, mcq_text, gold_label,
pass_rate}`` records and calls :func:`build_solver_row` / :func:`write_parquet`.

The columns match ``challenger_rl/data_prep.py`` so the same slime data-loading
flags apply unchanged:

    --input-key messages --metadata-key metadata
    --multimodal-keys '{"image": "images"}' --apply-chat-template

  * ``messages``: ``[system(tool prompt), user("<image>" + MCQ + USER_PROMPT_TOOL)]``
    -- the system prompt carries the ``image_zoom_in_tool`` schema; the
    ``<image>`` placeholder is substituted by slime's loader at load time and
    tokenized by ``solver_rollout._prepare_initial_inputs``.
  * ``images``: ``["data:image/png;base64,..."]`` -- one URL.
  * ``metadata``: ``image_data_url`` (same URL, so the rollout decodes the full
    image for crops), ``gold_label`` (read by ``solver_reward.custom_rm``),
    ``solver_pass_rate`` (the difficulty-filter pass-rate, kept for logging),
    optional ``solver_uncertainty`` / ``solver_margin`` (the difficulty-filter
    answer-distribution stats, when ``collect_mcqs`` passes them), and the
    cleaned ``mcq_text``.
  * ``category``: ``"solver_mcq"`` -- logging/filtering label.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from examples.visual_rzero.exps import vlm_family as _vlm
from examples.visual_rzero.exps.challenger_rl.solver_client import (
    DIRECT_ANSWER_TAIL,
    INSTRUCTION_PROMPT_SYSTEM_DIRECT,
    USER_PROMPT_DIRECT,
    USER_PROMPT_TOOL,
)

_IMAGE_PLACEHOLDER = "<image>"


def build_solver_row(
    image_data_url: str,
    mcq_text: str,
    gold_label: str,
    pass_rate: float,
    uncertainty: float | None = None,
    margin: float | None = None,
    mode: str = "tool",
    family: str | _vlm.VLMFamily = "qwen3_vl",
) -> dict:
    """Build one solver-training parquet row from a collected MCQ.

    ``mcq_text`` is the V*-style stem+options block from
    ``challenger.parse_response(...)["text"]``. We strip the V*-flavoured
    "answer directly" tail (it conflicts with the structured-output
    instruction) exactly as ``solver_client._solve_tool`` does, so the prompt
    the Solver trains on matches the one the HTTP Solver sees.

    ``mode`` selects the prompt regime:
      - ``"tool"``   – system prompt with ``image_zoom_in_tool`` schema +
                       ``USER_PROMPT_TOOL`` suffix (multi-turn zoom loop).
      - ``"direct"`` – simple system prompt + ``USER_PROMPT_DIRECT`` suffix
                       (single-turn answer, no tools).

    ``family`` is the SOLVER's model family: the tool-mode system prompt
    embeds that family's ``image_zoom_in_tool`` schema (the direct prompt and
    the user suffixes are family-neutral).
    """
    family = _vlm.get_family(family)
    cleaned = mcq_text.replace(DIRECT_ANSWER_TAIL, "").strip()
    if mode == "direct":
        system_prompt = INSTRUCTION_PROMPT_SYSTEM_DIRECT
        user_suffix = USER_PROMPT_DIRECT
    else:
        system_prompt = family.solver_system_tool
        user_suffix = USER_PROMPT_TOOL

    user_text = _IMAGE_PLACEHOLDER + "\n" + cleaned + user_suffix
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text},
    ]
    metadata = {
        "image_data_url": image_data_url,
        "gold_label": str(gold_label).strip().upper(),
        "solver_pass_rate": float(pass_rate),
        "mcq_text": cleaned,
        "mode": mode,
        "solver_family": family.name,
    }
    if uncertainty is not None:
        metadata["solver_uncertainty"] = float(uncertainty)
    if margin is not None:
        metadata["solver_margin"] = float(margin)
    return {
        "messages": messages,
        "images": [image_data_url],
        "metadata": metadata,
        "category": "solver_mcq",
    }


def build_mixed_rows(
    image_data_url: str,
    mcq_text: str,
    gold_label: str,
    pass_rate: float,
    uncertainty: float | None = None,
    margin: float | None = None,
    direct_ratio: float = 0.5,
    family: str | _vlm.VLMFamily = "qwen3_vl",
) -> list[dict]:
    """Build solver-training rows from a collected MCQ for co-training.

    Produces rows so the Solver trains on the same MCQ in both prompt regimes
    within a single slime job.  ``direct_ratio`` controls which modes are
    included:
      - ``0.0`` → tool only
      - ``1.0`` → direct only
      - ``(0, 1)`` → both modes (one row each), i.e. co-training

    Default ``0.5`` gives the full co-training mix (tool + direct) so the
    model learns to use tools when helpful while still practicing direct
    visual reasoning on identical questions.
    """
    rows: list[dict] = []
    if direct_ratio < 1.0:
        rows.append(build_solver_row(
            image_data_url, mcq_text, gold_label, pass_rate,
            uncertainty=uncertainty, margin=margin, mode="tool", family=family,
        ))
    if direct_ratio > 0.0:
        rows.append(build_solver_row(
            image_data_url, mcq_text, gold_label, pass_rate,
            uncertainty=uncertainty, margin=margin, mode="direct", family=family,
        ))
    return rows


def write_parquet(rows: list[dict], output: str | Path) -> None:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(output, index=False)


__all__ = ["build_mixed_rows", "build_solver_row", "write_parquet"]
