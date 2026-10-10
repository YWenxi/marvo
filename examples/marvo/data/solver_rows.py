"""Solver-training parquet schema: MCQ -> training rows.

Ported from ``examples/visual_rzero/exps/rzero/solver_data_prep.py``. The row
shape matches slime's expectations with ``--input-key messages
--metadata-key metadata --multimodal-keys '{"image": "images"}'
--apply-chat-template``:

  * ``messages``: ``[system, user("<image>" + MCQ + suffix)]`` — the system
    prompt + suffix depend on the row's prompt regime (``mode``):
      - ``tool``     – the model's tool system prompt (carries the
                       ``image_zoom_in_tool`` schema) + ``USER_PROMPT_TOOL``;
      - ``code``     – the model's code system prompt (carries the
                       ``code_interpreter`` schema) + ``USER_PROMPT_CODE``;
      - ``direct``   – plain system prompt + ``USER_PROMPT_DIRECT``;
      - ``pyvision`` – the reference PyVision-RL regime: NO system message, a
                       single user turn with the image wrapped in
                       ``<image_clue_0>`` tags and the
                       ``vistool_with_img_info_v2`` template filled with
                       query/width/height (+ grounding hint).
  * ``images``: one ``data:image/png;base64,...`` URL.
  * ``metadata``: ``image_data_url``, ``gold_label`` (read by the gold_answer
    reward), ``solver_pass_rate`` (the difficulty-filter signal, kept for
    logging), optional ``solver_uncertainty`` / ``solver_margin``, ``mode``,
    and the cleaned ``mcq_text``.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd

from examples.marvo.client import (
    DIRECT_ANSWER_TAIL,
    INSTRUCTION_PROMPT_SYSTEM_DIRECT,
    USER_PROMPT_CODE,
    USER_PROMPT_DIRECT,
    USER_PROMPT_TOOL,
    build_pyvision_user_prompt,
    decode_image_data_url,
)
from examples.marvo.models import get_model
from examples.marvo.models.base import (
    PROMPT_SOLVER_SYSTEM_CODE,
    PROMPT_SOLVER_SYSTEM_TOOL,
    ModelPlugin,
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
    model: str | ModelPlugin = "qwen3_vl",
    grounding_hint: bool = True,
) -> dict:
    """Build one solver-training parquet row from a collected MCQ.

    ``mcq_text`` is the V*-style stem+options block from
    ``mcq.parse_mcq_response(...)["text"]``. We strip the V*-flavoured
    "answer directly" tail (it conflicts with the structured-output
    instruction) exactly as the HTTP solve loop does, so the prompt the Solver
    trains on matches the one the served Solver sees.

    ``model`` is the SOLVER's model plugin: the tool/code-mode system prompt
    embeds that model's tool schema (the direct prompt and the user suffixes
    are model-neutral).

    ``pyvision`` mode bakes a single-USER-message row (no system) whose text
    wraps the image placeholder in ``<image_clue_0>`` tags and fills the
    reference template with the MCQ text and the image's pixel size (decoded
    from ``image_data_url``) — matching ``client.py:_solve_pyvision``'s first
    turn exactly (round-trip consistency). ``grounding_hint=False`` bakes the
    strict-reference prompt (no grid-display scaffold) — must match the
    served solve path's ``pyvision_strict``.
    """
    plugin = get_model(model)
    cleaned = mcq_text.replace(DIRECT_ANSWER_TAIL, "").strip()
    if mode == "pyvision":
        width, height = decode_image_data_url(image_data_url).size
        user_text = (
            f"<image_clue_0>{_IMAGE_PLACEHOLDER}</image_clue_0>\n\n"
            + build_pyvision_user_prompt(
                cleaned, width, height, plugin, grounding_hint=grounding_hint,
            )
        )
        messages = [{"role": "user", "content": user_text}]
    else:
        if mode == "direct":
            system_prompt = INSTRUCTION_PROMPT_SYSTEM_DIRECT
            user_suffix = USER_PROMPT_DIRECT
        elif mode == "code":
            system_prompt = plugin.prompt(PROMPT_SOLVER_SYSTEM_CODE)
            user_suffix = USER_PROMPT_CODE
        else:
            system_prompt = plugin.prompt(PROMPT_SOLVER_SYSTEM_TOOL)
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
        "solver_model": plugin.name,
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
    model: str | ModelPlugin = "qwen3_vl",
    primary_mode: str = "tool",
    grounding_hint: bool = True,
) -> list[dict]:
    """Build solver-training rows from a collected MCQ for co-training.

    ``direct_ratio`` controls which prompt regimes are included:
      - ``0.0`` → primary tool-loop mode only
      - ``1.0`` → direct only
      - ``(0, 1)`` → both regimes (one row each), i.e. co-training

    ``primary_mode`` is the tool-loop regime paired with direct: ``tool``
    (zoom, the default), ``code`` (code_interpreter), or ``pyvision``
    (reference PyVision-RL wire format).
    """
    rows: list[dict] = []
    if direct_ratio < 1.0:
        rows.append(build_solver_row(
            image_data_url, mcq_text, gold_label, pass_rate,
            uncertainty=uncertainty, margin=margin, mode=primary_mode, model=model,
            grounding_hint=grounding_hint,
        ))
    if direct_ratio > 0.0:
        rows.append(build_solver_row(
            image_data_url, mcq_text, gold_label, pass_rate,
            uncertainty=uncertainty, margin=margin, mode="direct", model=model,
        ))
    return rows


def write_parquet(rows: list[dict], output: str | Path) -> None:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(output, index=False)


__all__ = ["build_mixed_rows", "build_solver_row", "write_parquet"]
