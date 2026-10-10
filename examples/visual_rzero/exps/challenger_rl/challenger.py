"""Challenger interfaces for the RL backbone.

Mirrors the role of ``exps/challenger_explore/challenger.py`` but split into the
two things the RL pipeline needs separately:

  * ``build_messages`` — the chat list we bake into the training parquet so
    slime feeds the *policy* a Challenger prompt. (The policy *is* the
    Challenger; we do not call its API ourselves at training time.)
  * ``parse_response`` — extract ``{question, options, answer}`` (and the
    V*-flavoured ``text``/``label`` we hand to the Solver) from the policy's
    generation, so the reward function can score it.

Registered variants:
  * ``naive`` — one-shot, no tools, single chat turn.
  * ``tool_zoom_in`` / ``tool_zoom_in_sample`` / ``tool_zoom_in_free`` —
    multi-turn ``image_zoom_in_tool`` challengers. ``build_messages`` only
    bakes the *initial* turn (system + first user turn); the tool-call ↔ crop ↔
    continue loop runs inside the rollout (``rollout.py``). ``tool_zoom_in`` and
    ``tool_zoom_in_sample`` surface region proposals as hints in that first turn
    (``data_prep.py`` precomputes and, for the *sample* variant, subsamples
    them); ``tool_zoom_in_free`` surfaces none.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable

from examples.visual_rzero.exps import vlm_family as _vlm
from examples.visual_rzero.exps.challenger_explore.challenger import (
    _MCQ_SCHEMA_INSTRUCTIONS,
    _MCQ_TASK_INSTRUCTION,
    _ZOOM_IN_MCQ_SCHEMA_HINT,
    _format_vstar_text,
    _parse_mcq_json,
    _validate_mcq,
)

# A proposal in the form the tool challengers surface to the policy: a bbox in
# the challenger family's tool coordinate frame (Qwen3-VL: the 0-1000 grounding
# scale; Qwen2.5-VL: absolute pixels -- the same format ``image_zoom_in_tool``
# expects for that family). ``data_prep.py`` converts pixel proposals into
# that frame before baking them into the prompt, so the challenger classes
# stay image-size agnostic.
BBox = tuple[int, int, int, int]


# ``<image>`` is the placeholder slime substitutes during data loading
# (see slime/utils/data.py::_build_messages and the docstring of
# examples/visual_rzero/data/prepare_data.py).
_IMAGE_PLACEHOLDER = "<image>"


class BaseChallenger(ABC):
    name: str = ""

    def __init__(self, family: str | _vlm.VLMFamily = "qwen3_vl") -> None:
        # The family drives the tool-mode prompts (tool schema, coordinate
        # wording). For qwen3_vl (the default) every emitted string is
        # byte-identical to the pre-family version of this module (pinned by
        # tests/test_vlm_family_strings.py).
        self.family = _vlm.get_family(family)

    @abstractmethod
    def build_messages(self, proposals: Iterable[BBox] | None = None) -> list[dict]:
        """Return the chat list (system + user) for one training example.

        The user content embeds an ``<image>`` placeholder so slime's data
        loader can substitute the real image at load time. ``proposals`` is
        accepted for interface symmetry with the future regional variant;
        naive ignores it.
        """

    def parse_response(self, raw: str) -> dict | None:
        """Best-effort parse of the policy's MCQ output.

        Returns ``{question, options, answer, text, label}`` on success, where
        ``text`` is the V*-style multi-line stem+options block and ``label``
        is the gold letter (the form ``eval_solver`` consumes). Returns
        ``None`` when the response is unparseable or fails validation.
        """
        parsed = _parse_mcq_json(raw)
        if parsed is None:
            return None
        mcq, status, _err = _validate_mcq(parsed)
        if mcq is None:
            return None
        # _validate_mcq already formats text/label; surface the raw fields too
        # so downstream code can read question/options without re-parsing.
        return {
            "question": str(parsed.get("question", "")).strip(),
            "options": {k: str(parsed["options"][k]) for k in ("A", "B", "C", "D")},
            "answer": mcq["label"],
            "text": mcq["text"],
            "label": mcq["label"],
        }


_NAIVE_SYSTEM_PROMPT = (
    "You are an expert at writing visual reasoning multiple-choice questions. "
    "Write a single, challenging multiple-choice question that requires "
    "fine-grained visual examination of the image to answer correctly."
)


class NaiveChallenger(BaseChallenger):
    """One-shot Challenger: a single chat turn, no tools, no proposals in prompt."""

    name = "naive"
    SYSTEM_PROMPT = _NAIVE_SYSTEM_PROMPT

    def build_messages(self, proposals: Iterable[BBox] | None = None) -> list[dict]:
        del proposals  # kept for interface symmetry with regional variants
        user_text = (
            _IMAGE_PLACEHOLDER
            + "\n"
            + _MCQ_TASK_INSTRUCTION
            + "\n\n"
            + _MCQ_SCHEMA_INSTRUCTIONS
        )
        return [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ]


# Mirrors the inline instruction in
# ``challenger_explore.ToolZoomInChallenger._build_initial_user_text``: tells the
# policy to inspect with the tool before committing to an MCQ.
_ZOOM_IN_INSPECT_FIRST = (
    "Think first, then start by inspecting the image with image_zoom_in_tool -- "
    "do not propose the final MCQ in your first reply. Only after you have made "
    "at least one tool call and reviewed the result(s) should you finalize by "
    "emitting the JSON block."
)


def _format_proposal_block(
    proposals: Iterable[BBox] | None,
    family: str | _vlm.VLMFamily = "qwen3_vl",
) -> str:
    """Render proposals (already in the family's tool coordinate frame) as a
    hint block, or ''. The header wording is a verbatim per-family literal
    (see vlm_family); for qwen3_vl it is byte-identical to the pre-family
    version of this function."""
    proposals = list(proposals or [])
    if not proposals:
        return ""
    lines = "\n".join(f"- [{x1}, {y1}, {x2}, {y2}]" for (x1, y1, x2, y2) in proposals)
    header = _vlm.get_family(family).challenger_proposal_hint_header
    return f"{header}{lines}\n\n"


class ToolZoomInChallenger(BaseChallenger):
    """Multi-turn Challenger: the policy calls ``image_zoom_in_tool`` to inspect
    regions before committing to an MCQ.

    ``build_messages`` only emits the initial turn; the tool loop lives in
    ``rollout.py``. Region proposals (when present) are surfaced as 0-1000-scale
    hints in the first user turn.
    """

    name = "tool_zoom_in"

    def build_messages(self, proposals: Iterable[BBox] | None = None) -> list[dict]:
        user_text = (
            _IMAGE_PLACEHOLDER
            + "\n"
            + _format_proposal_block(proposals, self.family)
            + _MCQ_TASK_INSTRUCTION
            + "\n\n"
            + _ZOOM_IN_INSPECT_FIRST
            + "\n\n"
            + _ZOOM_IN_MCQ_SCHEMA_HINT
        )
        return [
            {"role": "system", "content": self.family.challenger_zoom_system_prompt},
            {"role": "user", "content": user_text},
        ]


class ToolZoomInSampleChallenger(ToolZoomInChallenger):
    """``tool_zoom_in`` with a subsampled proposal set.

    The first turn is identical to :class:`ToolZoomInChallenger`; the
    subsampling to ``sample_k`` proposals happens in ``data_prep.py`` (per row),
    so by the time ``build_messages`` runs ``proposals`` already holds the chosen
    subset.
    """

    name = "tool_zoom_in_sample"


class ToolZoomInFreeChallenger(ToolZoomInChallenger):
    """Free-exploration variant: no proposals surfaced; the policy discovers
    regions on its own via ``image_zoom_in_tool``."""

    name = "tool_zoom_in_free"

    def build_messages(self, proposals: Iterable[BBox] | None = None) -> list[dict]:
        del proposals  # the whole point is that the policy explores without hints
        user_text = _IMAGE_PLACEHOLDER + "\n" + self.family.challenger_zoom_free_user_text
        return [
            {"role": "system", "content": self.family.challenger_zoom_free_system_prompt},
            {"role": "user", "content": user_text},
        ]


CHALLENGERS: dict[str, type[BaseChallenger]] = {
    "naive": NaiveChallenger,
    "tool_zoom_in": ToolZoomInChallenger,
    "tool_zoom_in_sample": ToolZoomInSampleChallenger,
    "tool_zoom_in_free": ToolZoomInFreeChallenger,
}


def get_challenger(name: str, family: str | _vlm.VLMFamily = "qwen3_vl") -> BaseChallenger:
    if name not in CHALLENGERS:
        raise KeyError(f"Unknown challenger {name!r}; registered: {sorted(CHALLENGERS)}")
    return CHALLENGERS[name](family=family)


__all__ = [
    "BBox",
    "BaseChallenger",
    "NaiveChallenger",
    "ToolZoomInChallenger",
    "ToolZoomInSampleChallenger",
    "ToolZoomInFreeChallenger",
    "CHALLENGERS",
    "get_challenger",
    "_format_vstar_text",
]
