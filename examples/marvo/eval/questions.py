"""The unified eval-question record every benchmark adapter produces.

One question = one image (all datasets in ``dataset_for_eval`` are
single-image) + the full user prompt text (question + options + hint, exactly
as the benchmark's official eval formats it) + a gold answer + a scoring
``kind``:

  * ``mcq``  — gold is an option letter; scored by letter extraction
               (``mcq.extract_mc_letter_boxed`` with strict fallback).
  * ``math`` — gold is a number/expression; scored by the MATH-V rule-based
               port (``extract.find_math_answer`` + ``extract.is_equal``).
  * ``open`` — gold is free text; scored by the benchmark's own rule
               (``scorer`` names the rule: ``mathvista_free`` /
               ``chartqa_relaxed``).

``meta`` carries the breakdown dimensions (category/subject/level/version...)
that ``scoring.aggregate`` groups by.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class EvalQuestion:
    qid: str
    prompt: str
    gold: str | list[str]
    kind: str                       # mcq | math | open
    scorer: str                     # mcq | math | mathvista_free | chartqa_relaxed
    image_path: str = ""            # takes precedence over image_bytes
    image_bytes: bytes = b""
    meta: dict = field(default_factory=dict)


def question_data_url(q: EvalQuestion) -> str:
    """The question's image as a data URL (matches eval_phase's convention)."""
    if q.image_path:
        raw = Path(q.image_path).read_bytes()
    else:
        raw = q.image_bytes
    if not raw:
        raise ValueError(f"{q.qid}: question has no image")
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode("utf-8")


__all__ = ["EvalQuestion", "question_data_url"]
