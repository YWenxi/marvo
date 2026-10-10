"""Shared MCQ literals, parsing/validation, and option-letter extraction.

Self-contained port of the MCQ pieces of
``examples/visual_rzero/exps/challenger_explore/challenger.py``
(``_MCQ_TASK_INSTRUCTION`` / ``_MCQ_SCHEMA_INSTRUCTIONS`` /
``_ZOOM_IN_MCQ_SCHEMA_HINT`` / ``_ZOOM_IN_USER_REMINDER`` /
``_format_vstar_text`` / ``_parse_mcq_json`` / ``_validate_mcq``) and of
``examples/visual_rzero/eval/utils/multiple_choice.py:extract_mc_letter``.

PROMPT-DRIFT WARNING: these strings are verbatim literals pinned byte-for-byte
against v1 by ``tests/test_prompts_pinned.py``. Do not "improve" the wording.
"""

from __future__ import annotations

import json
import re
import string
from typing import Iterable

VALID_LABELS = ("A", "B", "C", "D")

MCQ_TASK_INSTRUCTION = (
    "Write **exactly one** multiple-choice question with **four options A-D** "
    "about the image. The question must be answerable purely from the image "
    "(no outside knowledge), and the gold answer must be unambiguous."
)

MCQ_SCHEMA_INSTRUCTIONS = (
    "Return only a single JSON object, fenced with ```json ... ```, in this schema:\n"
    "\n"
    "{\n"
    '  "question": "<question text only, no options>",\n'
    '  "options": {"A": "...", "B": "...", "C": "...", "D": "..."},\n'
    '  "answer": "<one of A, B, C, D>"\n'
    "}\n"
    "\n"
    "Do not include any other text."
)

ZOOM_IN_MCQ_SCHEMA_HINT = (
    "When you finalize, the JSON block must look like:\n"
    "\n"
    "```json\n"
    "{\n"
    '  "question": "<question text only, no options>",\n'
    '  "options": {"A": "...", "B": "...", "C": "...", "D": "..."},\n'
    '  "answer": "<one of A, B, C, D>"\n'
    "}\n"
    "```"
)

ZOOM_IN_USER_REMINDER = (
    "Continue the workflow: think first, then either call image_zoom_in_tool again to inspect "
    "another region, or, only if you have already gathered enough detail, "
    "finalize by emitting the MCQ as a fenced ```json ... ``` block."
)

# code_interpreter analog of ZOOM_IN_USER_REMINDER. NEW in v2 (no v1
# counterpart — the v1 pipeline has no code tool).
CODE_USER_REMINDER = (
    "Continue the workflow: think first, then either call code_interpreter again to inspect "
    "the image further, or, only if you have already gathered enough detail, "
    "finalize by emitting the MCQ as a fenced ```json ... ``` block."
)


def format_vstar_text(stem: str, options: dict[str, str]) -> str:
    lines = [stem.strip()]
    for letter in VALID_LABELS:
        lines.append(f"({letter}) {options[letter]}")
    return "\n".join(lines)


def validate_mcq(parsed: dict) -> tuple[dict | None, str, str | None]:
    """Validate a parsed MCQ object; return ``(record, status, error)``.

    On the happy path ``record`` is ``{"text", "label"}`` and ``status`` is
    ``"success"``; on a schema problem ``record`` is ``None`` and ``status`` is
    ``"invalid_options"`` / ``"bad_answer"``.
    """
    opts = parsed.get("options")
    if not isinstance(opts, dict) or not all(L in opts for L in VALID_LABELS):
        err = (
            f"options missing A-D keys: "
            f"{list(opts) if isinstance(opts, dict) else type(opts).__name__}"
        )
        return None, "invalid_options", err
    ans = str(parsed.get("answer", "")).strip().upper()
    if ans not in VALID_LABELS:
        return None, "bad_answer", f"answer {ans!r} not in {VALID_LABELS}"
    text = format_vstar_text(
        str(parsed.get("question", "")),
        {L: str(opts[L]) for L in VALID_LABELS},
    )
    return {"text": text, "label": ans}, "success", None


def parse_mcq_json(raw: str) -> dict | None:
    """Best-effort parse of an MCQ JSON object from the model's output.

    Accepts a fenced `````json {...} ````` block, falls back to the first
    top-level brace span. Returns ``None`` if no parseable object with keys
    ``question`` / ``options`` / ``answer`` is found.
    """
    if not raw:
        return None
    candidates: list[str] = []
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
    if fence_match:
        candidates.append(fence_match.group(1))
    brace_match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if brace_match:
        candidates.append(brace_match.group(0))
    for c in candidates:
        try:
            obj = json.loads(c)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if not all(k in obj for k in ("question", "options", "answer")):
            continue
        return obj
    return None


def parse_mcq_response(raw: str) -> dict | None:
    """Parse a Challenger generation into ``{question, options, answer, text, label}``.

    ``text`` is the V*-style stem+options block and ``label`` the gold letter
    (the form the Solver consumes). Returns ``None`` when unparseable/invalid.
    """
    parsed = parse_mcq_json(raw)
    if parsed is None:
        return None
    mcq, _status, _err = validate_mcq(parsed)
    if mcq is None:
        return None
    return {
        "question": str(parsed.get("question", "")).strip(),
        "options": {k: str(parsed["options"][k]) for k in VALID_LABELS},
        "answer": mcq["label"],
        "text": mcq["text"],
        "label": mcq["label"],
    }


# --- option-letter extraction (port of eval/utils/multiple_choice.py) ---------
DEFAULT_VALID_LETTERS = list(string.ascii_uppercase[:10])


def _strip_chain_of_thought(text: str) -> str:
    if not text:
        return ""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[-1]
    return text


def extract_mc_letter(
    response: str,
    valid_letters: Iterable[str] = DEFAULT_VALID_LETTERS,
) -> str | None:
    """Best-effort extraction of the selected option letter from a response."""
    if not response:
        return None

    text = _strip_chain_of_thought(response).strip()
    if not text:
        return None

    valid = {letter.upper() for letter in valid_letters}

    patterns = [
        r"^\s*\(?([A-Z])\)?\s*[\.\):,-]",
        r"^\s*\(?([A-Z])\)?\s*$",
        r"(?i:\\?boxed)\{\s*([A-Z])\s*\}",
        r"(?i:\b(?:final\s+)?(?:answer|option|choice)\b)\s*(?i:is|:|=)?\s*\(?([A-Z])\)?\b",
        r"\b([A-Z])\b\s*(?i:is\s+(?:the\s+)?correct)",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, flags=re.MULTILINE)
        if match:
            letter = match.group(1).upper()
            if letter in valid:
                return letter

    candidates = re.findall(r"\b([A-Z])\b", text)
    for letter in reversed(candidates):
        letter = letter.upper()
        if letter in valid:
            return letter

    return None


def extract_answer_span(response_message: str) -> str:
    """The ``<answer>...</answer>`` span, or the whole message when absent."""
    if "</answer>" in response_message and "<answer>" in response_message:
        return response_message.split("<answer>")[1].split("</answer>")[0].strip()
    return response_message


# --- boxed-tolerant extraction for the pyvision regime (NEW; additive) --------
# Ported from the experimental harness (experimental/pyvision_harness.py). The
# pyvision contract is <answer>\boxed{...}</answer>, and the 4B model writes
# variants the strict patterns above miss: \boxed{'D'}, \boxed{(A) white}, or
# the option CONTENT (\boxed{30}). Existing modes keep using
# extract_mc_letter; only pyvision paths call this.
_BOXED_LETTER_RE = re.compile(r"\\?boxed\{\s*['\"(]?\s*([A-Za-z])\b")
_BOXED_CONTENT_RE = re.compile(r"\\?boxed\{(.*)\}", re.S)
_OPTION_TOKEN_RE = re.compile(r"\(?([A-Z])(?:[\.\):]|(?=\s))\s*")
_LATEX_JUNK_RE = re.compile(
    r"\\text\{[^{}]*\}|\\mathrm\{[^{}]*\}|\^\{\\?circ\}|\^\\?circ|\\circ|\\%|\\\$|\$|\\~|~|\\,"
)


def _parse_options(question: str) -> dict[str, str]:
    """Option letter -> text, tolerant of ``A.``, ``(A)``, ``A:``, ``A text``,
    one-per-line or inline (``(A) x (B) y``) layouts.

    Only accept sequences starting at A and running consecutively (>=2), so
    prose sentences starting with a capital letter aren't parsed as options.
    """
    matches = list(_OPTION_TOKEN_RE.finditer(question))
    best: dict[str, str] = {}
    for i, m in enumerate(matches):
        if m.group(1) != "A":
            continue
        found: dict[str, str] = {}
        j = i
        while j < len(matches) and matches[j].group(1) == chr(ord("A") + len(found)):
            end = matches[j + 1].start() if j + 1 < len(matches) else len(question)
            text = question[matches[j].end():end].strip()
            text = re.split(r"\n\s*\n|Answer with|Select from", text)[0].strip()
            if not text or len(text) > 200:
                break
            found[matches[j].group(1)] = text
            j += 1
        if len(found) > len(best):
            best = found
    return best if len(best) >= 2 else {}


def _norm_option(s: str) -> str:
    s = _LATEX_JUNK_RE.sub(" ", s)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def extract_mc_letter_boxed(response: str, question_text: str | None = None) -> str | None:
    """Boxed-tolerant option-letter extraction (pyvision regime).

    1. ``\\boxed`` letter variants (quotes/parens allowed; ``\\boxed{\\text{..}}``
       skipped), then the strict ``extract_mc_letter`` patterns.
    2. With ``question_text``: match boxed CONTENT against the option texts
       (digits exact, text exact-then-containment) — on RealWorldQA 8.4% of
       pyvision episodes box the content instead of the letter.
    """
    if response:
        for m in _BOXED_LETTER_RE.finditer(response):
            if response[max(0, m.start() - 6):m.start()].endswith("\\text{"):
                continue
            return m.group(1).upper()
        letter = extract_mc_letter(response)
        if letter is not None:
            return letter
    if not response or not question_text:
        return None
    m = _BOXED_CONTENT_RE.search(response)
    if not m:
        return None
    nb = _norm_option(m.group(1).strip().strip("'\"").rstrip("."))
    if not nb:
        return None
    normed = {L: _norm_option(t) for L, t in _parse_options(question_text).items()}
    if nb.isdigit():  # digits: exact only ("2" must not match "25")
        for L, nt in normed.items():
            if nt == nb:
                return L
        return None
    for L, nt in normed.items():
        if nt == nb:
            return L
    if len(nb) >= 3:
        for L, nt in normed.items():
            if nt and (nb in nt or (len(nt) >= 3 and nt in nb)):
                return L
    return None


# Line-anchored option parser for the content fallback: _parse_options is
# inline-oriented and truncates options whose CONTENT ends in a capital letter
# (HRBench's "A. 27B\nB. 37B" — the content's trailing "B" reads as the next
# option token). Benchmark-style prompts render one option per line, so line
# anchoring is unambiguous there; use this as the FALLBACK when
# extract_mc_letter_boxed found nothing.
_LINE_OPTION_RE = re.compile(r"^\s*\(?([A-Z])[\.\):]\s+(.+?)\s*$", re.M)


def content_letter_fallback(span: str, question_text: str | None) -> str | None:
    """Boxed-content -> option letter via line-anchored option parsing.

    Shared by the eval scorer (eval/scoring.py) and the training reward
    (rewards/gold_answer.py) so train/eval extraction cannot drift."""
    if not span or not question_text:
        return None
    m = _BOXED_CONTENT_RE.search(span)
    if not m:
        return None
    nb = _norm_option(m.group(1).strip().strip("'\"").rstrip("."))
    if not nb:
        return None
    found = re.findall(_LINE_OPTION_RE, question_text)
    # accept only a consecutive A,B,C,... run (>=2 options)
    if len(found) < 2 or [L for L, _ in found] != [chr(ord("A") + i) for i in range(len(found))]:
        return None
    normed = {L: _norm_option(t) for L, t in found}
    if nb.isdigit():  # digits: exact only ("2" must not match "25")
        return next((L for L, nt in normed.items() if nt == nb), None)
    for L, nt in normed.items():
        if nt == nb:
            return L
    if len(nb) >= 3:
        for L, nt in normed.items():
            if nt and (nb in nt or (len(nt) >= 3 and nt in nb)):
                return L
    return None


__all__ = [
    "VALID_LABELS",
    "MCQ_TASK_INSTRUCTION",
    "MCQ_SCHEMA_INSTRUCTIONS",
    "ZOOM_IN_MCQ_SCHEMA_HINT",
    "ZOOM_IN_USER_REMINDER",
    "CODE_USER_REMINDER",
    "format_vstar_text",
    "validate_mcq",
    "parse_mcq_json",
    "parse_mcq_response",
    "extract_mc_letter",
    "extract_mc_letter_boxed",
    "content_letter_fallback",
    "extract_answer_span",
    "DEFAULT_VALID_LETTERS",
]
