"""Multiple-choice scoring utilities for JSONL result files.

Each JSONL record is expected to look like::

    {
        "answer": "<gold answer text>",   # optional; enables text-match fallback
        "pred_ans": "<model output, typically the <answer>...</answer> span>",
        "status": "success" | "error",
        ...
    }

The letter extraction logic follows the style used in
``slime/rollout/rm_hub/gpqa.py``. ``correct_letter`` is always taken from the
caller so this module stays benchmark-agnostic -- the gold option can vary per
benchmark and per record.
"""

from __future__ import annotations

import argparse
import json
import re
import string
from pathlib import Path
from typing import Iterable

DEFAULT_VALID_LETTERS = list(string.ascii_uppercase[:10])


def _strip_chain_of_thought(text: str) -> str:
    if not text:
        return ""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[-1]
    return text


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def extract_mc_letter(
    response: str,
    valid_letters: Iterable[str] = DEFAULT_VALID_LETTERS,
) -> str | None:
    """Best-effort extraction of the selected option letter from a response.

    Returns ``None`` when the model did not commit to a single option letter
    (e.g. "None of the options (A, B, C, or D) ..." or a dangling ``<think>``).
    """
    if not response:
        return None

    text = _strip_chain_of_thought(response).strip()
    if not text:
        return None

    valid = {letter.upper() for letter in valid_letters}

    # Keywords are matched case-insensitively via inline ``(?i:...)``, while
    # the option letter itself must be literal uppercase to avoid picking up
    # e.g. the "s" in "options" when IGNORECASE is applied globally.
    patterns = [
        # "A.", "(A)", "A:", "A," at the start of the stripped span.
        r"^\s*\(?([A-Z])\)?\s*[\.\):,-]",
        # Bare letter, optionally parenthesised.
        r"^\s*\(?([A-Z])\)?\s*$",
        # "\boxed{A}" / "boxed{A}".
        r"(?i:\\?boxed)\{\s*([A-Z])\s*\}",
        # "answer is A", "final answer: A", "the option is A".
        r"(?i:\b(?:final\s+)?(?:answer|option|choice)\b)\s*(?i:is|:|=)?\s*\(?([A-Z])\)?\b",
        # "A is correct" / "A is the correct option".
        r"\b([A-Z])\b\s*(?i:is\s+(?:the\s+)?correct)",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, flags=re.MULTILINE)
        if match:
            letter = match.group(1).upper()
            if letter in valid:
                return letter

    # Fallback: last standalone capital letter in the response.
    candidates = re.findall(r"\b([A-Z])\b", text)
    for letter in reversed(candidates):
        letter = letter.upper()
        if letter in valid:
            return letter

    return None


def score_record(
    record: dict,
    correct_letter: str,
    valid_letters: Iterable[str] = DEFAULT_VALID_LETTERS,
) -> float:
    """Score a single result record against ``correct_letter``.

    Falls back to substring-matching ``record["answer"]`` (the gold answer
    text) when no committed option letter can be recovered from ``pred_ans``.
    """
    if not correct_letter:
        raise ValueError("correct_letter must be provided")

    pred_ans = record.get("pred_ans") or ""
    answer_text = record.get("answer") or ""
    correct_letter = correct_letter.strip().upper()

    extracted = extract_mc_letter(pred_ans, valid_letters)
    if extracted is not None:
        return 1.0 if extracted == correct_letter else 0.0

    if answer_text:
        haystack = _normalize_text(_strip_chain_of_thought(pred_ans))
        needle = _normalize_text(answer_text)
        if needle and needle in haystack:
            return 1.0

    return 0.0


def score_file(
    jsonl_path: str | Path,
    correct_letter: str,
    valid_letters: Iterable[str] = DEFAULT_VALID_LETTERS,
) -> dict:
    """Aggregate accuracy over a single JSONL result file."""
    path = Path(jsonl_path)
    total = 0
    correct = 0
    errors = 0
    no_letter = 0

    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            total += 1
            if record.get("status") == "error":
                errors += 1
            if extract_mc_letter(record.get("pred_ans") or "", valid_letters) is None:
                no_letter += 1
            if score_record(record, correct_letter, valid_letters) >= 1.0:
                correct += 1

    return {
        "file": str(path),
        "total": total,
        "correct": correct,
        "errors": errors,
        "no_letter": no_letter,
        "accuracy": (correct / total) if total else 0.0,
    }


def _iter_jsonl_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(target.rglob("*.jsonl"))
    raise FileNotFoundError(target)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Score multiple-choice JSONL results by matching extracted option letters.",
    )
    parser.add_argument(
        "path",
        type=Path,
        help="JSONL result file or directory containing result_*.jsonl files.",
    )
    parser.add_argument(
        "--correct-letter",
        required=True,
        help="Gold option letter to match against (e.g. 'A' for VStar bench).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit per-file stats as JSON instead of a human-readable table.",
    )
    args = parser.parse_args(argv)

    files = _iter_jsonl_files(args.path)
    if not files:
        print(f"No .jsonl files found at {args.path}")
        return

    all_stats = [score_file(f, args.correct_letter) for f in files]

    if args.json:
        print(json.dumps(all_stats, indent=2))
    else:
        total = sum(s["total"] for s in all_stats)
        correct = sum(s["correct"] for s in all_stats)
        errors = sum(s["errors"] for s in all_stats)
        no_letter = sum(s["no_letter"] for s in all_stats)
        rows = [
            (
                Path(s["file"]).name,
                str(s["total"]),
                str(s["correct"]),
                str(s["errors"]),
                str(s["no_letter"]),
                f"{s['accuracy']:.4f}",
            )
            for s in all_stats
        ]
        if len(all_stats) > 1 and total:
            rows.append(
                (
                    "**OVERALL**",
                    str(total),
                    str(correct),
                    str(errors),
                    str(no_letter),
                    f"{correct / total:.4f}",
                )
            )

        headers = ("file", "total", "correct", "errors", "no_letter", "acc")
        aligns = (":---", "---:", "---:", "---:", "---:", "---:")
        widths = [
            max(len(headers[i]), len(aligns[i]), *(len(row[i]) for row in rows))
            for i in range(len(headers))
        ]

        def _fmt_row(row: tuple[str, ...], right_align: bool) -> str:
            cells = []
            for i, cell in enumerate(row):
                if right_align and i > 0:
                    cells.append(cell.rjust(widths[i]))
                else:
                    cells.append(cell.ljust(widths[i]))
            return "| " + " | ".join(cells) + " |"

        def _fmt_sep() -> str:
            cells = []
            for i, align in enumerate(aligns):
                pad = widths[i] - len(align)
                if align.endswith(":") and not align.startswith(":"):
                    cells.append("-" * pad + align)
                else:
                    cells.append(align + "-" * pad)
            return "| " + " | ".join(cells) + " |"

        print(_fmt_row(headers, right_align=False))
        print(_fmt_sep())
        for row in rows:
            print(_fmt_row(row, right_align=True))


if __name__ == "__main__":
    main()
