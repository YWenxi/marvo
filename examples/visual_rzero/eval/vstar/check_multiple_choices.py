"""CLI: score V* result JSONL files written by ``eval_vstar.py``.

Each record carries its own gold letter in ``label`` (populated from
``test_questions.jsonl``), so scoring iterates record-by-record and calls the
benchmark-agnostic ``score_record`` from :mod:`utils.multiple_choice` without
any changes to that module.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.multiple_choice import extract_mc_letter, score_record  # noqa: E402


def score_file(jsonl_path: str | Path) -> dict:
    path = Path(jsonl_path)
    total = 0
    correct = 0
    errors = 0
    no_letter = 0
    missing_label = 0

    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            total += 1
            if record.get("status") == "error":
                errors += 1

            label = (record.get("label") or "").strip().upper()
            if not label:
                missing_label += 1
                continue

            if extract_mc_letter(record.get("pred_ans") or "") is None:
                no_letter += 1
            if score_record(record, label) >= 1.0:
                correct += 1

    return {
        "file": str(path),
        "total": total,
        "correct": correct,
        "errors": errors,
        "no_letter": no_letter,
        "missing_label": missing_label,
        "accuracy": (correct / total) if total else 0.0,
    }


def _iter_jsonl_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(target.rglob("*.jsonl"))
    raise FileNotFoundError(target)


def _render_markdown(all_stats: list[dict]) -> str:
    total = sum(s["total"] for s in all_stats)
    correct = sum(s["correct"] for s in all_stats)
    errors = sum(s["errors"] for s in all_stats)
    no_letter = sum(s["no_letter"] for s in all_stats)
    missing_label = sum(s["missing_label"] for s in all_stats)

    rows = [
        (
            Path(s["file"]).name,
            str(s["total"]),
            str(s["correct"]),
            str(s["errors"]),
            str(s["no_letter"]),
            str(s["missing_label"]),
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
                str(missing_label),
                f"{correct / total:.4f}",
            )
        )

    headers = ("file", "total", "correct", "errors", "no_letter", "missing_label", "acc")
    aligns = (":---", "---:", "---:", "---:", "---:", "---:", "---:")
    widths = [
        max(len(headers[i]), len(aligns[i]), *(len(row[i]) for row in rows))
        for i in range(len(headers))
    ]

    def _fmt_row(row, right_align):
        cells = []
        for i, cell in enumerate(row):
            if right_align and i > 0:
                cells.append(cell.rjust(widths[i]))
            else:
                cells.append(cell.ljust(widths[i]))
        return "| " + " | ".join(cells) + " |"

    def _fmt_sep():
        cells = []
        for i, align in enumerate(aligns):
            pad = widths[i] - len(align)
            if align.endswith(":") and not align.startswith(":"):
                cells.append("-" * pad + align)
            else:
                cells.append(align + "-" * pad)
        return "| " + " | ".join(cells) + " |"

    lines = [_fmt_row(headers, right_align=False), _fmt_sep()]
    lines.extend(_fmt_row(row, right_align=True) for row in rows)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Score V* JSONL results using each record's `label` as the gold letter.",
    )
    parser.add_argument(
        "path",
        type=Path,
        help="JSONL result file or directory containing result_*.jsonl files.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit per-file stats as JSON instead of a markdown table.",
    )
    args = parser.parse_args(argv)

    files = _iter_jsonl_files(args.path)
    if not files:
        print(f"No .jsonl files found at {args.path}")
        return

    all_stats = [score_file(f) for f in files]

    if args.json:
        print(json.dumps(all_stats, indent=2))
    else:
        print(_render_markdown(all_stats))


if __name__ == "__main__":
    main()
