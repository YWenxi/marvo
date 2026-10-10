"""Compute Challenger evaluation metrics from solver responses.

Reads ``solver_responses_tool.jsonl`` and ``solver_responses_direct.jsonl``
emitted by ``eval_solver.py`` and computes the four metrics defined in
``README.md``:

- ``acc-margin@n``       = mean over i of ( acc_tool_i - acc_direct_i )
- ``uncertainty-tool@n`` = 1 - 2 * | p_hat_tool - 0.5 |
- ``uncertainty-direct@n`` = 1 - 2 * | p_hat_direct - 0.5 |
- ``uncertainty-margin@n`` = uncertainty_tool@n - uncertainty_direct@n

where ``p_hat`` is the empirical agreement of the n samples with the majority
(pseudo-label), computed over committed letters only (no_format / no_letter
samples are excluded from the pseudo-label vote and from p_hat).

Outputs:
- ``per_question_metrics.jsonl`` — one record per question_id.
- ``aggregate_metrics.json``     — overall + per-category means.
- A markdown table on stdout.
"""

from __future__ import annotations

import argparse
import json
import re
import string
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path


# --- gpqa-style letter extraction (mirrors slime/rollout/rm_hub/gpqa.py) ---
DEFAULT_VALID_LETTERS = list(string.ascii_uppercase[:8])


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
    """Best-effort extraction of the selected option letter (gpqa style)."""
    if not response:
        return None

    text = _strip_chain_of_thought(response)
    patterns = [
        r"(?:answer|option|choice)\s*(?:is|:)?\s*([A-Z])",
        r"([A-Z])\s*(?:is\s*(?:the)?\s*correct)",
        r"final\s*(?:answer|option)\s*(?:is|:)?\s*([A-Z])",
    ]

    valid = {letter.upper() for letter in valid_letters}
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            letter = match.group(1).upper()
            if letter in valid:
                return letter

    # Parenthesized letters like "(C)" are a stronger signal than a bare
    # standalone letter, since 'A'/'I' often appear as English words inside
    # reproduced option text (e.g. "(C) A white neon sign").
    paren_candidates = re.findall(r"\(([A-Z])\)", text)
    for letter in reversed(paren_candidates):
        letter = letter.upper()
        if letter in valid:
            return letter

    candidates = re.findall(r"\b([A-Z])\b", text)
    # Prefer non-{A,I} candidates first; only fall back to A/I if nothing
    # else matches, since they are common English words.
    preferred = [l for l in candidates if l.upper() not in {'A', 'I'}]
    for letter in reversed(preferred):
        letter = letter.upper()
        if letter in valid:
            return letter
    for letter in reversed(candidates):
        letter = letter.upper()
        if letter in valid:
            return letter

    return None


def _load_jsonl(path: Path) -> list[dict]:
    out = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def _group_by_qid(records: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        out[r['question_id']].append(r)
    return out


def _uncertainty(
    letters: list[str | None], pseudo: str | None = None,
) -> tuple[float, str | None, float, int]:
    """Return (uncertainty, pseudo_label, p_hat, n_no_format).

    ``pseudo=None`` -> pseudo-label is the majority over committed letters.
    ``pseudo`` set (e.g. the gold letter) -> use that shared label, so tool and
    direct uncertainties are comparable for the margin. p_hat is the share of
    committed letters that match the pseudo-label. ``n_no_format`` counts
    samples that returned None (no extractable letter).
    """
    n_no_format = sum(1 for l in letters if l is None)
    committed = [l for l in letters if l is not None]
    if not committed:
        return 0.0, None, 0.0, n_no_format
    if pseudo is None:
        pseudo = Counter(committed).most_common(1)[0][0]
    p_hat = sum(1 for l in committed if l == pseudo) / len(committed)
    return 1.0 - 2.0 * abs(p_hat - 0.5), pseudo, p_hat, n_no_format


def _per_question_metrics(
    qid: str,
    tool_records: list[dict],
    direct_records: list[dict],
) -> dict:
    # Stable sample order so that "per-i acc margin" is at least reproducible
    # across runs (eval_solver uses imap_unordered).
    tool_records = sorted(tool_records, key=lambda r: r.get('sample_idx', 0))
    direct_records = sorted(direct_records, key=lambda r: r.get('sample_idx', 0))

    letters_tool = [extract_mc_letter(r.get('pred_ans') or '') for r in tool_records]
    letters_direct = [extract_mc_letter(r.get('pred_ans') or '') for r in direct_records]

    gold = (tool_records[0].get('label') or direct_records[0].get('label') or '').strip().upper()
    category = tool_records[0].get('category') or direct_records[0].get('category') or ''

    n = min(len(letters_tool), len(letters_direct))
    if n == 0:
        raise ValueError(f"qid={qid}: no responses in at least one mode")

    acc_tool_per_i = [1.0 if (l is not None and l == gold) else 0.0 for l in letters_tool[:n]]
    acc_direct_per_i = [1.0 if (l is not None and l == gold) else 0.0 for l in letters_direct[:n]]

    acc_tool = sum(acc_tool_per_i) / n
    acc_direct = sum(acc_direct_per_i) / n
    acc_margin = sum(t - d for t, d in zip(acc_tool_per_i, acc_direct_per_i)) / n

    unc_tool, pseudo_tool, p_tool, no_fmt_tool = _uncertainty(letters_tool[:n])
    unc_direct, pseudo_direct, p_direct, no_fmt_direct = _uncertainty(letters_direct[:n])
    # Gold-anchored: same pseudo-label for both modes so the margin is comparable.
    unc_tool_gold, _, _, _ = _uncertainty(letters_tool[:n], pseudo=gold)
    unc_direct_gold, _, _, _ = _uncertainty(letters_direct[:n], pseudo=gold)

    return {
        'question_id': qid,
        'category': category,
        'gold_label': gold,
        'n': n,
        'acc_tool_at_n': acc_tool,
        'acc_direct_at_n': acc_direct,
        'acc_margin_at_n': acc_margin,
        'pseudo_tool': pseudo_tool,
        'pseudo_direct': pseudo_direct,
        'p_hat_tool': p_tool,
        'p_hat_direct': p_direct,
        'uncertainty_tool_at_n': unc_tool,
        'uncertainty_direct_at_n': unc_direct,
        'uncertainty_margin_at_n': unc_tool_gold - unc_direct_gold,
        'n_no_format_tool': no_fmt_tool,
        'n_no_format_direct': no_fmt_direct,
    }


_AGG_KEYS = (
    'acc_tool_at_n',
    'acc_direct_at_n',
    'acc_margin_at_n',
    'uncertainty_tool_at_n',
    'uncertainty_direct_at_n',
    'uncertainty_margin_at_n',
)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _aggregate(per_question: list[dict]) -> dict:
    overall = {k: _mean([r[k] for r in per_question]) for k in _AGG_KEYS}
    overall['num_questions'] = len(per_question)

    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in per_question:
        by_cat[r['category']].append(r)
    by_category = {
        cat: {**{k: _mean([r[k] for r in rows]) for k in _AGG_KEYS}, 'num_questions': len(rows)}
        for cat, rows in sorted(by_cat.items())
    }
    return {'overall': overall, 'by_category': by_category}


def _markdown_table(aggregate: dict) -> str:
    headers = ('group', 'n_q', 'acc_tool', 'acc_direct', 'acc_margin',
               'unc_tool', 'unc_direct', 'unc_margin')
    rows = []
    for cat, vals in aggregate['by_category'].items():
        rows.append((
            cat,
            str(vals['num_questions']),
            f"{vals['acc_tool_at_n']:.4f}",
            f"{vals['acc_direct_at_n']:.4f}",
            f"{vals['acc_margin_at_n']:+.4f}",
            f"{vals['uncertainty_tool_at_n']:.4f}",
            f"{vals['uncertainty_direct_at_n']:.4f}",
            f"{vals['uncertainty_margin_at_n']:+.4f}",
        ))
    o = aggregate['overall']
    rows.append((
        '**OVERALL**',
        str(o['num_questions']),
        f"{o['acc_tool_at_n']:.4f}",
        f"{o['acc_direct_at_n']:.4f}",
        f"{o['acc_margin_at_n']:+.4f}",
        f"{o['uncertainty_tool_at_n']:.4f}",
        f"{o['uncertainty_direct_at_n']:.4f}",
        f"{o['uncertainty_margin_at_n']:+.4f}",
    ))

    aligns = (':---', '---:', '---:', '---:', '---:', '---:', '---:', '---:')
    widths = [
        max(len(headers[i]), len(aligns[i]), *(len(row[i]) for row in rows))
        for i in range(len(headers))
    ]

    def _fmt(row, right_align):
        cells = []
        for i, cell in enumerate(row):
            cells.append(cell.rjust(widths[i]) if right_align and i > 0 else cell.ljust(widths[i]))
        return "| " + " | ".join(cells) + " |"

    def _sep():
        cells = []
        for i, a in enumerate(aligns):
            pad = widths[i] - len(a)
            cells.append(('-' * pad + a) if a.endswith(':') and not a.startswith(':') else (a + '-' * pad))
        return "| " + " | ".join(cells) + " |"

    lines = [_fmt(headers, False), _sep()]
    lines.extend(_fmt(r, True) for r in rows)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Compute Challenger metrics (acc-margin@n + uncertainty@n) from solver responses.",
    )
    p.add_argument('--responses_dir', type=Path, required=True,
                   help='Directory containing solver_responses_{tool,direct}.jsonl.')
    p.add_argument('--save_path', type=Path, required=True,
                   help='Output directory for per_question_metrics.jsonl + aggregate_metrics.json.')
    args = p.parse_args(argv)

    args.save_path.mkdir(parents=True, exist_ok=True)
    tool_path = args.responses_dir / "solver_responses_tool.jsonl"
    direct_path = args.responses_dir / "solver_responses_direct.jsonl"
    if not tool_path.exists() or not direct_path.exists():
        raise FileNotFoundError(
            f"Expected both files in {args.responses_dir}: solver_responses_tool.jsonl, "
            f"solver_responses_direct.jsonl"
        )

    tool_by_qid = _group_by_qid(_load_jsonl(tool_path))
    direct_by_qid = _group_by_qid(_load_jsonl(direct_path))

    common = sorted(set(tool_by_qid) & set(direct_by_qid))
    missing_tool = sorted(set(direct_by_qid) - set(tool_by_qid))
    missing_direct = sorted(set(tool_by_qid) - set(direct_by_qid))
    if missing_tool:
        print(f"[compute_metrics] WARN: {len(missing_tool)} qids missing tool responses (skipped)")
    if missing_direct:
        print(f"[compute_metrics] WARN: {len(missing_direct)} qids missing direct responses (skipped)")

    per_question = [
        _per_question_metrics(qid, tool_by_qid[qid], direct_by_qid[qid]) for qid in common
    ]

    pq_path = args.save_path / "per_question_metrics.jsonl"
    with pq_path.open('w') as f:
        for r in per_question:
            f.write(json.dumps(r) + '\n')

    aggregate = _aggregate(per_question)
    agg_path = args.save_path / "aggregate_metrics.json"
    with agg_path.open('w') as f:
        json.dump(aggregate, f, indent=2)

    print(f"[compute_metrics] {len(per_question)} questions -> {pq_path}")
    print(f"[compute_metrics] aggregate -> {agg_path}")
    print()
    print(_markdown_table(aggregate))


if __name__ == "__main__":
    main()
