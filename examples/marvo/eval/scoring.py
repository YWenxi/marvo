"""Per-question scoring + aggregation for benchmark predictions.

A prediction record (one per question per sample, written by the runner)::

    {"question_id", "sample_idx", "gold", "kind", "scorer", "meta",
     "response", "answer_span", "status", "num_turns"}

``score_prediction`` dispatches on ``scorer``:

  * ``mcq``             — letter extraction (boxed-tolerant with the question
                          text for content-boxers, strict fallback), exact.
  * ``math``            — the MATH-V port: find_math_answer + is_equal.
  * ``mathvista_free``  — MathVista free_form precision rules.
  * ``chartqa_relaxed`` — ChartQA relaxed accuracy vs the gold list.
  * ``tirbench``        — TIR-Bench per-task official rules (ocr containment,
                          word_search pair, spot_difference IoU, jigsaw
                          positional — the last two give FRACTIONAL credit).
  * ``llm_judge``       — the official PyVision-RL-Eval GPT-judge protocol
                          (eval/judge.py; rules-fallback via meta.rule_scorer
                          when no judge backend is configured).

``aggregate`` reports overall accuracy (mean over per-question mean-across-
samples, i.e. acc@n) plus a breakdown per meta dimension (version, level,
subject, category, ...).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from examples.marvo.eval.extract import (
    chartqa_relaxed_correct,
    find_math_answer,
    is_equal,
    mathvista_free_correct,
    tirbench_correct,
)
from examples.marvo.mcq import (
    content_letter_fallback,
    extract_mc_letter,
    extract_mc_letter_boxed,
)

# The boxed-content -> letter fallback lives in mcq.py (shared with the
# training reward, rewards/gold_answer.py — train/eval extraction parity);
# the private alias keeps this module's historical name working.
_content_letter_fallback = content_letter_fallback


def score_mcq(pred_span: str, gold_letter: str, question_text: str) -> tuple[str | None, bool]:
    letter = (
        extract_mc_letter_boxed(pred_span, question_text)
        or _content_letter_fallback(pred_span, question_text)
        or extract_mc_letter(pred_span)
    )
    return letter, letter is not None and letter == gold_letter.strip().upper()


def score_math(pred_span: str, gold: str) -> tuple[str, bool]:
    pred = find_math_answer(pred_span)
    gt = find_math_answer(str(gold))
    if is_equal(pred, gt):
        return pred, True
    # Numeric fallback at is_equal's own tolerance (round-2): MathVerse golds
    # carry free-form unit words find_math_answer doesn't strip ("2191.7
    # metres"), and predictions likewise ("2191.7 km").
    from examples.marvo.eval.extract import extract_last_number
    pn, gn = extract_last_number(pred), extract_last_number(gt)
    if pn is not None and gn is not None:
        return pred, round(pn, 2) == round(gn, 2)
    return pred, False


def score_prediction(pred: dict, question_text: str, judge=None) -> dict:
    """Add extracted/correct fields to one prediction record (in-place copy).

    ``judge`` is an OfficialJudge for ``scorer == "llm_judge"`` rows; when
    None (no judge backend configured), those rows fall back to the rule
    scorer named in ``pred["meta"]["rule_scorer"]`` (rules-fallback mode,
    stamped into the metrics by the runner)."""
    span = pred.get("answer_span") or pred.get("response") or ""
    scorer = pred["scorer"]
    gold = pred["gold"]
    if pred.get("status") in ("error", "abort"):
        extracted, correct = None, False
    elif scorer == "llm_judge":
        from examples.marvo.eval.judge import judge_input

        if "_judge_verdict" in pred:
            # Pre-judged by the runner's batch judge pass.
            extracted, correct = pred.get("_judge_extracted"), pred["_judge_verdict"]
        else:
            extracted = judge_input(str(pred.get("response") or span))
            if extracted is None:
                # Official: no boxed content -> scored 0 without a judge call.
                correct = 0.0
            elif judge is None:
                # Rules fallback: re-dispatch on the benchmark's own rule scorer.
                rule = pred.get("meta", {}).get("rule_scorer")
                if not rule:
                    raise ValueError("llm_judge row without meta.rule_scorer fallback")
                return score_prediction({**pred, "scorer": rule}, question_text)
            else:
                ice_set = pred.get("meta", {}).get("ice_set", "math")
                correct = float(
                    judge.judge(question_text, str(gold), extracted, ice_set)
                )
    elif scorer == "mcq":
        extracted, correct = score_mcq(span, str(gold), question_text)
    elif scorer == "math":
        extracted, correct = score_math(span, str(gold))
    elif scorer == "mathvista_free":
        extracted = find_math_answer(span) or span.strip()[:80]
        correct = mathvista_free_correct(
            span, str(gold),
            pred.get("meta", {}).get("answer_type", "text"),
            pred.get("meta", {}).get("precision", ""),
        )
    elif scorer == "chartqa_relaxed":
        extracted = span.strip()[:80]
        correct = chartqa_relaxed_correct(span, list(gold))
    elif scorer == "tirbench":
        meta = pred.get("meta", {})
        extracted, correct = tirbench_correct(
            str(meta.get("category", "")), span,
            str(pred.get("response") or span), str(gold), meta,
        )
    else:
        raise ValueError(f"unknown scorer {scorer!r}")
    # float, not bool: tirbench partial credit (bool coerces cleanly: 0.0/1.0)
    return {**pred, "extracted": extracted, "correct": float(correct)}


def aggregate(scored: list[dict], breakdown_keys: list[str] | None = None) -> dict:
    """acc@n (=avg@n) + pass@n + maj@n overall, per-meta breakdowns, format counts."""
    by_qid: dict[str, list[dict]] = defaultdict(list)
    for r in scored:
        by_qid[r["question_id"]].append(r)

    per_q = []
    for qid, rows in by_qid.items():
        rows = sorted(rows, key=lambda r: r.get("sample_idx", 0))
        scores = [float(r["correct"]) for r in rows]
        # Majority vote over extracted answers (MCQ only): most common
        # non-null extraction scored against gold. Ties -> first-seen.
        maj = None
        if rows[0]["kind"] == "mcq":
            tally: dict[str, int] = {}
            for r in rows:
                x = r.get("extracted")
                if x is not None:
                    tally[str(x)] = tally.get(str(x), 0) + 1
            if tally:
                top = max(tally, key=tally.get)
                maj = 1.0 if top == str(rows[0]["gold"]).strip().upper() else 0.0
        per_q.append({
            "question_id": qid,
            "kind": rows[0]["kind"],
            "meta": rows[0].get("meta", {}),
            # float(): tirbench's spot_difference/jigsaw judges give partial credit
            "acc": sum(scores) / len(scores),
            "pass": max(scores),
            "maj": maj,
            "n_no_format": sum(1 for r in rows if r.get("status") == "no_format"),
            "n_error": sum(1 for r in rows if r.get("status") == "error"),
            "n": len(rows),
        })

    def _mean(rows, key):
        return sum(r[key] for r in rows) / len(rows) if rows else 0.0

    overall = {
        "num_questions": len(per_q),
        "accuracy": _mean(per_q, "acc"),           # avg@n
        "pass_at_n": _mean(per_q, "pass"),
        "n_no_format": sum(r["n_no_format"] for r in per_q),
        "n_error": sum(r["n_error"] for r in per_q),
    }
    maj_rows = [r for r in per_q if r["maj"] is not None]
    if len(maj_rows) == len(per_q) and maj_rows:
        overall["maj_at_n"] = _mean(maj_rows, "maj")

    if breakdown_keys is None:
        keys = {k for r in per_q for k in r["meta"]}
        breakdown_keys = sorted(keys)
    breakdowns: dict[str, dict] = {}
    for key in breakdown_keys:
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in per_q:
            value = str(r["meta"].get(key, ""))
            if value:
                groups[value].append(r)
        # Skip degenerate dimensions (single group = overall in disguise).
        if len(groups) <= 1:
            continue
        breakdowns[key] = {
            v: {"num_questions": len(rows), "accuracy": _mean(rows, "acc")}
            for v, rows in sorted(groups.items())
        }

    # Per-kind accuracies for mixed benchmarks (mathvista/mathverse/mathvision).
    by_kind: dict[str, list[dict]] = defaultdict(list)
    for r in per_q:
        by_kind[r["kind"]].append(r)
    overall["by_kind"] = {
        k: {"num_questions": len(rows), "accuracy": _mean(rows, "acc")}
        for k, rows in sorted(by_kind.items())
    }
    return {"overall": overall, "breakdowns": breakdowns}


def write_metrics(out_dir: str | Path, mode: str, scored: list[dict],
                  extra: dict | None = None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"predictions_{mode}.jsonl").open("w") as f:
        for r in scored:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    agg = aggregate(scored)
    if extra:
        agg.update(extra)
    with (out / f"metrics_{mode}.json").open("w") as f:
        json.dump(agg, f, indent=2, ensure_ascii=False)
    return agg


__all__ = ["score_prediction", "aggregate", "write_metrics", "score_mcq", "score_math"]
