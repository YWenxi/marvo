"""The eval phase: score a Solver HF on fixed external benchmarks.

Replaces v1's ``eval_solver.sh`` + ``challenger_explore/eval_solver.py`` +
``compute_metrics.py`` with an in-process async pass over the served Solver
(the same ``SolverClient`` the collection filter uses). Responses are written
in v1's ``solver_responses_{tool,direct}.jsonl`` format, and the aggregate
metrics (``acc_tool_at_n`` / ``acc_margin_at_n`` / ``uncertainty_*_at_n``) are
computed with a faithful port of v1's ``compute_metrics.py`` — including its
own gpqa-style letter extraction — so cross-version scores are comparable.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import string
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from examples.marvo.client import SolverClient
from examples.marvo.config import EvalBenchmark
from examples.marvo.data.images import read_jsonl, resolve_image_path
from examples.marvo.mcq import extract_mc_letter_boxed
from examples.marvo.models.base import ModelPlugin

logger = logging.getLogger(__name__)

# --- letter extraction + uncertainty (port of v1's compute_metrics.py) ----------
_DEFAULT_VALID_LETTERS = list(string.ascii_uppercase[:8])


def _strip_chain_of_thought(text: str) -> str:
    if not text:
        return ""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[-1]
    return text


def extract_mc_letter(response: str, valid_letters=_DEFAULT_VALID_LETTERS) -> str | None:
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
    # standalone letter, since 'A'/'I' often appear as English words.
    paren_candidates = re.findall(r"\(([A-Z])\)", text)
    for letter in reversed(paren_candidates):
        letter = letter.upper()
        if letter in valid:
            return letter

    candidates = re.findall(r"\b([A-Z])\b", text)
    # Prefer non-{A,I} candidates first; only fall back to A/I if nothing else
    # matches, since they are common English words.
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


def _uncertainty(letters: list[str | None], pseudo: str | None = None) -> tuple[float, str | None, float, int]:
    """(uncertainty, pseudo_label, p_hat, n_no_format) over committed letters."""
    n_no_format = sum(1 for l in letters if l is None)
    committed = [l for l in letters if l is not None]
    if not committed:
        return 0.0, None, 0.0, n_no_format
    if pseudo is None:
        pseudo = Counter(committed).most_common(1)[0][0]
    p_hat = sum(1 for l in committed if l == pseudo) / len(committed)
    return 1.0 - 2.0 * abs(p_hat - 0.5), pseudo, p_hat, n_no_format


def _extract_letter_scored(record: dict) -> str | None:
    """Score-time letter extraction for one response record.

    The response row carries ``mcq_text`` (the full question+options), so use
    the tolerant option-content-aware extractor (models that box CONTENT —
    ``\\boxed{'A) white'}``, ``\\boxed{'right'}`` — would otherwise all score
    None here; measured 2026-08-31: PyVision-Video-7B-SFT's strict V* eval
    read 0.136 with the strict extractor vs 0.712 tolerant, an artifact).
    Falls back to the v1-strict extractor for legacy rows without mcq_text.
    """
    span = record.get('pred_ans') or ''
    mcq_text = record.get('mcq_text')
    if mcq_text:
        return extract_mc_letter_boxed(span, mcq_text)
    return extract_mc_letter(span)


def _per_question_metrics(qid: str, tool_records: list[dict], direct_records: list[dict]) -> dict:
    tool_records = sorted(tool_records, key=lambda r: r.get('sample_idx', 0))
    direct_records = sorted(direct_records, key=lambda r: r.get('sample_idx', 0))

    letters_tool = [_extract_letter_scored(r) for r in tool_records]
    letters_direct = [_extract_letter_scored(r) for r in direct_records]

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


# --- the eval pass ---------------------------------------------------------------
@dataclass
class EvalJob:
    solver_model: str | ModelPlugin
    api_url: str
    benchmark: EvalBenchmark
    out_dir: str
    round_tag: str
    n_samples: int = 1
    temperature: float = 0.0
    repetition_penalty: float = 1.05
    max_tokens: int = 10240
    max_tool_turns: int = 10
    modes: str = "both"          # tool | direct | code | pyvision | both (=tool+direct) | all
    num_workers: int = 64
    summary_csv: str = ""
    save_trace: bool = True      # write solver_trace_{mode}.jsonl (full tool-loop traces)
    # Reference-faithful pyvision eval (no hint/injection/guards/force-commit);
    # must match the training regime for honest in-training numbers.
    pyvision_strict: bool = False


def _mode_list(modes: str) -> list[str]:
    if modes == "both":
        return ["tool", "direct"]
    if modes == "all":
        return ["tool", "code", "direct"]
    # Explicit single mode or comma-separated list ("pyvision,direct").
    return [m.strip() for m in modes.split(",")]


def _question_image_data_url(image_root: str, rel_path: str) -> str:
    """The raw image file bytes as a data URL (matches v1's eval_solver)."""
    full = resolve_image_path(image_root or None, rel_path)
    b64 = base64.b64encode(full.read_bytes()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def _pair_metrics(by_qid: dict, mode_a: str, mode_b: str) -> list[dict]:
    """Paired per-question metrics for two modes (the columns keep their
    historical tool/direct names even when mode_a is code — documented in the
    module docstring)."""
    common = sorted(q for q, m in by_qid.items() if m.get(mode_a) and m.get(mode_b))
    return [
        _per_question_metrics(q, by_qid[q][mode_a], by_qid[q][mode_b]) for q in common
    ]


def _write_metrics_files(out_dir: Path, suffix: str, per_question: list[dict]) -> dict:
    with (out_dir / f"per_question_metrics{suffix}.jsonl").open("w") as f:
        for r in per_question:
            f.write(json.dumps(r) + "\n")
    aggregate = _aggregate(per_question)
    with (out_dir / f"aggregate_metrics{suffix}.json").open("w") as f:
        json.dump(aggregate, f, indent=2)
    return aggregate


async def run_eval_async(job: EvalJob) -> dict:
    """Run one benchmark against the served Solver; returns the aggregate."""
    questions = list(read_jsonl(job.benchmark.questions))
    mode_list = _mode_list(job.modes)
    clients = {
        mode: SolverClient(
            api_url=job.api_url,
            mode=mode,
            model=job.solver_model,
            n_samples=job.n_samples,
            temperature=job.temperature,
            repetition_penalty=job.repetition_penalty,
            max_tokens=job.max_tokens,
            max_tool_turns=job.max_tool_turns,
            concurrency=job.num_workers,
            pyvision_strict=job.pyvision_strict,
        )
        for mode in mode_list
    }

    out_dir = Path(job.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    response_files = {
        mode: (out_dir / f"solver_responses_{mode}.jsonl").open("w")
        for mode in mode_list
    }
    trace_files = {
        mode: (out_dir / f"solver_trace_{mode}.jsonl").open("w")
        for mode in mode_list
        if job.save_trace and mode != "direct"
    }

    sem = asyncio.Semaphore(job.num_workers)

    async def _one(idx: int, rec: dict) -> None:
        qid = str(rec.get("question_id", idx))
        label = str(rec.get("label", "")).strip().upper()
        category = str(rec.get("category", ""))
        data_url = await asyncio.to_thread(
            _question_image_data_url, job.benchmark.image_root, rec.get("image", ""),
        )
        async with sem:
            for mode, client in clients.items():
                results = await client.solve_many(data_url, rec["text"])
                for sample_idx, r in enumerate(results):
                    response_files[mode].write(json.dumps({
                        "question_id": qid,
                        "sample_idx": sample_idx,
                        "label": label,
                        "category": category,
                        "pred_ans": r.raw_answer,
                        "status": r.status,
                        "num_turns": r.num_turns,
                        # carried for score-time option-content extraction
                        # (_extract_letter_scored); additive, not read by v1.
                        "mcq_text": rec["text"],
                    }) + "\n")
                    trace_file = trace_files.get(mode)
                    if trace_file is not None and r.trace is not None:
                        trace_file.write(json.dumps({
                            "question_id": qid,
                            "sample_idx": sample_idx,
                            "trace": r.trace,
                        }) + "\n")

    tasks = [_one(i, rec) for i, rec in enumerate(questions)]
    for fut in tqdm(asyncio.as_completed(tasks), total=len(tasks),
                    desc=f"eval[{job.benchmark.name}]"):
        await fut

    for fh in response_files.values():
        fh.close()
    for fh in trace_files.values():
        fh.close()
    for client in clients.values():
        await client.aclose()

    # Score with the compute_metrics port.
    by_qid: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for mode in mode_list:
        for line in (out_dir / f"solver_responses_{mode}.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            by_qid[r["question_id"]][mode].append(r)

    # Pair each tool-loop mode against direct. The standard (unnamed-suffix)
    # files carry the tool-vs-direct pair when available for backwards
    # compatibility; every other tool-loop mode gets suffixed files. A run
    # without "direct" falls back to pairing the single mode with itself (the
    # historical single-mode behavior, reported under the tool column names
    # for a consistent summary schema).
    tool_like = [m for m in mode_list if m != "direct"]
    pairs: list[tuple[str, str, str]] = []  # (suffix, mode_a, mode_b)
    if "direct" in mode_list and tool_like:
        primary = "tool" if "tool" in tool_like else tool_like[0]
        pairs.append(("", primary, "direct"))
        pairs.extend((f"_{m}", m, "direct") for m in tool_like if m != primary)
    else:
        mode = mode_list[0]
        pairs.append(("", mode, mode))

    aggregates: dict[str, dict] = {}
    for suffix, mode_a, mode_b in pairs:
        aggregates[suffix] = _write_metrics_files(
            out_dir, suffix, _pair_metrics(by_qid, mode_a, mode_b),
        )
        o = aggregates[suffix]["overall"]
        print(
            f"[eval:{job.benchmark.name}] round={job.round_tag} n={o['num_questions']} "
            f"acc_{mode_a}={o['acc_tool_at_n']:.4f} acc_{mode_b}={o['acc_direct_at_n']:.4f} "
            f"acc_margin={o['acc_margin_at_n']:+.4f} -> {out_dir}"
        )

    aggregate = aggregates[""]
    if job.summary_csv:
        _append_summary_row(job.summary_csv, job.round_tag, aggregate["overall"])
    return aggregate


def _append_summary_row(csv_path: str, round_tag: str, overall: dict) -> None:
    """Append one overall row to the cross-round summary CSV (idempotent by round)."""
    float_cols = ["acc_tool_at_n", "acc_direct_at_n", "acc_margin_at_n",
                  "uncertainty_tool_at_n", "uncertainty_direct_at_n", "uncertainty_margin_at_n"]
    header = ["round", "num_questions"] + float_cols
    row = [str(round_tag), str(overall.get("num_questions", ""))] + [
        f"{overall.get(c, 0.0):.4f}" for c in float_cols
    ]
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    kept = []
    if Path(csv_path).exists():
        lines = [l.rstrip("\n") for l in Path(csv_path).read_text().splitlines() if l.strip()]
        if lines and lines[0].split(",") == header:
            lines = lines[1:]
        kept = [l for l in lines if l.split(",", 1)[0] != str(round_tag)]
    kept.append(",".join(row))
    with open(csv_path, "w") as f:
        f.write(",".join(header) + "\n")
        f.write("\n".join(kept) + "\n")


def run_eval(job: EvalJob) -> dict:
    return asyncio.run(run_eval_async(job))


__all__ = ["EvalJob", "run_eval", "run_eval_async"]
