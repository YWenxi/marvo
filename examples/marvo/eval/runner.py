"""The benchmark eval pass: run EvalQuestions against a served model.

Mirrors ``pipeline/eval_phase.run_eval_async`` (one async task per question,
per-mode SolverClient, tqdm progress, jsonl outputs) but generalized over
question kinds: a benchmark mixes MCQ and free-form questions, so the runner
keeps one client per (mode, answer_kind) pair and routes questions to it.

Outputs under ``out_dir/<benchmark>/``:
  * ``predictions_<mode>.jsonl`` — one row per question per sample with the
    full response, extraction, and correctness (re-scorable offline);
  * ``metrics_<mode>.json``      — overall accuracy + meta breakdowns;
and one appended row per mode in ``<out_dir>/summary.csv``.
"""

from __future__ import annotations

import asyncio
import csv
import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from examples.marvo.client import SolverClient
from examples.marvo.eval.benchmarks import Benchmark
from examples.marvo.eval.judge import get_judge, judge_input
from examples.marvo.eval.questions import question_data_url
from examples.marvo.eval.scoring import score_prediction, write_metrics
from examples.marvo.models.base import ModelPlugin

logger = logging.getLogger(__name__)


def _prejudge(mode_preds: list[dict], judge) -> None:
    """Batch-judge llm_judge rows concurrently (16 threads); caches
    ``_judge_verdict``/``_judge_extracted`` on each pred for score_prediction."""
    from concurrent.futures import ThreadPoolExecutor

    rows = [p for p in mode_preds if p["scorer"] == "llm_judge"
            and p.get("status") not in ("error", "abort")]

    def work(p: dict) -> None:
        ext = judge_input(str(p.get("response") or p.get("answer_span") or ""))
        p["_judge_extracted"] = ext
        if ext is None:
            p["_judge_verdict"] = 0.0  # official: no boxed content -> 0
            return
        ok = judge.judge(p["prompt"], str(p["gold"]), ext,
                         p.get("meta", {}).get("ice_set", "math"))
        p["_judge_verdict"] = float(ok)

    with ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(work, rows))


@dataclass
class BenchJob:
    """One benchmark against one served model."""

    solver_model: str | ModelPlugin
    api_url: str
    benchmark: Benchmark
    out_dir: str
    modes: list[str]                    # e.g. ["pyvision"] or ["pyvision", "direct"]
    n_samples: int = 1
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int | None = None
    min_p: float | None = None
    repetition_penalty: float = 1.0
    max_tokens: int = 10240
    max_tool_turns: int = 20   # tightened from official 50 (2026-09-11 turn-stats analysis: -0.001 acc, kills straggler tail)
    max_workers: int = 64
    pyvision_strict: bool = True
    official_reference: bool = False     # released PyVision-RL-Eval protocol
    max_episode_retries: int = 5         # official eval_gpt_pl.py uses 40;
                                         # 5 bounds the doomed-question tail
    max_images: int = 50                 # official episode image cap; training
                                         # inter-round evals tighten it (20)
    sandbox_timeout: float | None = None  # None = auto (300s official/30s strict)
    summary_csv: str = ""
    tag: str = ""                       # summary-csv row label (e.g. ckpt name)


def _client(job: BenchJob, mode: str, answer_kind: str) -> SolverClient:
    return SolverClient(
        api_url=job.api_url,
        mode=mode,
        model=job.solver_model,
        n_samples=job.n_samples,
        temperature=job.temperature,
        top_p=job.top_p,
        top_k=job.top_k,
        min_p=job.min_p,
        repetition_penalty=job.repetition_penalty,
        max_tokens=job.max_tokens,
        max_tool_turns=job.max_tool_turns,
        concurrency=job.max_workers,
        pyvision_strict=job.pyvision_strict,
        pyvision_official=job.official_reference,
        pyvision_max_images=job.max_images,
        pyvision_timeout=job.sandbox_timeout,
        answer_kind=answer_kind,
    )


async def _eval_bench(job: BenchJob, sem: asyncio.Semaphore,
                      position: int = 0) -> dict[str, dict]:
    """Eval one benchmark against the served model; ``sem`` is shared with
    other benchmarks when running flattened (see ``run_benchmarks_async``).

    Returns {mode: aggregate} for one benchmark."""
    questions = job.benchmark.questions
    # one client per (mode, answer_kind): free-form questions get the
    # letter-agnostic prompts/commit contract.
    kinds = sorted({("free" if q.kind in ("open", "math") else "mcq") for q in questions})
    clients = {(m, k): _client(job, m, k) for m in job.modes for k in kinds}

    out_dir = Path(job.out_dir) / job.benchmark.name
    out_dir.mkdir(parents=True, exist_ok=True)
    preds: dict[str, list[dict]] = defaultdict(list)
    # Raw predictions are appended AS THEY ARRIVE (raw_predictions_<mode>.jsonl)
    # so a crash mid-benchmark loses nothing; the scored predictions_<mode>.jsonl
    # is written at the end.
    raw_files = {
        m: (out_dir / f"raw_predictions_{m}.jsonl").open("w") for m in job.modes
    }
    # Official protocol: chronically failing samples (still error/abort after
    # max_episode_retries re-runs) are DROPPED from the scored set, exactly as
    # the official harness omits never-succeeding items from the denominator.
    n_excluded: dict[str, int] = defaultdict(int)

    async def _one(idx: int, q) -> None:
        data_url = await asyncio.to_thread(question_data_url, q)
        async with sem:
            for mode in job.modes:
                kind = "free" if q.kind in ("open", "math") else "mcq"
                client = clients[(mode, kind)]
                results = await client.solve_many(data_url, q.prompt)
                if job.official_reference:
                    for _ in range(job.max_episode_retries):
                        bad = [i for i, r in enumerate(results)
                               if r.status in ("error", "abort")]
                        if not bad:
                            break
                        fresh = await client.solve_many(
                            data_url, q.prompt, n_samples=len(bad))
                        for i, r in zip(bad, fresh):
                            results[i] = r
                    kept = [r for r in results
                            if r.status not in ("error", "abort")]
                    n_excluded[mode] += len(results) - len(kept)
                    results = kept
                for sample_idx, r in enumerate(results):
                    rec = {
                        "question_id": q.qid,
                        "sample_idx": sample_idx,
                        "gold": q.gold,
                        "kind": q.kind,
                        "scorer": q.scorer,
                        "meta": q.meta,
                        "prompt": q.prompt,
                        "response": r.response or r.raw_answer,
                        "answer_span": r.raw_answer,
                        "status": r.status,
                        "error": r.error,
                        "num_turns": r.num_turns,
                    }
                    preds[mode].append(rec)
                    raw_files[mode].write(json.dumps(rec, ensure_ascii=False) + "\n")

    tasks = [_one(i, q) for i, q in enumerate(questions)]
    for fut in tqdm(asyncio.as_completed(tasks), total=len(tasks),
                    desc=f"eval[{job.benchmark.name}]", position=position):
        await fut

    for fh in raw_files.values():
        fh.close()
    for client in clients.values():
        await client.aclose()

    aggregates: dict[str, dict] = {}
    judge = get_judge()
    uses_judge = any(q.scorer == "llm_judge" for q in questions)
    judge_label = None
    if uses_judge:
        judge_label = judge.model if judge is not None else "rules-fallback"
    for mode in job.modes:
        prompt_by_qid = {q.qid: q.prompt for q in questions}
        mode_preds = sorted(
            preds[mode], key=lambda p: (p["question_id"], p["sample_idx"]))
        if judge is not None:
            _prejudge(mode_preds, judge)
        scored = [
            score_prediction(p, prompt_by_qid[p["question_id"]], judge=judge)
            for p in mode_preds
        ]
        extra: dict = {}
        if job.official_reference:
            extra["protocol"] = "official_reference"
            extra["n_excluded_samples"] = n_excluded[mode]
            extra["max_episode_retries"] = job.max_episode_retries
        if judge_label:
            extra["judge"] = judge_label
        agg = write_metrics(out_dir, mode, scored, extra=extra or None)
        aggregates[mode] = agg
        o = agg["overall"]
        print(
            f"[eval:{job.benchmark.name}:{mode}] n={o['num_questions']} "
            f"acc={o['accuracy']:.4f} no_format={o['n_no_format']} err={o['n_error']}"
            + (f" (paper {job.benchmark.reference:.2f})" if job.benchmark.reference else "")
            + f" -> {out_dir}",
            flush=True,
        )
        if job.summary_csv:
            _append_summary(
                job.summary_csv, job.benchmark.name, mode, job.tag, o,
                job.benchmark.reference,
            )
    return aggregates


async def run_benchmarks_async(jobs: list[BenchJob]) -> dict[str, dict[str, dict]]:
    """Flatten several benchmarks into ONE shared worker pool.

    All benches' questions interleave under a single semaphore (sized to the
    largest job's max_workers), so one bench's long-tail stragglers overlap
    the next bench's bulk instead of idling the server between benches. Each
    bench is scored/written (metrics + summary row) the moment its own
    questions finish. Returns {benchmark_name: {mode: aggregate}}.
    """
    if not jobs:
        return {}
    sem = asyncio.Semaphore(max(j.max_workers for j in jobs))
    pairs = await asyncio.gather(
        *(_eval_bench(job, sem, position=i) for i, job in enumerate(jobs))
    )
    return {job.benchmark.name: agg for job, agg in zip(jobs, pairs)}


async def run_benchmark_async(job: BenchJob) -> dict[str, dict]:
    """Returns {mode: aggregate} for one benchmark."""
    return (await run_benchmarks_async([job]))[job.benchmark.name]


def _append_summary(csv_path: str, bench: str, mode: str, tag: str,
                    overall: dict, reference: float | None) -> None:
    """One row per (tag, benchmark, mode); idempotent re-writes."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["tag", "benchmark", "mode", "num_questions", "accuracy",
              "n_no_format", "n_error", "paper_reference"]
    row = {
        "tag": tag, "benchmark": bench, "mode": mode,
        "num_questions": overall["num_questions"],
        "accuracy": f"{overall['accuracy']:.4f}",
        "n_no_format": overall["n_no_format"], "n_error": overall["n_error"],
        "paper_reference": "" if reference is None else f"{reference:.2f}",
    }
    rows = []
    if path.exists():
        with path.open() as f:
            rows = [r for r in csv.DictReader(f)
                    if (r["tag"], r["benchmark"], r["mode"]) != (tag, bench, mode)]
    rows.append({k: str(v) for k, v in row.items()})
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)


def run_benchmark(job: BenchJob) -> dict[str, dict]:
    return asyncio.run(run_benchmark_async(job))


def rescore(bench_dir: str | Path, mode: str, judge=None) -> dict:
    """Re-score a finished/interrupted run's raw_predictions_<mode>.jsonl.

    Extraction/scoring tweaks never need regeneration: edit extract.py and
    re-run this over the raw responses. With ``judge`` (an OfficialJudge),
    llm_judge rows are re-judged by it (batched, 16 threads); without one
    they keep their rule-fallback scores.
    """
    bench_dir = Path(bench_dir)
    src = bench_dir / f"raw_predictions_{mode}.jsonl"
    if not src.exists():
        # pre-incremental-write runs only have the scored file; re-score it
        src = bench_dir / f"predictions_{mode}.jsonl"
    raw = [
        json.loads(l) for l in src.read_text().splitlines() if l.strip()
    ]
    if judge is not None:
        _prejudge(raw, judge)
    scored = [score_prediction(p, p.get("prompt", ""), judge=judge) for p in raw]
    extra = {"judge": judge.model} if judge is not None else None
    agg = write_metrics(bench_dir, mode, scored, extra=extra)
    o = agg["overall"]
    print(f"[rescore:{bench_dir.name}:{mode}] n={o['num_questions']} acc={o['accuracy']:.4f}")
    return agg


__all__ = ["BenchJob", "run_benchmark", "run_benchmark_async",
           "run_benchmarks_async", "rescore"]
