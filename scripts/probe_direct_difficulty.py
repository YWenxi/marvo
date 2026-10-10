#!/usr/bin/env python3
"""Direct-mode difficulty probe for solver training parquets.

Solves each MCQ in a solver-training parquet in DIRECT mode (no tools) with
n_samples solves against a served model, and reports:
  * avg@n  (mean pass rate = difficulty signal, band granularity 1/n)
  * maj@n  (majority-vote accuracy)
  * no_format count
per (server, parquet) job, as JSON lines to stdout / --out.

Usage:
  python3 scripts/probe_direct_difficulty.py \
      --parquet <path> --url http://127.0.0.1:8000/v1 \
      [--n 4] [--temp 1.0] [--concurrency 48] [--limit N] [--out probe.jsonl]
"""

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, "/root/slime-rzero")

from examples.marvo.client import SolverClient  # noqa: E402


async def probe(args) -> dict:
    table = pq.read_table(args.parquet, columns=["images", "metadata"])
    rows = table.to_pylist()
    if args.limit:
        rows = rows[: args.limit]
    client = SolverClient(
        api_url=args.url,
        mode="direct",
        model="qwen2_5_vl",
        n_samples=args.n,
        temperature=args.temp,
        max_tokens=args.max_tokens,
        concurrency=args.concurrency,
    )

    sem = asyncio.Semaphore(args.question_concurrency)
    done = 0

    async def one(row):
        nonlocal done
        async with sem:
            results = await client.solve_many(
                row["images"][0], row["metadata"]["mcq_text"], n_samples=args.n
            )
            done += 1
            if done % 100 == 0:
                print(f"  [{done}/{len(rows)}]", file=sys.stderr, flush=True)
            gold = row["metadata"]["gold_label"]
            letters = [r.pred_letter for r in results]
            nf = sum(1 for r in results if r.status != "success")
            votes = [l for l in letters if l is not None]
            maj = Counter(votes).most_common(1)[0][0] if votes else None
            return {
                "gold": gold,
                "letters": letters,
                "pass_rate": sum(1 for l in letters if l == gold) / args.n,
                "maj_correct": maj == gold,
                "no_format": nf,
            }

    out_rows = await asyncio.gather(*(one(r) for r in rows))
    n = len(out_rows)
    agg = {
        "parquet": str(args.parquet),
        "url": args.url,
        "n_samples": args.n,
        "temperature": args.temp,
        "num_questions": n,
        "avg_at_n": sum(r["pass_rate"] for r in out_rows) / n,
        "maj_at_n": sum(1 for r in out_rows if r["maj_correct"]) / n,
        "no_format": sum(r["no_format"] for r in out_rows),
        "pass_rate_hist": dict(
            sorted(Counter(r["pass_rate"] for r in out_rows).items())
        ),
    }
    if args.out:
        with open(args.out, "w") as f:
            f.write(json.dumps(agg) + "\n")
            for r in out_rows:
                f.write(json.dumps(r) + "\n")
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--concurrency", type=int, default=48, help="per-question sample fan-out")
    ap.add_argument("--question-concurrency", type=int, default=8, help="questions in flight")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    agg = asyncio.run(probe(args))
    print(json.dumps(agg))


if __name__ == "__main__":
    main()
