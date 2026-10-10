#!/usr/bin/env python3
"""Calibrate a benchmark's non-MCQ rows with an LLM judge (vllm server).

    PYTHONPATH=/root/slime-rzero python3 scripts/judge_calibrate.py \
        <bench_dir> <mode> [--base-url http://0.0.0.0:8000/v1] [--workers 16]

Reads predictions_<mode>.jsonl (MCQ rows keep their rule score), judges each
non-MCQ row via OfficialJudge (official answer_verify prompt, MATH ICE set):
extracted = judge_input(response); no boxed content -> 0 without a judge call
(official). Writes judge_verdicts_<mode>.jsonl and metrics_<mode>_judged.json;
prints rule vs judged accuracy and rescue/flip counts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "/root/slime-rzero")

from examples.marvo.eval.judge import OfficialJudge, judge_input
from examples.marvo.eval.scoring import aggregate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bench_dir")
    ap.add_argument("mode")
    ap.add_argument("--base-url", default="http://0.0.0.0:8000/v1")
    ap.add_argument("--model", default=None, help="default: autodetect /models")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    bench_dir = Path(args.bench_dir)
    preds = [json.loads(l) for l in
             (bench_dir / f"predictions_{args.mode}.jsonl").read_text().splitlines()
             if l.strip()]
    model = args.model
    if not model:
        import requests
        model = requests.get(f"{args.base_url}/models", timeout=10).json()["data"][0]["id"]
    judge = OfficialJudge(args.base_url, model,
                          os.environ.get("OFFICIAL_JUDGE_API_KEY", "EMPTY"))

    def judge_row(p: dict) -> dict:
        if p["kind"] == "mcq":
            return {**p, "judge_verdict": None}  # rule score stands
        extracted = judge_input(str(p.get("response") or p.get("answer_span") or ""))
        if extracted is None:
            return {**p, "judge_verdict": 0.0, "judge_extracted": None}
        v = judge.judge(p.get("prompt", ""), str(p["gold"]), extracted, "math")
        return {**p, "judge_verdict": float(v), "judge_extracted": extracted}

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        judged = list(ex.map(judge_row, preds))

    with (bench_dir / f"judge_verdicts_{args.mode}.jsonl").open("w") as f:
        for p in judged:
            f.write(json.dumps({
                "question_id": p["question_id"], "kind": p["kind"],
                "rule_correct": p["correct"], "judge_verdict": p["judge_verdict"],
                "judge_extracted": p.get("judge_extracted"),
            }, ensure_ascii=False) + "\n")

    calibrated = [{**p, "correct": p["judge_verdict"] if p["judge_verdict"] is not None
                   else p["correct"]} for p in judged]
    agg = aggregate(calibrated, None)
    o = agg["overall"]
    nonmcq = [p for p in judged if p["kind"] != "mcq"]
    rescued = sum(1 for p in nonmcq if not p["correct"] and p["judge_verdict"])
    flipped = sum(1 for p in nonmcq if p["correct"] and not p["judge_verdict"])
    noboxed = sum(1 for p in nonmcq if p.get("judge_extracted") is None)
    rule_acc = sum(p["correct"] for p in judged) / len(judged)
    print(f"[judge-calibrate:{bench_dir.name}:{args.mode}] judge={model}")
    print(f"  rule   acc={rule_acc:.4f}")
    print(f"  judged acc={o['accuracy']:.4f}  (delta {o['accuracy']-rule_acc:+.4f})")
    print(f"  non-mcq n={len(nonmcq)}: rescued={rescued} flipped={flipped} "
          f"no-boxed-content={noboxed}")
    out = dict(agg)
    out["judge"] = model
    out["judge_rule_accuracy"] = rule_acc
    (bench_dir / f"metrics_{args.mode}_judged.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
