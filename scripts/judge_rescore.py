#!/usr/bin/env python3
"""Serve a local judge model and re-score a benchmark's saved predictions.

    PYTHONPATH=/root/slime-rzero python3 scripts/judge_rescore.py \
        <bench_dir> <mode> [judge_model_path]

Example (official-protocol MathVerse, judged):
    python3 scripts/judge_rescore.py \
        evals/official_base_mathverse/mathverse pyvision

The judge is Qwen2.5-VL-7B-Instruct by default (text-only judging — the
official protocol passes question text only, no image). Served on GPU 0,
port 30011; predictions are re-scored from raw_predictions_<mode>.jsonl.
"""

from __future__ import annotations

import sys

from examples.marvo.eval.judge import OfficialJudge
from examples.marvo.eval.runner import rescore
from examples.marvo.pipeline.serve import ServedModel, cleanup_stale

JUDGE_MODEL = "/root/slime-rzero/pretrained_models/Qwen2.5-VL-7B-Instruct"
JUDGE_PORT = 30011


def main() -> None:
    bench_dir, mode = sys.argv[1], sys.argv[2]
    model_path = sys.argv[3] if len(sys.argv) > 3 else JUDGE_MODEL

    cleanup_stale(ports=(JUDGE_PORT,))
    server = ServedModel(
        gpu_list="0",
        model_path=model_path,
        port=JUDGE_PORT,
        serve_flags={"mem-fraction-static": 0.6},
        pid_file="/tmp/rz2_judge.pid",
        log_file="/tmp/rz2_judge_serve.log",
    )
    with server:
        import requests
        name = requests.get(f"{server.api_url}/models").json()["data"][0]["id"]
        judge = OfficialJudge(f"{server.api_url}", name)
        # smoke the judge before the 1760-row batch
        ok = judge.judge("What is 2+2?", "4", "4", "math")
        assert ok, "judge smoke failed"
        print(f"[judge] served {name} on :{JUDGE_PORT}; smoke OK")
        agg = rescore(bench_dir, mode, judge=judge)
        o = agg["overall"]
        print(f"[judged] acc={o['accuracy']:.4f} "
              f"by_kind={ {k: round(v['accuracy'], 4) for k, v in o.get('by_kind', {}).items()} }")


if __name__ == "__main__":
    main()
