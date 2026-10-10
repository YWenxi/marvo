#!/usr/bin/env bash
# Build a Challenger-RL training parquet from the V*Bench image set.
#
# Invoked as a python module (-m) with cwd=repo root so that the
# `examples.visual_rzero.exps.challenger_rl.*` import path resolves.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../../../.." &>/dev/null && pwd)"

cd "${REPO_ROOT}"
python -m examples.visual_rzero.exps.challenger_rl.data_prep \
    --input datasets/vstar_bench/test_questions.jsonl \
    --output datasets/challenger_rl/train.parquet \
    --image-root datasets/vstar_bench
