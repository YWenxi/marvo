#!/bin/bash
# run_official_sweep_3r4r.sh — post-training OFFICIAL-protocol sweep of the
# 3r/4r-official solver checkpoints (rounds 1-4) through the
# examples/marvo/eval/ harness, served as an 8-server dp1 fleet.
#
# Benchmarks: vstar (191q MCQ), realworldqa (765q), tirbench FULL (1215q —
# 665 MCQ + 550 open, official per-task judges with partial credit).
# Fast-first ordering so partial results land early.
#
# Protocol: official_reference (t0.6/top_k20/min_p0/rp1.0, max_tokens 16000,
# n=1, pyvision-only), the FULL official 50-image cap (paper-comparable — the
# per-round quick evals used the tightened 20-cap), 5 episode retries.
#
#   bash scripts/run_official_sweep_3r4r.sh [rounds e.g. "1 2 3 4"]
#
# Per-round: evals/bench_official_3r4r/round_N/{eval.yaml,summary.csv,
# <bench>/...}; driver log logs/official_sweep_3r4r_tirbench.log with
# [round-start]/[round-done]/[done] markers.

set -u
CKPT=/root/slime-rzero/checkpoints/rzero-v2-qwen2_5_7b-sft-pyvision-official-acc-margin-3r-pyvisionpool
OUT=/root/slime-rzero/evals/bench_official_3r4r
LOG=/root/slime-rzero/logs/official_sweep_3r4r_tirbench.log
ROUNDS="${@:-1 2 3 4}"
mkdir -p "$OUT" /root/slime-rzero/logs

say() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOG"; }

for R in $ROUNDS; do
    RD="$OUT/round_$R"
    mkdir -p "$RD"
    CFG="$RD/eval.yaml"
    cat > "$CFG" <<EOF
model:
  path: $CKPT/hf/solver/round_$R
  plugin: ""                # auto-detect from config.json (qwen2_5_vl)
  gpus: "0,1,2,3,4,5,6,7"
  port: 30001
  fleet: 8                  # 8 x dp1 behind a router: 8 independent mm gates
  serve: {}

sampling:
  modes: [pyvision]         # official tier: the tool policy is the headline
  temperature: 0.6          # official eval sampling
  top_p: 1.0
  top_k: 20
  min_p: 0.0
  repetition_penalty: 1.0
  n_samples: 1
  max_tokens: 16000
  max_tool_turns: 20        # co-cap: 2*min(50,20)+4 = 44-gen net (tightened from official 50; -0.001 acc, no straggler tail)
  max_images: 50            # FULL official image cap for the final read
  official_reference: true
  max_episode_retries: 5    # our documented deviation (official 40)
  max_workers: 64
  strict_reference: true

benchmarks:
  - name: tirbench          # FULL 1215q (665 MCQ + 550 open, official judges)

out_dir: $RD
tag: official-3r4r-tir-solver-round-$R
EOF
    say "[round-start] round $R ($CKPT/hf/solver/round_$R)"
    PYTHONPATH=/root/slime-rzero WANDB_MODE=offline \
        python3 -m examples.marvo.eval.run "$CFG" \
        > "$RD/run.log" 2>&1
    rc=$?
    say "[round-done] round $R rc=$rc"
done
say "[done] sweep complete"
