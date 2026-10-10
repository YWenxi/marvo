#!/usr/bin/env bash
# One-shot debug harness for the whole R-Zero pipeline, on a tiny slice of the
# real image pool. Runs the stages bottom-up (cheapest first) and validates each
# artifact before moving on, so a failure is localized to one stage.
#
#   STAGE 0  data      build a tiny Challenger parquet            (CPU, ~seconds)
#   STAGE 1  solver    Solver rollout + reward, --debug-rollout-only (GPU, no servers)
#   STAGE 2  challenger Challenger rollout + reward, --debug-rollout-only (GPU, self-serves Solver)
#   STAGE 3  collect   serve Challenger+Solver, generate+difficulty-filter MCQs (GPU)
#   STAGE 4  loop      tiny full co-training loop R=1,m=2,n=2     (GPU, end-to-end)
#
# Usage:
#   bash debug_pipeline.sh [stage]
#     stage in: data | solver | challenger | collect | loop | all  (default: all)
#
# Recommended first run:  bash debug_pipeline.sh solver
#   (fastest GPU check; exercises the NEW solver_rollout + solver_reward code
#    with no servers and no collection pass.)
#
# Env overrides (all have debug-friendly defaults):
#   IMAGES_JSONL IMAGE_ROOT BASE_HF CHALLENGER_TYPE
#   CHALLENGER_HF SOLVER_HF (per-side models; default BASE_HF for both — set
#     them differently to smoke-test a cross-family combo, e.g.
#     CHALLENGER_HF=.../Qwen3-VL-4B-Instruct SOLVER_HF=.../Qwen2.5-VL-7B-Instruct)
#   LIMIT (images per stage) FILTER_K DIFF_LOW DIFF_HIGH
#   OUT_DIR (artifacts + dumps)

if [ -f .env ]; then source .env; fi
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../../../.." &>/dev/null && pwd)"
RZERO_DIR="$(cd -- "${SCRIPT_DIR}/.." &>/dev/null && pwd)"

STAGE=${1:-all}

# --- Debug-friendly defaults -------------------------------------------------
IMAGES_JSONL=${IMAGES_JSONL:-$REPO_ROOT/datasets/rzero_train_v0/images.jsonl}
IMAGE_ROOT=${IMAGE_ROOT:-$REPO_ROOT/datasets/rzero_train_v0}
BASE_HF=${BASE_HF:-$REPO_ROOT/pretrained_models/Qwen3-VL-4B-Instruct}
# Per-side models: Challenger and Solver may be different families.
CHALLENGER_HF=${CHALLENGER_HF:-$BASE_HF}
SOLVER_HF=${SOLVER_HF:-$BASE_HF}
CHALLENGER_TYPE=${CHALLENGER_TYPE:-tool_zoom_in_sample}
OUT_DIR=${OUT_DIR:-$REPO_ROOT/debug_results}

detect_family() {  # hf_dir
  PYTHONPATH="$REPO_ROOT" python3 -c "
from examples.visual_rzero.exps.vlm_family import detect_family_from_hf
print(detect_family_from_hf('$1').name)
"
}
CHALLENGER_FAMILY=${CHALLENGER_FAMILY:-$(detect_family "$CHALLENGER_HF")}
SOLVER_FAMILY=${SOLVER_FAMILY:-$(detect_family "$SOLVER_HF")}

# Default serve config per (side, family).
serve_config_for() {  # side family
  local cfg_dir="$RZERO_DIR/configs"
  if [ "$2" = "qwen2_5_vl" ]; then
    echo "$cfg_dir/serve_${1}_qwen2_5_vl_7b.yaml"
  else
    echo "$cfg_dir/serve_${1}_qwen3_vl_4b.yaml"
  fi
}
CHAL_SERVE_CONFIG=${CHAL_SERVE_CONFIG:-$(serve_config_for challenger "$CHALLENGER_FAMILY")}
SOLV_SERVE_CONFIG=${SOLV_SERVE_CONFIG:-$(serve_config_for solver "$SOLVER_FAMILY")}

LIMIT=${LIMIT:-16}            # images fed into data/collect stages
SOLVER_DEBUG_LIMIT=${SOLVER_DEBUG_LIMIT:-4}   # synthetic rows for the solver rollout
SOLVER_TRAIN_MODE=${SOLVER_TRAIN_MODE:-tool}  # prompt regime for solver parquet (tool|direct|both)
FILTER_K=${FILTER_K:-2}       # solver solves per MCQ in the difficulty filter
DIFF_LOW=${DIFF_LOW:-0}       # loosened band: an untrained base Solver still yields rows
DIFF_HIGH=${DIFF_HIGH:-1}

CHAL_PARQUET="$OUT_DIR/challenger_smoke.parquet"
COLLECT_PARQUET="$OUT_DIR/solver_collected.parquet"

export PYTHONPATH="$REPO_ROOT"
mkdir -p "$OUT_DIR"

echo "============================================================"
echo "debug_pipeline: stage=$STAGE"
echo "  images     = $IMAGES_JSONL  (root $IMAGE_ROOT)"
echo "  challenger = $CHALLENGER_HF  (family=$CHALLENGER_FAMILY)"
echo "  solver     = $SOLVER_HF  (family=$SOLVER_FAMILY)"
echo "  type       = $CHALLENGER_TYPE   limit=$LIMIT   band=[$DIFF_LOW,$DIFF_HIGH] k=$FILTER_K"
echo "  out_dir    = $OUT_DIR"
echo "============================================================"

# --- helpers -----------------------------------------------------------------
check_parquet() {  # path [expected_solver_family]
  python3 - "$1" "${2:-}" <<'PY'
import sys, pandas as pd
p = sys.argv[1]
expected_family = sys.argv[2] if len(sys.argv) > 2 else ""
df = pd.read_parquet(p)
assert len(df) > 0, f"{p} is EMPTY"
r = df.iloc[0]
sys_prompt = r["messages"][0]["content"]
md = r.get("metadata", {}) or {}
mode = md.get("mode", "tool")
if mode == "direct":
    assert "image_zoom_in_tool" not in sys_prompt, "direct-mode system prompt should NOT have tool schema"
    assert "helpful" in sys_prompt.lower() or "assistant" in sys_prompt.lower(),         f"direct-mode system prompt looks wrong: {sys_prompt[:80]!r}"
else:
    assert "image_zoom_in_tool" in sys_prompt, "tool-mode system prompt missing image_zoom_in_tool schema"
    # Family check: qwen3's tool schema has img_idx, qwen2.5's does not.
    if expected_family == "qwen2_5_vl":
        assert "img_idx" not in sys_prompt, "qwen2_5_vl system prompt should NOT contain img_idx"
    elif expected_family == "qwen3_vl":
        assert "img_idx" in sys_prompt, "qwen3_vl system prompt should contain img_idx"
img0 = r["images"][0]
assert img0.startswith("data:image"), "images[0] is not a data URL"
extra = f" | mode={mode}"
if "gold_label" in md:
    golds = sorted({(row or {}).get("gold_label") for row in df["metadata"]})
    extra += f" | gold_labels={golds}"
# Report mode distribution when mixed
modes = sorted({(row or {}).get("mode", "tool") for row in df["metadata"]})
if len(modes) > 1:
    extra += f" | modes={modes}"
print(f"  OK {p}: {len(df)} rows, schema valid{extra}")
PY
}

check_dump() {  # path
  python3 - "$1" <<'PY'
import sys, torch
p = sys.argv[1]
d = torch.load(p, weights_only=False)
samples = d["samples"]
n = len(samples)
def g(s, k, default=None):
    return s.get(k, default) if isinstance(s, dict) else getattr(s, k, default)
rewards = [g(s, "reward") for s in samples]
rewards = [r for r in rewards if r is not None]
# loss-mask sanity on the first sample
s0 = samples[0]
lm = g(s0, "loss_mask") or []
n1 = sum(1 for x in lm if x == 1); n0 = sum(1 for x in lm if x == 0)
resp = g(s0, "response") or ""
has_tool = "<tool_call>" in resp
has_ans = "<answer>" in resp and "</answer>" in resp
print(f"  OK {p}: {n} samples")
print(f"     rewards: min={min(rewards) if rewards else 'NA'} max={max(rewards) if rewards else 'NA'} "
      f"mean={sum(rewards)/len(rewards):.3f}" if rewards else "     rewards: (none)")
print(f"     sample0 loss_mask: ones={n1} zeros={n0} | <tool_call>={has_tool} <answer>={has_ans}")
print(f"     sample0 response[:200]: {resp[:200]!r}")
PY
}

# --- STAGE 0: data -----------------------------------------------------------
run_data() {
  echo; echo ">>> STAGE 0 (data): build tiny Challenger parquet -> $CHAL_PARQUET"
  python -m examples.visual_rzero.exps.challenger_rl.data_prep \
    --input "$IMAGES_JSONL" --image-root "$IMAGE_ROOT" \
    --challenger-type "$CHALLENGER_TYPE" \
    --model-family "$CHALLENGER_FAMILY" \
    --output "$CHAL_PARQUET" --limit "$LIMIT"
  check_parquet "$CHAL_PARQUET" "$CHALLENGER_FAMILY"
}

# --- STAGE 1: solver rollout -------------------------------------------------
run_solver() {
  echo; echo ">>> STAGE 1 (solver): Solver rollout + reward (--debug-rollout-only)"
  IMAGES_JSONL="$IMAGES_JSONL" IMAGE_ROOT="$IMAGE_ROOT" \
  HF_CHECKPOINT="$SOLVER_HF" DEBUG_LIMIT="$SOLVER_DEBUG_LIMIT" \
  SOLVER_FAMILY="$SOLVER_FAMILY" \
  SOLVER_TRAIN_MODE="${SOLVER_TRAIN_MODE:-tool}" \
  OUT_DIR="$OUT_DIR" NUM_ROLLOUT=1 \
    bash "$SCRIPT_DIR/debug_solver_rollout.sh"
  local dump="$OUT_DIR/solver_rollout_0.pt"
  [ -f "$dump" ] || { echo "debug_pipeline: expected $dump not found" >&2; return 1; }
  check_dump "$dump"
  echo "     inspect: python $REPO_ROOT/tools/rollout_token_viewer.py $dump --serve --port 9998"
}

# --- STAGE 2: challenger rollout ---------------------------------------------
run_challenger() {
  echo; echo ">>> STAGE 2 (challenger): Challenger rollout + reward (--debug-rollout-only)"
  [ -f "$CHAL_PARQUET" ] || run_data
  # Invoke the legacy challenger_rl debug script via a RELATIVE path from repo
  # root (in a subshell so cd doesn't leak): its internal `pkill -f slime` would
  # self-kill if the launcher's argv contained an absolute 'slime-rzero' path.
  ( cd "$REPO_ROOT" && PROMPT_DATA="$CHAL_PARQUET" CHALLENGER_TYPE="$CHALLENGER_TYPE" \
      HF_CHECKPOINT="$CHALLENGER_HF" CHALLENGER_FAMILY="$CHALLENGER_FAMILY" \
      SOLVER_SERVE_HF="$SOLVER_HF" SOLVER_SERVE_CONFIG="$SOLV_SERVE_CONFIG" \
      SOLVER_FAMILY="$SOLVER_FAMILY" OUT_DIR="$OUT_DIR" \
      bash examples/visual_rzero/exps/challenger_rl/scripts/debug_train_configurable.sh )
  local dump="$OUT_DIR/challenger_${CHALLENGER_TYPE}_data_0.pt"
  [ -f "$dump" ] || { echo "debug_pipeline: expected $dump not found" >&2; return 1; }
  check_dump "$dump"
}

# --- STAGE 3: collection pass ------------------------------------------------
run_collect() {
  echo; echo ">>> STAGE 3 (collect): serve Challenger+Solver, generate+filter -> $COLLECT_PARQUET"
  local metrics="$OUT_DIR/collect_metrics.json"
  local probe="$OUT_DIR/collect_probe.jsonl"
  CHALLENGER_HF="$CHALLENGER_HF" SOLVER_HF="$SOLVER_HF" \
  CHALLENGER_FAMILY="$CHALLENGER_FAMILY" SOLVER_FAMILY="$SOLVER_FAMILY" \
  CHAL_SERVE_CONFIG="$CHAL_SERVE_CONFIG" SOLV_SERVE_CONFIG="$SOLV_SERVE_CONFIG" \
  SOLVER_PARQUET="$COLLECT_PARQUET" \
  IMAGES_JSONL="$IMAGES_JSONL" IMAGE_ROOT="$IMAGE_ROOT" \
  CHALLENGER_TYPE="$CHALLENGER_TYPE" \
  LIMIT="$LIMIT" FILTER_K="$FILTER_K" DIFF_LOW="$DIFF_LOW" DIFF_HIGH="$DIFF_HIGH" \
  MIN_OUTPUT_ROWS=1 \
  METRICS_OUTPUT="$metrics" PROBE_OUTPUT="$probe" PROBE_COUNT="${PROBE_COUNT:-4}" \
    bash "$SCRIPT_DIR/collect_mcqs.sh"
  check_parquet "$COLLECT_PARQUET" "$SOLVER_FAMILY"
  [ -f "$metrics" ] || { echo "debug_pipeline: expected $metrics not found" >&2; return 1; }
  [ -f "$probe" ]   || { echo "debug_pipeline: expected $probe not found" >&2; return 1; }
  python3 - "$metrics" "$probe" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
agg = m["all_generated"]
print(f"  OK metrics: n_generated={m['n_generated']} n_kept={m['n_kept']} yield={m['yield']:.3f}")
print(f"     all-generated: mean_pass_rate={agg.get('mean_pass_rate'):.3f} "
      f"mean_uncertainty={agg.get('mean_uncertainty'):.3f} mean_margin={agg.get('mean_margin'):.3f} "
      f"no_commit_rate={agg.get('no_commit_rate'):.3f}")
print(f"     pass_rate_hist={agg.get('pass_rate_hist')}")
probe = [json.loads(l) for l in open(sys.argv[2]) if l.strip()]
if not probe:
    # File-exists already checked by the caller (plumbing OK). Zero rows just
    # means no probe MCQ parsed this run -- expected occasionally with a base
    # qwen2.5 challenger (~40% MCQ-JSON parse yield on a 4-image probe).
    print("  WARN probe: 0 MCQs parsed (plumbing OK; low challenger parse yield)")
else:
    r0 = probe[0]
    for k in ("image_path","mcq_text","gold_label","pass_rate","uncertainty","margin"):
        assert k in r0, f"probe row missing {k}"
    print(f"  OK probe: {len(probe)} MCQs; row0 gold={r0['gold_label']} pass_rate={r0['pass_rate']:.3f}")
PY
}

# --- STAGE 4: tiny full loop -------------------------------------------------
run_loop() {
  echo; echo ">>> STAGE 4 (loop): tiny full co-training loop R=1, m=2, n=2"
  local smoke_yaml="$OUT_DIR/rzero_smoke.yaml"
  python3 - "$RZERO_DIR/configs/rzero.yaml" "$smoke_yaml" \
      "$IMAGES_JSONL" "$IMAGE_ROOT" "$OUT_DIR/ckpt" "$DIFF_LOW" "$DIFF_HIGH" "$FILTER_K" \
      "$CHALLENGER_HF" "$SOLVER_HF" "$CHAL_SERVE_CONFIG" "$SOLV_SERVE_CONFIG" \
      "$CHALLENGER_FAMILY" <<'PY'
import sys, yaml
(src, dst, images, root, ckpt, dlow, dhigh, k,
 chal_hf, solv_hf, chal_cfg, solv_cfg, chal_family) = sys.argv[1:14]
d = yaml.safe_load(open(src))
d.update(dict(
    rounds=1, challenger_steps=2, solver_steps=2,
    images_jsonl=images, image_root=root, ckpt_root=ckpt,
    difficulty_low=float(dlow), difficulty_high=float(dhigh), filter_k=int(k),
    challenger_base_hf=chal_hf, solver_base_hf=solv_hf,
    challenger_serve_config=chal_cfg, solver_serve_config=solv_cfg,
    # Smoke loop: keep only the (fast) vstar eval; the extra benchmarks would
    # add hours to a debug run.
    eval_hrbench4k_questions="", eval_hrbench8k_questions="",
    eval_realworldqa_questions="", eval_mmmu_questions="",
))
if chal_family == "qwen2_5_vl":
    # A colocated 7B challenger OOMs with the 4B defaults (4 training GPUs,
    # sglang mem fraction 0.6): train on 6 GPUs, serve the Solver on 2, and
    # shrink the GRPO group so global_batch (8*12=96) divides 6 DP ranks.
    d.update(dict(solver_serve_gpus=2, challenger_sglang_mem_fraction=0.5,
                  challenger_n_samples_per_prompt=12))
yaml.safe_dump(d, open(dst, "w"), sort_keys=False)
print(f"  wrote smoke config -> {dst}")
PY
  LIMIT="$LIMIT" bash "$SCRIPT_DIR/train_rzero.sh" "$smoke_yaml"
  echo "  loop artifacts under $OUT_DIR/ckpt/{challenger,solver,hf,data}"
}

case "$STAGE" in
  data)        run_data ;;
  solver)      run_solver ;;
  challenger)  run_challenger ;;
  collect)     run_collect ;;
  loop)        run_loop ;;
  all)         run_data; run_solver; run_challenger; run_collect; run_loop ;;
  *) echo "unknown stage '$STAGE' (use: data|solver|challenger|collect|loop|all)" >&2; exit 2 ;;
esac

echo; echo "debug_pipeline: stage '$STAGE' completed."
