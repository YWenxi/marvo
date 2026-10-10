# Challenger RL backbone

Train the Challenger VLM via slime/GRPO while a standalone Solver sglang
server scores each generated MCQ. Only the Challenger is trained; the Solver
runs out-of-process on the top-end GPUs.

```
GPUs:    [0 .. N-S-1]            [N-S .. N-1]
         └──── Challenger ─────┘ └─── Solver ────┘
                (slime / FSDP)      (standalone sglang)
                       │                  ▲
              policy   │  MCQ JSON        │  HTTP (tool & direct prompts)
              update   ▼                  │
                  ┌─ reward.custom_rm ────┘
                  └─ parse → solve_many → acc / acc_margin /
                            uncertainty / uncertainty_margin
```

## Layout

| File | Purpose |
|---|---|
| `challenger.py` | `NaiveChallenger.build_messages` (training prompt) + `parse_response` (MCQ extraction). Hosts `BaseChallenger` so the tool-using variant can drop in later. |
| `proposer.py` | `BaseProposer` + `NoopProposer` stub — kept so the regional Challenger can swap in `SelectiveSearchProposer` later. |
| `solver_client.py` | Async client around the Solver sglang server. Two modes (`tool`, `direct`) and `solve_many(image, mcq)` for n-sample fan-out. Ported from `exps/challenger_explore/eval_solver.py`. |
| `reward.py` | `custom_rm` — slime reward hook. Parses Challenger output, calls the Solver in the required mode(s), computes one of `acc / acc_margin / uncertainty / uncertainty_margin`. Formulas mirror `exps/challenger_explore/compute_metrics.py`. |
| `custom_args.py` | Registers `--solver-*`, `--reward-*`, `--challenger-type` slime CLI flags. |
| `train_challenger.py` | Tiny train entrypoint that wires `add_custom_arguments` into `parse_args`. |
| `data_prep.py` | Builds the training parquet from a JSONL of `{image_path, ...}`. |
| `configs/serve_solver_qwen3_vl_4b.yaml` | sglang server config (port 30001, mem-frac 0.6). |
| `scripts/launch_solver.sh` | Boots the Solver on the **top N GPUs** (taken from index `7, 6, ...`). |
| `scripts/stop_solver.sh` | Stops the Solver. |
| `scripts/train_naive.sh` | End-to-end launcher: Solver + ray + `train_challenger.py`. |

## Reward signals

All four mirror `exps/challenger_explore/compute_metrics.py:111-174`:

| `--reward-type` | Formula | Modes used |
|---|---|---|
| `acc` | mean accuracy of the Solver in `--solver-primary-mode` over `n_samples` | primary only |
| `uncertainty` | `1 − 2·\|p̂ − 0.5\|` over committed letters in `--solver-primary-mode` | primary only |
| `acc_margin` | `acc_tool − acc_direct` | both |
| `uncertainty_margin` | `uncertainty_tool − uncertainty_direct` | both |

`--solver-primary-mode` defaults to `tool` (per the request). `*_margin`
ignores it and always fans out to both modes.

### Choosing solvers and per-mode sample counts

- `--solver-mode {tool,direct,both}` controls which solver(s) run. `both` runs
  the tool and direct solvers; when unset it falls back to
  `--solver-primary-mode`. `*_margin` rewards always run both regardless. When
  `both` runs with a single-value reward (`acc`/`uncertainty`),
  `--solver-primary-mode` selects which mode's value becomes the reward.
- `--solver-n-tool` / `--solver-n-direct` set the per-mode solve count and fall
  back to `--solver-n-samples` when unset, so you can run e.g. 8 tool solves but
  only 4 direct solves. Tool mode is the expensive (multi-turn) path, so
  `--solver-n-tool` is the main cost lever.

## Models

Both sides default to `Qwen3-VL-4B-Instruct` at `/root/models/Qwen3-VL-4B-Instruct`.
Swap the Challenger by changing `MODEL_NAME` in `scripts/train_naive.sh`; swap
the Solver by editing `configs/serve_solver_qwen3_vl_4b.yaml`.

## Quickstart

```bash
# 1) Build training parquet from a jsonl of image paths.
python examples/visual_rzero/exps/challenger_rl/data_prep.py \
    --input /path/to/images.jsonl \
    --output /root/datasets/challenger_rl/train.parquet \
    --image-root /path/to/images   # optional, for relative paths

# 2) Train. Defaults: 1 Solver GPU on the top end, reward=uncertainty,
#    solver_primary_mode=tool, 8 solver samples per MCQ.
SOLVER_NUM_GPUS=1 REWARD_TYPE=uncertainty \
    bash examples/visual_rzero/exps/challenger_rl/scripts/train_naive.sh

# 3) Try margin rewards (both modes), with separate per-mode sample counts:
REWARD_TYPE=acc_margin SOLVER_MODE=both SOLVER_N_TOOL=8 SOLVER_N_DIRECT=4 \
    bash .../scripts/train_naive.sh

# 4) Stop solver when done.
bash examples/visual_rzero/exps/challenger_rl/scripts/stop_solver.sh
```

## Adding the regional / tool-using Challenger later

The seams are already in place:
- Add a `ToolZoomInChallenger(BaseChallenger)` in `challenger.py` that
  overrides `build_messages` (multi-turn-aware) and reuses `parse_response`.
- Register it in `CHALLENGERS` and expose via `--challenger-type`.
- Tool-loop generation needs `--custom-generate-function-path` (per-sample
  multi-turn) — that hook is *not* wired here on purpose; the naive backbone
  stays on the default rollout.
