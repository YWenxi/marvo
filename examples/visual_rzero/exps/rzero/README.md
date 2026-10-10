# R-Zero co-training: visual Challenger ⇄ Solver

This experiment runs **true R-Zero co-training** of two VLMs that co-evolve from
the same pretrained `Qwen3-VL-4B-Instruct`:

- a **Challenger** that *writes* image multiple-choice questions (MCQs), and
- a **Solver** — a "thinking with images" agent that *answers* those MCQs by
  zooming into image regions with an `image_zoom_in_tool`.

Each **big iteration** (a *round*) trains the Challenger for `m` steps, harvests a
fresh curriculum of MCQs from it, then trains the Solver for `n` steps on that
curriculum. Run for `R` rounds, the two models bootstrap each other: a stronger
Solver forces the Challenger to ask harder questions, and harder questions push
the Solver to learn finer visual reasoning.

This document explains **what each component is** and **how data and weights flow
through the pipeline**. For the design rationale and the source-level mechanism
(FSDP checkpointing, step counters, the converter crash), see the plan file
`/root/.claude/plans/in-examples-visual-rzero-exps-add-abundant-tower.md`.

---

## 1. The big picture

```
                       round r  (repeat for r = 1..R)
  ┌──────────────────────────────────────────────────────────────────────────┐
  │  ① CHALLENGER PHASE                                                        │
  │     train Challenger m steps (GRPO).                                       │
  │     reward = the *current* Solver (served over HTTP) is uncertain         │
  │              about the MCQ  →  this is challenger_rl, reused wholesale.    │
  │                                                                            │
  │  ② EXPORT  Challenger FSDP checkpoint → HF                                 │
  │                                                                            │
  │  ③ COLLECTION PASS                                                         │
  │     serve the just-trained Challenger HF + the current Solver HF.          │
  │     for each image: Challenger writes an MCQ → Solver tries it filter_k    │
  │     times → KEEP the MCQ only if Solver pass-rate ∈ [low, high].           │
  │     (the R-Zero "medium-difficulty" curriculum)  →  solver parquet         │
  │                                                                            │
  │  ④ SOLVER PHASE                                                            │
  │     train Solver n steps (GRPO) on that parquet. The Solver runs the       │
  │     zoom loop itself (on-policy); reward = answer matches the gold letter. │
  │                                                                            │
  │  ⑤ EXPORT  Solver FSDP checkpoint → HF  →  seeds the next round            │
  └──────────────────────────────────────────────────────────────────────────┘
```

### Pipeline diagram (`train_rzero.sh`)

The same loop as a Mermaid flowchart — the one-time setup, the five per-round
sub-phases (with the on-demand Challenger-slice build and the per-round eval), and
how the Solver/Challenger HF checkpoints thread between rounds. **Dashed** edges are
weights served over HTTP (sglang); **solid** edges are control flow / data.

```mermaid
flowchart TD
    %% ---- Setup (once) ----
    subgraph SETUP["Setup (once)"]
        direction TB
        CFG["Load rzero.yaml<br/>count deduped image pool<br/>write run snapshot"]
        BASE(["base_hf<br/>Qwen3-VL-4B-Instruct"])
        EV0["maybe_eval round 0<br/>(baseline Solver)"]
        CFG --> BASE --> EV0
    end

    EV0 --> RSTART

    %% ---- Per-round loop ----
    subgraph ROUND["Round r = 1..R"]
        direction TB
        RSTART["Build Challenger slice<br/>cyclic disjoint, offset = (r-1)*distinct<br/>data_prep.py → chal parquet"]
        P1["① Challenger phase · GRPO, m steps<br/>train_challenger_phase.sh<br/>reward = served Solver uncertainty"]
        E1["② Export Challenger FSDP → HF<br/>export_hf.sh"]
        P3["③ Collect + difficulty-filter MCQs<br/>collect_mcqs.sh → collect_mcqs.py<br/>keep pass-rate ∈ [low, high]"]
        PARQ[("round_r.parquet<br/>Solver curriculum")]
        P4["④ Solver phase · GRPO, n steps<br/>train_solver.sh<br/>reward = answer == gold"]
        E2["⑤ Export Solver FSDP → HF<br/>export_hf.sh"]
        EVR["⑥ maybe_eval round r"]

        RSTART --> P1 --> E1 --> P3 --> PARQ --> P4 --> E2 --> EVR
    end

    %% ---- Weight threading (HTTP-served checkpoints) ----
    SOLV_PREV(["Solver HF round r-1<br/>SOLVER_HF_PREV"])
    CHAL_HF(["Challenger HF round r"])
    SOLV_HF(["Solver HF round r"])

    BASE -. "round 1 seeds both sides" .-> SOLV_PREV
    SOLV_PREV -. "serve as reward server" .-> P1
    SOLV_PREV -. "serve as difficulty filter" .-> P3
    E1 --> CHAL_HF
    CHAL_HF -. "serve in collection" .-> P3
    E2 --> SOLV_HF
    SOLV_HF -. "next round's served + filter Solver" .-> SOLV_PREV

    EVR -->|"r < R"| RSTART
    EVR -->|"r = R"| DONE(["Final Challenger HF round R<br/>Final Solver HF round R"])
```

> Each sub-phase is a **blocking** `ray job submit` (GPUs free before the next
> server launch / conversion), and each writes a `state/*.done` sentinel so a
> re-run fast-forwards past completed steps — see §4 "Resuming a broken run".

Two ideas make this tractable:

1. **The Challenger phase is `challenger_rl` unchanged.** The only difference from
   the existing single-agent experiment is *which* Solver gets served as the
   reward server: instead of a static model, it is the previous round's trained
   Solver. So this experiment adds **only** the Solver side (rollout, reward,
   args, data schema), the collection pass, and the orchestration glue.

2. **Weights move between phases as HF checkpoints.** slime trains in FSDP/DCP
   format, but serving (sglang) and re-loading (`--hf-checkpoint`) both need HF
   format. So every phase ends with an FSDP→HF export, and that HF dir is what the
   next phase consumes.

---

## 2. Components

The pieces split cleanly into **the Solver training side** (new code), **the
collection pass** (new code), and **orchestration** (configs + shell). Everything
the Challenger side needs is imported from `challenger_rl/`.

### 2a. Solver training side

| File | What it is | Key behaviour |
|---|---|---|
| `solver_rollout.py` | The Solver's on-policy rollout (`--custom-generate-function-path`). The Solver *is* the policy: at train time it runs the multi-turn zoom loop itself, and every token it generates across turns is part of the GRPO trajectory. | This is the SOLVE-side twin of `challenger_rl/rollout.py` (which WRITES MCQs). It **imports** that module's token/image/loss-mask bookkeeping verbatim and only changes the control flow. Per turn: the model either (a) emits `<answer>…</answer>` → commit & stop (checked first, so a turn that both zooms and answers is final); (b) emits a `<tool_call>` with a `bbox_2d` → crop the **original** image to that box, feed it back as a `<tool_response>` turn, loop; or (c) emits neither → malformed terminal turn, stop. Model tokens get `loss_mask=1`; injected crop/observation tokens get `loss_mask=0` (never trained on). The committing turn is stashed in `metadata["final_answer_raw"]` for the reward. Loop bound = `--solver-max-turns`. |
| `solver_reward.py` | The Solver reward (`--custom-rm-path`). | Reads `metadata["final_answer_raw"]`, extracts the `<answer>` span and its option letter, compares to the gold letter in `metadata[gold_key]`: **correct → 1.0**, **wrong → 0.0**, **no committed `<answer>` → `--solver-format-penalty` (default −0.5)**. If the gold label is missing (a collection bug, not the Solver's fault) it stays neutral (0.0). The curriculum lives in the *collector*, not here — so this stays a plain 0/1 accuracy and GRPO's per-group advantage normalization gets nonzero variance on most prompts. |
| `solver_args.py` | Registers the Solver-phase CLI flags via `add_custom_arguments`. | `--solver-max-turns` (10), `--gold-key` ("gold_label"), `--solver-format-penalty` (−0.5). |
| `train_solver.py` | The Solver training entry point. | Exact mirror of `challenger_rl/train_challenger.py`, but wires in `solver_args.add_custom_arguments`. |
| `solver_data_prep.py` | Owns the Solver-training **parquet row schema** in one place. | `build_solver_row(image_data_url, mcq_text, gold_label, pass_rate)` + `write_parquet`. Columns match `challenger_rl/data_prep.py` so the same slime load flags apply: `messages=[system(tool prompt), user("<image>" + cleaned MCQ + USER_PROMPT_TOOL)]`, `images=[data_url]`, `metadata={image_data_url, gold_label, solver_pass_rate, mcq_text}`, `category="solver_mcq"`. Strips the V\*-style "answer directly" tail so the train prompt matches what the HTTP Solver saw at collection time. |

### 2b. Collection pass

| File | What it is | Key behaviour |
|---|---|---|
| `collect_mcqs.py` | A standalone async HTTP client (**no Ray, no slime engine**) that turns the served Challenger + Solver into a Solver-training parquet. | For each image in the pool: (1) replicate `data_prep.py`'s `_cap_image_edge(1024)` + `_pil_to_data_url` **verbatim** so the data URL baked into the parquet is the exact resolution the Solver will crop from at train time; (2) run the Challenger's own multi-turn zoom loop over HTTP (`_challenge_tool`) and `challenger.parse_response` → `{text, label}`; (3) **difficulty filter**: solve the MCQ `--filter-k` times with the current Solver (`SolverClient` tool mode) and keep it only if pass-rate ∈ `[--difficulty-low, --difficulty-high]`; (4) `build_solver_row` → accumulate → `write_parquet`. Fails loudly (`--min-output-rows`) if too few MCQs survive, because an empty parquet crashes slime's loader. |
| `convert_fsdp_to_hf_vlm.py` | A **VLM-aware** FSDP(DCP)→HF converter. | The stock `tools/convert_fsdp_to_hf.py` builds the model with `AutoModelForCausalLM`, which **raises on `Qwen3VLConfig`** and would silently lose the vision tower. This wrapper reuses the stock converter's state-dict loading/copying logic but selects the model class via `vision_config` presence (`AutoModelForImageTextToText`), mirroring `slime/backends/fsdp_utils/actor.py:get_model_cls`. Validated: it builds 714 params incl. 315 vision-tower keys. |

### 2c. Orchestration (configs + scripts)

| File | What it is |
|---|---|
| `configs/rzero.yaml` | The single source of truth: `rounds` (R), `challenger_steps` (m), `solver_steps` (n), model + base HF path, the image pool (`images_jsonl` / `image_root`), `challenger_type` + `challenger_max_turns` + `reward_type`, `solver_max_turns`, the difficulty band (`difficulty_low/high`, `filter_k`), `ckpt_root`, and the GPU split. |
| `configs/serve_{solver,challenger}_qwen3_vl_4b.yaml` | sglang server configs (ports 30001 / 30002). `model-path` / `port` / `host` are overridden at launch. |
| `scripts/train_rzero.sh` | **The master loop.** Loads the YAML, splits the pool into disjoint per-round Challenger slices, then runs the sub-phases per round, threading HF paths between rounds. |
| `scripts/train_challenger_phase.sh` | Challenger phase: a parameterized copy of `challenger_rl/train_configurable.sh` that serves a round-specific Solver HF and wires `--hf-checkpoint`/`--save`/`--save-interval`/`--num-rollout=m`. |
| `scripts/train_solver.sh` | Solver phase: whole node is the actor (no external server — the Solver serves its own rollout). Wires the Solver rollout/reward/args + `--num-rollout=n` + the round parquet. |
| `scripts/collect_mcqs.sh` | Boots both servers on disjoint GPU halves (Solver :30001 low, Challenger :30002 high), waits for `/v1/models`, runs `collect_mcqs.py`, tears both down. |
| `scripts/export_hf.sh` | Reads `latest_checkpointed_iteration.txt`, builds the `iter_XXXXXXX` path, calls the VLM-aware converter. |
| `scripts/launch_serve.sh` / `stop_serve.sh` | Generalized sglang launch/stop (`GPU_LIST MODEL_PATH PORT CONFIG PIDFILE LOGFILE`; per-role pid/log so concurrent servers don't clobber each other). |
| `scripts/debug_solver_rollout.sh` + `debug_make_solver_parquet.py` | Debug-only: run the Solver rollout + reward under slime's `--debug-rollout-only` (no training) and dump trajectories for inspection. The `.py` builds a tiny synthetic parquet so no collection pass / servers are needed. See "Debug the rollouts first" below. |

---

## 3. The pipeline, end to end

### Setup (once)
`train_rzero.sh` loads `configs/rzero.yaml` and counts the deduped image pool. Each
round's Challenger trains on a **shuffled slice** of that pool (fixed
`challenger_shuffle_seed`); the offset advances by the slice size each round so
consecutive rounds are **disjoint**, wrapping back to the start when it runs past
the end (cyclic reuse). By default a round's slice is exactly the number of distinct
prompts it consumes (`challenger_rollout_batch_size × challenger_steps`) — one clean
pass. Set `challenger_images_per_round` smaller to train several epochs on the same
subset, or larger for a wider pass. Each round's parquet
(`challenger_<type>_round_<r>.parquet`) is built on demand with
`data_prep.py --shuffle-seed --offset --limit --cycle`. Both sides seed from the
base HF: `SOLVER_HF_PREV = CHALLENGER_HF_PREV = base_hf`.

### Per round `r`

1. **Challenger phase** (`train_challenger_phase.sh`).
   Serves the previous Solver HF on the top `solver_serve_gpus` as an HTTP reward
   server; trains the Challenger (GRPO) on the rest. The reward
   (`challenger_rl.reward.custom_rm`, e.g. `uncertainty_margin`) is high when the
   served Solver is *uncertain* about the MCQ — pushing the Challenger toward
   questions at the Solver's frontier. Saves one FSDP checkpoint at step `m`.

2. **Export Challenger** (`export_hf.sh`). FSDP → HF (vision-tower preserving).

3. **Collection pass** (`collect_mcqs.sh` → `collect_mcqs.py`).
   Serves the just-exported Challenger HF (:30002) and the current Solver HF
   (:30001) on disjoint GPU halves. It runs on **exactly this round's Challenger
   training images** (extracted from the round parquet into
   `data/solver/round_r_images.jsonl`) — so the Solver learns from questions the
   Challenger proposed on the images it just trained on. The Challenger writes one
   MCQ per image; the Solver tries each `filter_k` times; **only MCQs with
   pass-rate ∈ [low, high] survive** (too-easy and too-hard are dropped — the
   R-Zero curriculum), and the surviving MCQ + Solver-majority pseudo-label train
   the Solver. Output: `data/solver/round_r.parquet`. (The fixed cross-round probe
   still runs on the whole pool's first `probe_count` images.)

4. **Solver phase** (`train_solver.sh`).
   Whole node is the actor; the Solver runs its own zoom rollout
   (`solver_rollout.generate`) over the round parquet and is trained with GRPO,
   reward = answer matches gold (`solver_reward.custom_rm`). Saves one FSDP
   checkpoint at step `n`.

5. **Export Solver** (`export_hf.sh`). FSDP → HF. This HF dir becomes both the
   served reward Solver **and** the difficulty-filter Solver for round `r+1`.

Each phase is a **blocking** `ray job submit`, so GPUs are freed before the next
conversion or server launch. Every phase begins with a `ray stop` / `pkill sglang`
cleanup block.

### Weight & data flow between rounds

```
            base_hf
              │  (round 1 seeds both sides)
   ┌──────────┴──────────┐
   ▼                     ▼
Challenger HF  ──┐   Solver HF ──────────────┐
 (round r)       │    (round r-1)            │
                 │ serve as reward server ───┘  (Challenger phase)
                 │
                 └─ serve in collection ──► round_r.parquet ──► Solver phase ──► Solver HF (round r)
                                                                                    │
                                                                                    └─► next round
```

---

## 4. Checkpoint strategy (why it just works)

Each phase uses a **fresh `--save` dir per round** and carries weights forward via
`--hf-checkpoint`; `--num-rollout = m` (or `n`) and `--save-interval = m` (or `n`).
A fresh empty save dir has no `latest_checkpointed_iteration.txt`, so slime starts
at `start_rollout_id=0`, runs exactly `m`/`n` steps, and saves one checkpoint at
the end. Optimizer/RNG are intentionally **not** carried across rounds — each round
is a distinct curriculum, and HF conversion discards the optimizer anyway. LR is a
constant `1e-6`.

Output layout under `ckpt_root`:

```
ckpt_root/
  challenger/round_r/iter_000000m/...        # FSDP/DCP
  solver/round_r/iter_000000n/...            # FSDP/DCP
  hf/challenger/round_r/                      # converted HF (servable)
  hf/solver/round_r/                          # converted HF (servable + next --hf-checkpoint)
  data/challenger_<type>_round_r.parquet     # disjoint per-round Challenger slice
  data/solver/round_r_images.jsonl           # that round's images (collection scans these)
  data/solver/round_r.parquet                # collected per round
  data/eval/round_<r>/solver/...             # Solver eval (if eval_questions set)
  data/eval/summary.csv                      # cross-round eval accuracy trend
  data/metrics/round_<r>.json                # collect-stage pass/uncertainty/margin
  data/metrics/summary.csv                   # cross-round difficulty trend
  data/probe/round_<r>.jsonl                 # fixed-image Challenger probe (if probe_count>0)
  state/*.done                               # per-step resume sentinels (see below)
```

### Resuming a broken run

`train_rzero.sh` is **restartable**. Every step writes a sentinel under
`ckpt_root/state/` once it finishes (`r<r>_chal_parquet`, `r<r>_chal_train`,
`r<r>_chal_hf`, `r<r>_collect`, `r<r>_solv_train`, `r<r>_solv_hf`,
`eval_round_<r>`). Re-run the **same command** and it fast-forwards past every
completed step — the slow, expensive-to-recompute artifacts (per-round Challenger
parquet built by selective search, the MCQ collection pass, and Solver eval) are
reused instead of redone. The training phases are short (a few steps) and keep no
intermediate FSDP checkpoints, so resume is per-step: a phase that didn't finish is
simply re-run whole. The collect/eval summary CSVs are rewritten idempotently by
round, so a resumed re-run never duplicates a row.

```bash
# Default: resume (honor sentinels). Just re-run after a crash.
bash examples/visual_rzero/exps/rzero/scripts/train_rzero.sh configs/rzero.yaml

RESUME=0 bash .../train_rzero.sh configs/rzero.yaml   # ignore sentinels, recompute everything
FRESH=1  bash .../train_rzero.sh configs/rzero.yaml   # wipe state/ first, clean run from round 1
```

To redo one specific step, delete its sentinel, e.g.
`rm ckpt_root/state/r2_collect.done` then re-run.

---

## 5. GPU layout (single 8-GPU node example; set via the config)

| Sub-phase | Allocation |
|---|---|
| Challenger phase | Served Solver on top `solver_serve_gpus`; Challenger trains on the rest (= `challenger_rl`). |
| Collection | Solver server low half (`collect_solver_gpus`, :30001) + Challenger server high half (`collect_challenger_gpus`, :30002), disjoint. |
| Solver phase | All GPUs to the Solver actor (FSDP + its own sglang rollout). |

---

## 6. Monitoring (is the Solver improving?)

Three optional observability layers, all writing files under `${ckpt_root}/data/`
(no wandb). Each self-disables when its config knob is empty/0.

**Solver eval (baseline + per round).** Set `eval_questions` to a fixed external
benchmark in V\*-schema JSONL (`{image,text,label,category,question_id}`) and
optionally `eval_image_root`. `train_rzero.sh` then evals the Solver once before
round 1 (the baseline, round 0) and once after each round's Solver export — always
while GPUs are free between phases. It reuses `challenger_explore/eval_solver.py`
(runs the Solver `eval_n_samples`× per question in **tool and direct** modes) +
`compute_metrics.py` (accuracy + uncertainty margins). Read the trend in
`data/eval/summary.csv` (one row per round: `acc_tool_at_n`, `acc_direct_at_n`, …);
full per-question detail is under `data/eval/round_<r>/solver/`. Run a single eval
by hand:

```bash
SOLVER_HF=<hf dir> EVAL_QUESTIONS=<bench.jsonl> EVAL_IMAGE_ROOT=<root> \
OUT_DIR=/tmp/eval_r0 ROUND_TAG=0 SUMMARY_CSV=/tmp/eval_summary.csv \
  bash examples/visual_rzero/exps/rzero/scripts/eval_solver.sh
```

**Collection difficulty metrics (always on).** Every round's collect pass writes
`data/metrics/round_<r>.json`: per-MCQ and aggregate **pass-rate, uncertainty**
(`1−2|p̂−0.5|`, peaks at a 50/50 Solver split), and **margin** (top-1 minus top-2
vote share) over *all* generated MCQs and over the *kept* (in-band) subset, plus a
pass-rate histogram and the filter yield. `data/metrics/summary.csv` is the
cross-round roll-up. The kept MCQs also carry `solver_uncertainty` / `solver_margin`
in their parquet metadata.

**Fixed-image probe.** Set `probe_count: N` to re-ask the Challenger on the first
`N` images of the pool each round (no difficulty filter), recording the MCQ text +
gold + Solver pass/uncertainty/margin to `data/probe/round_<r>.jsonl`. It reuses the
collection's already-live servers (free), and the per-round files diff cleanly to
show how the same image's question evolves as the Challenger trains.

---

## 7. Quickstart

```bash
# 1) Provide an image pool jsonl ({"image_path": "..."} per line) and point
#    configs/rzero.yaml at it (images_jsonl / image_root). Set rounds/m/n and the
#    GPU split for your box.

# 2) Run the whole loop. Per-round disjoint Challenger parquets are built automatically.
bash examples/visual_rzero/exps/rzero/scripts/train_rzero.sh \
     examples/visual_rzero/exps/rzero/configs/rzero.yaml
```

Final artifacts land in `${ckpt_root}/hf/challenger/round_R` and
`${ckpt_root}/hf/solver/round_R`.

### Debug the rollouts first (no training)

Before committing GPU-hours to a real co-training run, sanity-check each side's
rollout with slime's `--debug-rollout-only` mode (runs the rollout + reward only —
no weight sync, no FSDP actor — and dumps every trajectory to a `.pt`):

```bash
# WRITE side (Challenger rollout) — existing challenger_rl debug script:
bash examples/visual_rzero/exps/challenger_rl/scripts/debug_train_configurable.sh

# SOLVE side (Solver rollout) — this experiment's debug script. Builds a tiny
# SYNTHETIC parquet from the image pool (no servers / no collection pass needed),
# then rolls out the multi-turn zoom loop + reward and dumps the result:
IMAGES_JSONL=/path/to/images.jsonl IMAGE_ROOT=/path/to/images \
  bash examples/visual_rzero/exps/rzero/scripts/debug_solver_rollout.sh

# ...or debug against a REAL collected parquet:
SOLVER_PARQUET=${ckpt_root}/data/solver/round_1.parquet \
  bash examples/visual_rzero/exps/rzero/scripts/debug_solver_rollout.sh
```

Then inspect tokens / `loss_mask` / log-probs / reward / the stashed `<answer>`:

```bash
python tools/rollout_token_viewer.py debug_results/solver_rollout_0.pt --serve --port 9998
```

Check that the zoom loop fires (`<tool_call>` → cropped `<tool_response>`), the
loss mask is **1 on model tokens / 0 on injected crop tokens**, the episode ends
on `<answer>…</answer>` (or the format penalty applies), and the reward is
`1.0 / 0.0 / −0.5` as expected. `debug_make_solver_parquet.py` reuses the exact
row schema and image encoding of `collect_mcqs.py`, so a synthetic row is loaded
identically to a real one — only the MCQ text + gold letter are fabricated.

### Smoke test (R=1, m=2, n=2)

Use a tiny pool (4–6 images) and a smoke config with `rounds:1,
challenger_steps:2, solver_steps:2`. Loosen the difficulty band so a weak early
Solver still yields MCQs:

```bash
DIFF_LOW=0 DIFF_HIGH=1 FILTER_K=2 LIMIT=6 \
  bash examples/visual_rzero/exps/rzero/scripts/train_rzero.sh configs/rzero_smoke.yaml
```

Validate per stage: `challenger/round_1/iter_0000002/model/.metadata` exists and
the tracker says `2`; the HF export has `config.json` + `*.safetensors` +
tokenizer; the parquet has ≥1 row whose system prompt contains `image_zoom_in_tool`,
`metadata.gold_label ∈ {A,B,C,D}`, and `images[0]` starts `data:image`;
`solver/round_1/iter_0000002/` exists; `hf/solver/round_1` serves.

---

## 8. Multiple model families (Qwen3-VL / Qwen2.5-VL)

The Challenger and Solver can be **different models and families**. Family
behavior (bbox convention, smart-resize factor, tool schema, prompts) lives in
`examples/visual_rzero/exps/vlm_family.py`:

| | Qwen3-VL | Qwen2.5-VL |
|---|---|---|
| `bbox_2d` coords | relative 0–1000 | absolute pixels |
| smart-resize factor | 32 | 28 |
| tool schema | has `img_idx` | no `img_idx` |
| finalize nudge | — (unchanged) | last-turn "finalize now" reminder |

Per-side yaml keys (all optional; empty = fall back to the single-model
`base_hf` / `model_name` / qwen3-4B serve configs, so old configs run unchanged):

```yaml
challenger_base_hf: /root/slime-rzero/pretrained_models/Qwen3-VL-4B-Instruct
solver_base_hf:     /root/slime-rzero/pretrained_models/Qwen2.5-VL-7B-Instruct
challenger_serve_config: ""                              # qwen3 4B default
solver_serve_config: serve_solver_qwen2_5_vl_7b.yaml     # resolved under configs/
# challenger_family / solver_family: usually leave empty — auto-detected from
# each side's HF config.json model_type (exports pass the per-side ORIGIN_HF,
# so per-round checkpoints keep the right model_type).
```

Ready-made experiment configs: `configs/rzero-chal_qwen3_4b-solv_qwen2_5_7b.yaml`
(cross-family) and `configs/rzero-qwen2_5_7b.yaml` (both sides Qwen2.5-VL-7B).
`debug_pipeline.sh` takes `CHALLENGER_HF` / `SOLVER_HF` env to smoke any combo
per stage. Family invariants (verbatim prompts, crop-math parity, weight-name
remap) are pinned by `exps/tests/` — run
`PYTHONPATH=. pytest examples/visual_rzero/exps/tests/` after touching prompt
or crop code.

Qwen2.5-VL colocated training additionally relies on the FSDP→sglang weight-
NAME remap in `slime/backends/fsdp_utils/update_weight_utils.py` (transformers
≥ 4.52 renamed modules to `model.visual.*` / `model.language_model.*`; sglang's
`qwen2_5_vl` loader still expects the on-disk `visual.*` / `model.*` names and
would KeyError / silently drop weights otherwise; sglang's `qwen3_vl` loader
normalizes the prefixes itself, so Qwen3-VL never needed it).

---

## 9. Notes / gotchas

- **Do not** set `--rollout-max-context-len` for the VLM run (it trips a broken
  length-filter path); the multi-turn transcript is capped by
  `--rollout-max-response-len`.
- The Solver's on-policy tool-response framing uses `USER_PROMPT_TOOL` — the same
  reminder the HTTP Solver sees at collection time — so training and collection
  present **identical** tool-response framing (no train/collect distribution shift).
- `collect_mcqs.py` reuses `data_prep.py`'s `_cap_image_edge` + `_pil_to_data_url`
  verbatim so the parquet image matches the resolution the Solver crops at train
  time. Crop geometry must agree.
- If the difficulty filter drops everything (Solver too weak or too strong early
  on), `collect_mcqs.py` fails loudly. Widen the band or lower `--filter-k`.
- The Challenger can be any `challenger_rl` variant (`naive`, `tool_zoom_in`,
  `tool_zoom_in_sample`, `tool_zoom_in_free`) via `challenger_type`; the default
  is `tool_zoom_in_sample`.
