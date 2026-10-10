# Marvo

*Self-evolution via margin reward.*

## Introduction

Marvo is a **co-training pipeline** in which two VLMs push each
other up a difficulty gradient — one generates visual-reasoning problems, the
other solves them — without ever touching human labels. It is built on
[slime](https://github.com/THUDM/slime) (Megatron training × sglang
rollout).

The loop runs for `R` rounds. Every round:

- **Challenger train** — a VLM generates multiple-choice *questions* from
  unlabeled images (optionally using regional-proposal tools to target
  non-salient crops). The Challenger's reward comes from the **Solver's**
  accuracy on those questions (*solver-scored*: raw accuracy, tool-vs-direct
  margin, or self-consistency uncertainty). So the Challenger learns to write
  questions that the current Solver can't answer — no gold labels required.
- **Solver train** — a VLM answers those MCQs in these modes:
  - **direct** — answer from the full image.
  - **tool** — answer by taking iterative `image_zoom_in_tool` crops
    (think-with-image style).
  - **code** — answer by writing Python against the image in a persistent
    `code_interpreter` sandbox (PyVision style: the image is pre-loaded as
    `image_clue_0`; stdout and `plt.show()` figures come back as the next
    observation).
  Its reward is the gold MCQ letter the Challenger baked in.
- **Collection** — the latest Solver attempts every round's MCQs;
  a difficulty-band filter (`solver_pass_rate ∈ [0.25, 0.75]`) keeps
  questions the Solver can't trivially answer but also can't *never* answer,
  so training data stays informative. A fixed-image **probe** tracks pass
  rates over time.
- **Eval** — score the Solver on fixed external benchmarks (vstar, …),
  producing aggregate metrics and per-question traces.

These phases co-evolve: each round the Challenger adapts to the Solver (which
just improved), and the Solver adapts to the new MCQs (which just got harder).
All scores and data land under a single `ckpt_root`; a sentinel-based resume
contract lets runs stop and restart without recomputing finished work.

`marvo` re-implements that pipeline around three goals:

- **Decoupled plugins.** Models, tools, rollout behaviors (agents), and
  rewards are independent registries. Supporting a new model or a new tool
  means writing one plugin and wiring it in the config — never editing the
  pipeline.
- **One config.** A single YAML covers models, agents, rewards, *all*
  training hyperparameters (including the ones v1 hardcoded in bash), data,
  collection, eval, and GPU resources.
- **Python orchestrator.** The round loop, resume sentinels, run snapshots,
  GPU splits, sglang server lifecycle, HF export, and eval are Python
  functions, driven by `entrypoints/run.py`.

The package is **self-contained**: prompt literals and geometry are ported
from v1 and pinned byte-for-byte / numerically against it by `tests/` (v1 is
imported by tests only, never at runtime).

## Layout

```
registry.py            name-or-dotted-path plugin resolution
config.py              the unified config (dataclasses + YAML loader) + WorkerConfig
mcq.py                 shared MCQ literals + parsing + letter extraction
client.py              SolverClient (HTTP solve loops: tool / direct / code)
models/                ModelPlugin axis: base, geometry, qwen3_vl, qwen2_5_vl
tools/                 Tool axis: Tool ABC + image_zoom_in_tool +
                       code_interpreter (per-episode sandboxed Python)
agents/                Agent axis: generic tool-loop engine, mcq_challenger,
                       mcq_solver, slime dispatch (generate/custom_rm/metrics)
rewards/               Reward axis: solver_scored (margin/acc/unc), gold_answer
data/                  image pool + proposers/filters, challenger parquet prep,
                       solver rows, MCQ collection pass
pipeline/              sglang serve lifecycle, FSDP->HF convert, training-phase
                       runner, eval phase, the orchestrator
eval/                  standalone public-benchmark harness (MathVista,
                       MathVerse, MathVision, HR-Bench, ChartQA, RealworldQA,
                       V*): MCQ + open-ended + math scoring, YAML-driven
entrypoints/           train_agent.py (generic slime entrypoint), run.py (CLI)
viewers/               self-contained HTML browsers for ckpt_root artifacts
configs/               flagship unified configs
tests/                 pins marvo prompts/geometry/rows/rewards/eval against v1
references/            raw material for future tools
```

## Running

```bash
PYTHONPATH=/root/slime-rzero python3 -m examples.marvo.entrypoints.run \
    examples/marvo/configs/base/rzero_qwen2_5_3b.yaml
```

Resume/checkpoint contract is unchanged from v1: per-step sentinels under
`$CKPT_ROOT/state/` (`run.resume`), `run.fresh` to force a clean run,
`run.prune_fsdp` and `run.max_hf_keep` for disk retention, and an immutable
per-invocation snapshot under `$CKPT_ROOT/snapshots/`.

## Benchmarking one model on public datasets

The pipeline's eval phase only scores MCQ benchmarks (internal jsonl format).
`eval/` is the standalone harness for the public suites under
`datasets/dataset_for_eval` — MCQ, open-ended, and math questions, with
rule-based extraction/scoring ported from the official repos (`references/`):

```bash
PYTHONPATH=/root/slime-rzero python3 -m examples.marvo.eval.run \
    examples/marvo/configs/eval/pyvision_image_7b_sft.yaml \
    [--limit 40] [--benchmarks mathvision,mathverse] [--modes pyvision,direct] \
    [--direct-url http://127.0.0.1:30001/v1]   # skip serving, hit a live server
```

The YAML configures the model (path/plugin/gpus/fleet), sampling defaults
(modes, temperature, max_workers, max_tool_turns, strict_reference), and the
benchmark list with per-benchmark `limit`/loader filters (MathVerse
`versions`, MathVista `question_types`) and sampling overrides. Outputs per
benchmark under `out_dir`: `raw_predictions_<mode>.jsonl` (written
incrementally), scored `predictions_<mode>.jsonl`, `metrics_<mode>.json`
(overall + category/level/version breakdowns), and a cross-benchmark
`summary.csv` with the PyVision paper reference column. `runner.rescore(dir,
mode)` re-scores raw predictions after extraction tweaks — no regeneration.

## Viewing intermediate outputs

`viewers/` builds self-contained HTML browsers (embedded data, works over
file://) for the artifacts a run drops in its `ckpt_root`, in the spirit of
`tools/rollout_token_viewer.py`:

```bash
# Eval: per-question tool/direct responses across rounds, aggregates,
# by-category table, round-over-round flip filters.
python3 -m examples.marvo.viewers.eval_viewer <ckpt_root> [--benchmark vstar]

# Collection: pass-rate histograms, kept-MCQ solver training rows,
# fixed-image probe evolution across rounds.
python3 -m examples.marvo.viewers.collection_viewer <ckpt_root>

# Probe: one row per fixed probe image, one column per round — how the
# Challenger's question for the same image evolves. Word diff vs previous
# round, star rows into a paper shortlist, chrome-less paper view.
python3 -m examples.marvo.viewers.probe_viewer <ckpt_root> [<ckpt_root> ...]

# Training data: message threads + images of any training parquet
# (challenger prompts or solver rows).
python3 -m examples.marvo.viewers.parquet_viewer <ckpt_root>/data/challenger_<variant>_round_1.parquet
```

Each writes a single HTML file (default: next to the artifacts) and serves it
(`--no-serve` to skip, `--port` to change). Question/dataset images are
resolved through the run's `snapshots/latest/resolved_config.json`.

## Extending

Every plugin slot in the config accepts a **registered name** or a **dotted
path** (`my_pkg.my_module:MyThing`); user-defined plugins live outside this
package. The slime workers resolve them through the same mechanism, so the
wiring below is all that's needed.

### A new model

Write a `ModelPlugin` (geometry + verbatim prompts + tool-spec overrides +
serve defaults — see `models/qwen2_5_vl.py`) and reference it:

```yaml
models:
  challenger: {plugin: my_pkg.models:MY_MODEL, base_hf: /path/to/hf}
```

Set `hf_model_types` on the plugin so `detect_model` can auto-detect it from
exported checkpoints' `config.json`. Pin its prompts with a test like
`tests/test_prompts_pinned.py`. (Note: slime's weight-sync name remapping
lives in slime core keyed by `model_type` — a model with a non-standard
state-dict layout may also need a remapper there.)

### A new tool

Subclass `tools.Tool` (`parse_calls` / `execute` / `render_blocks`, plus a
`default_spec`), then give the agent your tool list:

```yaml
challenger:
  agent: {name: mcq_challenger, params: {variant: tool_zoom_in_free, tools: [my_pkg.tools:MyTool]}}
```

Stateful tools key per-episode resources on `ToolContext.episode_key` and
release them in `Tool.close(ctx)` (called by the engine in a `finally`); the
built-in `code_interpreter` (`tools/code_interpreter.py` +
`tools/sandbox.py`, ported from
`references/pyvison-rl/safe_persis_shared_vis_python_exe.py`) is the
reference implementation of that pattern. The code regime has its own
end-to-end wiring: challenger variant `tool_code_free`, solver row mode
`code` (plus `code_both` co-training), reward primary mode `code`, eval mode
`code`/`all` — see `configs/code/rzero_code_qwen3_4b.yaml`.

### A new rollout behavior (agent)

Either write an `Agent` subclass (prompt building + episode hooks over the
generic engine) or — simplest — a plain slime-style generate function:

```python
async def my_generate(args, sample, sampling_params): ...
```

```yaml
solver:
  agent: my_pkg.my_rollouts:my_generate
```

Plain functions are wrapped automatically (`agents.FunctionAgent`); the
training parquet's `messages` are then your own data prep's job.

### A new reward

Subclass `rewards.Reward` (gets the full `RewardContext`: worker config +
policy model plugin) or supply a plain `async def my_rm(args, sample) -> float`:

```yaml
challenger:
  reward: {name: my_pkg.my_rewards:my_rm, params: {}}
```

## Relationship to v1

`examples/visual_rzero` is untouched and remains the reference. marvo's parity
guarantees are enforced by tests: prompt literals byte-identical, geometry
numerically identical, `build_messages` identical for every challenger
variant × model, solver training rows identical, reward formulas identical
(one deliberate fix: v1's `log_acc_margin` fell through to a `ValueError`;
marvo returns the intended log ratio), eval metrics identical.
