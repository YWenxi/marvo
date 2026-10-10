# Marvo

*Self-evolution via margin reward.*

> **⚠️ Warning: this repository is undergoing a large refactor.**
> Code layout, configs, and APIs may change substantially between commits.
> Treat the current tree as a research snapshot, not a stable release.

**Marvo** is a **co-training pipeline** in which two VLMs push each other
up a difficulty gradient — one generates visual-reasoning problems, the other
solves them — without ever touching human labels. It is built on a fork of
[slime](https://github.com/THUDM/slime) (Megatron training × sglang rollout).

The loop runs for `R` rounds. Every round:

- **Challenger train** — a VLM generates multiple-choice *questions* from
  unlabeled images (optionally using regional-proposal tools to target
  non-salient crops). The Challenger's reward comes from the **Solver's**
  accuracy on those questions (*solver-scored*: raw accuracy, tool-vs-direct
  margin, or self-consistency uncertainty). So the Challenger learns to write
  questions that the current Solver can't answer — no gold labels required.
- **Solver train** — a VLM answers those MCQs in several modes:
  - **direct** — answer from the full image.
  - **tool** — answer by taking iterative `image_zoom_in_tool` crops
    (think-with-image style).
  - **code** — answer by writing Python against the image in a persistent
    `code_interpreter` sandbox (PyVision style: the image is pre-loaded as
    `image_clue_0`; stdout and `plt.show()` figures come back as the next
    observation).

  Its reward is the gold MCQ letter the Challenger baked in.
- **Collection** — the latest Solver attempts every round's MCQs; a
  difficulty-band filter keeps questions the Solver can't trivially answer but
  also can't *never* answer, so training data stays informative. A
  fixed-image **probe** tracks pass rates over time.
- **Eval** — score the Solver on fixed external benchmarks (V*, MathVista,
  MathVerse, MathVision, HR-Bench, ChartQA, RealworldQA, …), producing
  aggregate metrics and per-question traces.

These phases co-evolve: each round the Challenger adapts to the Solver (which
just improved), and the Solver adapts to the new MCQs (which just got harder).
A sentinel-based resume contract lets runs stop and restart without
recomputing finished work.

## Repository layout

The pipeline lives under [`examples/marvo/`](examples/marvo/),
a self-contained package built around three goals: decoupled plugin
registries (models / tools / agents / rewards), a single unified YAML config,
and a Python orchestrator for the round loop, GPU splits, sglang server
lifecycle, HF export, and eval.

```
examples/marvo/
  registry.py      name-or-dotted-path plugin resolution
  config.py        the unified config (dataclasses + YAML loader)
  models/          ModelPlugin axis: base, geometry, qwen3_vl, qwen2_5_vl
  tools/           Tool axis: image_zoom_in_tool, code_interpreter
  agents/          Agent axis: tool-loop engine, mcq_challenger, mcq_solver
  rewards/         Reward axis: solver_scored (margin/acc/unc), gold_answer
  data/            image pool, proposers/filters, parquet prep, MCQ collection
  pipeline/        sglang serve lifecycle, training-phase runner, eval, orchestrator
  eval/            standalone public-benchmark harness (MCQ + open + math)
  entrypoints/     train_agent.py (slime entrypoint), run.py (CLI)
  viewers/         self-contained HTML browsers for run artifacts
  configs/         flagship unified configs (base / pyvision / zoom / code / eval)
  tests/           pins marvo prompts/geometry/rows/rewards/eval against v1
```

Supporting pieces:

- [`examples/visual_rzero/`](examples/visual_rzero/) — the original (v1)
  implementation, kept for reference and pinned against by the marvo test
  suite.
- [`examples/pyvision_sft/`](examples/pyvision_sft/) — PyVision-style VLM SFT
  pipeline (`sft_rollout_vlm`) for building tool-use base models.
- [`scripts/`](scripts/) — run launchers (`run_3r_official*.sh`,
  `run_5r_pyvisionpool.sh`, sweep scripts) and analysis utilities (eval
  scoring, question-distribution plots, trace viewers).

## Quick start

Launch a full co-training run from a single YAML:

```bash
PYTHONPATH=$PWD python3 -m examples.marvo.entrypoints.run \
    examples/marvo/configs/base/rzero_qwen2_5_3b.yaml
```

Resume/checkpoint contract: per-step sentinels under `$CKPT_ROOT/state/`
(`run.resume`), `run.fresh` to force a clean run, `run.prune_fsdp` and
`run.max_hf_keep` for disk retention, and an immutable per-invocation snapshot
under `$CKPT_ROOT/snapshots/`.

Benchmark one model on the public suites with the standalone eval harness:

```bash
PYTHONPATH=$PWD python3 -m examples.marvo.eval.run \
    examples/marvo/configs/eval/pyvision_image_7b_sft.yaml \
    [--limit 40] [--benchmarks mathvision,mathverse] [--modes pyvision,direct]
```

See the [package README](examples/marvo/README.md) for the full
layout, plugin extension guide (new models, tools, agents, rewards), and the
artifact viewers.

## Acknowledgements

This project is built on [slime](https://github.com/THUDM/slime) and draws on
[PyVision](https://arxiv.org/abs/2507.07998) (PyVision-RL) for the
code-interpreter rollout regime. Thanks to the SGLang, Megatron-LM, and
mbridge communities.
