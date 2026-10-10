"""The standalone benchmark-eval YAML config.

Separate from the unified TRAINING config (``config.py``): this drives only
``eval/run.py`` — serve one model, run a list of public benchmarks. Same
strict-validation style (unknown keys rejected).

    model:
      path: /root/slime-rzero/pretrained_models/PyVision-Image-7B-SFT
      plugin: ""                    # empty = auto-detect from config.json
      gpus: "0,1,2,3,4,5,6,7"
      port: 30001
      fleet: auto                   # sglang fleet size ("auto" = gpus//2)
      serve: {}                     # extra sglang flags over plugin defaults
    sampling:                       # defaults; per-benchmark overrides below
      modes: [pyvision]
      temperature: 0.0
      ...
    benchmarks:
      - name: mathvision
        limit: 40                   # smoke
        versions: [...]             # benchmark-specific loader kwargs
        sampling: {max_workers: 32} # per-benchmark sampling overrides
    out_dir: evals/bench_pyvision_sft
    tag: pyvision-image-7b-sft      # summary-csv row label
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from examples.marvo.config import _coerce  # reuse strict coercion


@dataclass
class EvalModelConfig:
    path: str = ""
    plugin: str = ""
    gpus: str = "0,1,2,3,4,5,6,7"
    port: int = 30001
    fleet: int | str = 1              # int or "auto"
    serve: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalSamplingConfig:
    modes: list[str] = field(default_factory=lambda: ["pyvision"])
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int | None = None          # None = don't send (server default -1)
    min_p: float | None = None        # None = don't send (server default 0)
    n_samples: int = 1
    max_tokens: int = 10240
    max_tool_turns: int = 20   # tightened from official 50 (2026-09-11 turn-stats analysis: -0.001 acc, kills straggler tail)
    repetition_penalty: float = 1.0
    max_workers: int = 64
    strict_reference: bool = True     # reference-faithful pyvision episodes
    official_reference: bool = False  # released PyVision-RL-Eval protocol tier:
                                      # length-retry x5, image-cap aborts,
                                      # episode retry (official 40; we default
                                      # 5) + denominator drop,
                                      # <tool_response> wire format, permissive
                                      # sandbox, 300s timeouts (eval-only)
    # DEVIATION from official (40): doomed questions retry whole episodes and
    # dominate wall-clock; 5 bounds the tail while still absorbing transients.
    max_episode_retries: int = 5      # official eval_gpt_pl.py uses 40
    # Episode image cap under official_reference (official 50). In-training
    # inter-round evals tighten it (20) to match the rollout budget.
    max_images: int = 50
    # Sandbox execution timeout per code turn. None = auto (300s official /
    # 30s strict); an explicit value wins (user-directed 120s 2026-09-14 to
    # bound the sandboxed-code straggler tail).
    sandbox_timeout: float | None = None

    def merged(self, override: dict[str, Any] | None) -> "EvalSamplingConfig":
        if not override:
            return self
        known = {f.name for f in dataclasses.fields(self)}
        unknown = sorted(set(override) - known)
        if unknown:
            raise ValueError(f"sampling override: unknown keys {unknown}; known: {sorted(known)}")
        return dataclasses.replace(self, **override)


@dataclass
class BenchmarkSpec:
    name: str
    limit: int | None = None
    shuffle_seed: int | None = None
    # Loader kwargs (mathverse: versions/question_types/prompt_style;
    # mathvista: question_types) — validated by the loader signature.
    loader: dict[str, Any] = field(default_factory=dict)
    sampling: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalRunConfig:
    model: EvalModelConfig = field(default_factory=EvalModelConfig)
    sampling: EvalSamplingConfig = field(default_factory=EvalSamplingConfig)
    benchmarks: list[BenchmarkSpec] = field(default_factory=list)
    out_dir: str = "evals/bench"
    tag: str = ""


def load_eval_config(path: str | Path) -> EvalRunConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    known = {f.name for f in dataclasses.fields(EvalRunConfig)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"{path}: unknown top-level keys {unknown}; known: {sorted(known)}")
    cfg = EvalRunConfig(
        model=_coerce(EvalModelConfig, raw.get("model"), "model"),
        sampling=_coerce(EvalSamplingConfig, raw.get("sampling"), "sampling"),
        benchmarks=[
            _coerce(BenchmarkSpec, b, f"benchmarks[{i}]")
            for i, b in enumerate(raw.get("benchmarks") or [])
        ],
        out_dir=raw.get("out_dir", "evals/bench"),
        tag=raw.get("tag", ""),
    )
    if not cfg.model.path:
        raise ValueError(f"{path}: model.path is required")
    if not cfg.benchmarks:
        raise ValueError(f"{path}: benchmarks must be non-empty")
    valid_modes = {"tool", "direct", "code", "pyvision"}
    bad = [m for m in cfg.sampling.modes if m not in valid_modes]
    if not cfg.sampling.modes or bad:
        raise ValueError(f"sampling.modes: invalid {bad}; valid: {sorted(valid_modes)}")
    return cfg


__all__ = [
    "EvalModelConfig", "EvalSamplingConfig", "BenchmarkSpec",
    "EvalRunConfig", "load_eval_config",
]
