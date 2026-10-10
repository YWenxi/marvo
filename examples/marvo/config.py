"""The unified v2 training config: one YAML drives the whole pipeline.

Everything that used to be split across the loop YAML, per-phase bash-script
defaults, and hardcoded slime flags now lives here, in nested sections:

    run:         loop control (rounds, ckpt_root, resume/prune, wandb)
    models:      per-side model plugins + base HFs + sglang serve overrides
    data:        image pool + proposal pipeline
    challenger:  agent, reward, training hyperparameters, served-Solver sampling
    solver:      agent, reward, training hyperparameters, train modes
    collection:  difficulty filter + collection sampling + probe
    eval:        benchmarks + eval sampling
    resources:   single-node GPU splits

Plugin slots (``models.*.plugin``, ``challenger.agent``, ``challenger.reward``,
``solver.agent``, ``solver.reward``, ``data.proposer``, ``data.filter``) accept
a registered name or a dotted path -- see ``registry.resolve``.

``load_config`` validates strictly (unknown keys are rejected so typos fail
fast). ``WorkerConfig`` is the small serialized slice handed to the slime
workers (the rollout/reward dispatch reads it back via --rz2-config).
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_type_hints

import yaml


# --- helpers ------------------------------------------------------------------
def _coerce(cls, data, section: str):
    """Build a dataclass from a YAML mapping, rejecting unknown keys.

    A ``PluginSpec`` field also accepts a bare string (``agent: mcq_solver``)
    as shorthand for ``{name: mcq_solver}``.
    """
    if cls is PluginSpec and isinstance(data, str):
        return PluginSpec(name=data)
    data = dict(data or {})
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise ValueError(f"{section}: unknown config keys {unknown}; known: {sorted(fields)}")
    hints = get_type_hints(cls)
    for name in fields:
        if name in data and name in hints and dataclasses.is_dataclass(hints[name]):
            data[name] = _coerce(hints[name], data[name], f"{section}.{name}")
    return cls(**data)


def _asdict(obj) -> dict:
    return dataclasses.asdict(obj)


# --- sections -------------------------------------------------------------------
@dataclass
class RunConfig:
    name: str = "rzero-v2"
    rounds: int = 6
    ckpt_root: str = ""
    # Resume / checkpoint retention (same contract as v1's train_rzero.sh).
    resume: bool = True          # honor per-step sentinels under ckpt_root/state
    fresh: bool = False          # wipe sentinels first (force a clean run)
    prune_fsdp: bool = True      # drop a phase's FSDP dir once its HF export done
    max_hf_keep: int | None = None  # keep only the N most recent per-round HF ckpts
    # wandb: project always set; groups derived from run.name unless overridden.
    wandb_project: str = "visual-thinking-rzero"
    wandb_group_prefix: str = ""  # default: f"rzero-{name}" lowercased


@dataclass
class ModelSideConfig:
    # Registered model-plugin name ("qwen2_5_vl") or dotted path
    # ("my_pkg.plugins:MY_MODEL"). Empty => auto-detect from base_hf config.json.
    plugin: str = ""
    base_hf: str = ""
    # sglang server flags for serving this model (merged over the plugin's
    # default_serve). model-path/port/host are set by the pipeline.
    serve: dict[str, Any] = field(default_factory=dict)
    # Label only (wandb group + snapshot manifest); default: run.name.
    model_name: str = ""


@dataclass
class ModelsConfig:
    challenger: ModelSideConfig = field(default_factory=ModelSideConfig)
    solver: ModelSideConfig = field(default_factory=ModelSideConfig)


@dataclass
class DataConfig:
    images_jsonl: str = ""
    image_root: str = ""
    image_key: str = ""          # jsonl key for the image path (auto when empty)
    max_image_edge: int = 1024   # cap the long edge; bounds image tokens
    keep_duplicates: bool = False
    # Proposal pipeline (only used by proposal-surfacing challenger variants).
    proposer: dict[str, Any] = field(default_factory=lambda: {
        "name": "selective_search", "mode": "fast", "top_n": 128, "thumbnail_max": 500,
    })
    filter: dict[str, Any] = field(default_factory=lambda: {"name": "info_intensity"})
    sample_k: int = 2            # proposals kept per row for the _sample variant
    sample_seed: int | None = None
    # Challenger per-round slicing.
    shuffle_seed: int = 42
    images_per_round: int | None = None  # default: rollout_batch_size * steps
    prep_workers: int = 32


@dataclass
class TrainingConfig:
    """All slime training hyperparameters for one phase (nothing hardcoded)."""

    steps: int = 20              # --num-rollout for this round's phase
    rollout_batch_size: int = 8
    n_samples_per_prompt: int = 8
    max_response_len: int = 4096  # --rollout-max-response-len
    temperature: float = 1.0     # --rollout-temperature
    # Batching: global = rollout_batch_size * n_samples_per_prompt unless set.
    global_batch_size: int | None = None
    # Optimizer.
    optimizer: str = "adam"
    lr: float = 1e-6
    lr_decay_style: str = "constant"
    weight_decay: float = 0.1
    adam_beta1: float = 0.9
    adam_beta2: float = 0.98
    # GRPO / PPO.
    advantage_estimator: str = "grpo"
    kl_loss_coef: float = 0.0
    kl_loss_type: str = "low_var_kl"
    kl_coef: float = 0.0
    entropy_coef: float = 0.0
    eps_clip: float = 0.2
    eps_clip_high: float = 0.28
    # Rollout engine / FSDP.
    sglang_mem_fraction: float = 0.6
    rollout_num_gpus_per_engine: int = 1
    router_balance_abs_threshold: int = 16
    update_weight_buffer_size: int = 536870912
    gradient_checkpointing: bool = True
    attn_implementation: str = "flash_attention_3"
    sglang_attention_backend: str = "fa3"
    # 0 = legacy full-tensor fp32 logprob path; >0 bounds the fp32 [T, vocab]
    # materialization (chunked). See exps/TROUBLESHOOTING.md section 5.
    logprob_chunk_size: int = 0
    # 0 = off; >0 drops rollout samples whose EXPANDED token count (text +
    # image-grid tokens) exceeds the cap, via --rollout-sample-filter-path.
    # Whale guard for the logprob-forward OOM: a single [T, vocab] bf16 logits
    # tensor at T=306k needs 87 GiB (marginfilter r3-solver crash 2026-09-25).
    # logprob_chunk_size does NOT help there — it chunks the reduction, but
    # the model forward materializes full logits first. Sized so normal
    # episodes (max_images hi-res figures + text) stay well under it.
    sample_token_cap: int = 0
    vlm_cache_size_mb: int = 0
    # Async (one-step-pipelined) training via train_async.py: the rollout
    # engines get their OWN GPUs (colocate is asserted off there) and generate
    # rollout N+1 while the trainer consumes N. Halves the phase's GPU count
    # for training, but measured 2026-09-02 to be ~2x faster per step than
    # sync-colocate at 512 seqs/step (7.96 vs ~15 min est.): the overlap +
    # 17s disaggregated weight sync beat the sleep/wake + serialize cycle.
    # Only for phases that need NO co-tenant server (the solver phase;
    # the challenger phase serves the Solver for reward solves).
    async_train: bool = False
    # Dynamic micro-batch packing (slime native, FSDP supported). Measured
    # 2026-09-02 at 512 seqs/step: 12288 and 16384 tie at 7.96-7.97 min/step
    # (vs 9.15 at mbs=1); 12288 keeps ~25% more logits-spike headroom.
    max_tokens_per_gpu: int | None = None

    def resolved_global_batch(self) -> int:
        return self.global_batch_size or self.rollout_batch_size * self.n_samples_per_prompt


@dataclass
class PluginSpec:
    """A plugin reference: registered name or dotted path + constructor params."""

    name: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class SamplingConfig:
    """Sampling knobs for an HTTP-served model (reward Solver / collection)."""

    n_samples: int = 8
    temperature: float = 1.0
    repetition_penalty: float = 1.05
    max_tokens: int = 10240
    max_tool_turns: int = 5
    concurrency: int = 32
    # Reference-faithful pyvision solves (no hint/injection/guards/
    # force-commit). Must match the training agents' strict_reference.
    strict_reference: bool = False
    # Released PyVision-RL-Eval protocol on solver-facing solves (implies
    # strict): <tool_response> wire, last-```python-block extraction,
    # permissive sandbox, 5x length-retry, image-count episode cap.
    official_reference: bool = False
    # Image-count episode cap under official_reference (official eval = 50;
    # training runs tighten it — the 3r official run uses 20).
    max_images: int = 50
    # Truncated-pyvision margin arm (challenger solver_sampling only): when
    # set, *_margin reward types contrast the primary mode against a
    # TRUNCATED pyvision solver (same strict/official wire, code-turn budget
    # clamped to this value, force-commit on exhaustion) instead of direct.
    trunc_max_tool_turns: int | None = None


@dataclass
class ChallengerConfig:
    agent: PluginSpec = field(default_factory=lambda: PluginSpec(
        name="mcq_challenger", params={"variant": "tool_zoom_in_free", "max_turns": 5},
    ))
    reward: PluginSpec = field(default_factory=lambda: PluginSpec(
        name="solver_scored", params={"reward_type": "acc_sqrt_margin"},
    ))
    training: TrainingConfig = field(default_factory=lambda: TrainingConfig(
        vlm_cache_size_mb=4096,
    ))
    # Sampling for the served Solver that scores MCQs during training.
    solver_sampling: SamplingConfig = field(default_factory=SamplingConfig)
    # Which Solver modes the reward runs: tool | direct | code | pyvision | both
    # (*_margin reward types always run primary+direct regardless). And the mode
    # whose value drives single-value rewards when both run; also the
    # collection difficulty filter's solve mode.
    reward_solver_mode: str = "both"
    reward_solver_primary_mode: str = "tool"


@dataclass
class SolverConfig:
    agent: PluginSpec = field(default_factory=lambda: PluginSpec(
        name="mcq_solver", params={"max_turns": 8},
    ))
    reward: PluginSpec = field(default_factory=lambda: PluginSpec(
        name="gold_answer", params={"format_penalty": -0.5, "gold_key": "gold_label"},
    ))
    training: TrainingConfig = field(default_factory=lambda: TrainingConfig(
        max_response_len=6144,
    ))
    # Which prompt regime(s) the collected Solver rows use. `both` = tool+direct
    # co-training; `code_both` = code+direct; `pyvision_both` = pyvision+direct.
    train_mode: str = "tool"     # tool | direct | both | code | code_both | pyvision | pyvision_both
    direct_ratio: float = 0.5    # 0=tool-loop-only, 1=direct-only, (0,1)=co-train


@dataclass
class CollectionConfig:
    filter_k: int = 8
    difficulty_low: float = 0.25
    difficulty_high: float = 0.75
    mcqs_per_image: int = 1
    max_mcqs: int | None = None
    concurrency: int = 8
    min_output_rows: int = 1
    request_timeout: float = 300.0
    challenger_sampling: SamplingConfig = field(default_factory=lambda: SamplingConfig(
        n_samples=1, max_tokens=4096,
    ))
    solver_sampling: SamplingConfig = field(default_factory=SamplingConfig)
    probe_count: int = 0         # fixed-image probe size (0 disables)
    # Training-label source for kept MCQs (collect -> solver rows): the
    # Challenger's own answer, or the Solver's majority vote over the filter_k
    # difficulty probes (R-Zero self-labeling — pass_rate then means majority
    # share, so the band filters self-consistency instead of gold correctness).
    label_source: str = "challenger"   # challenger | solver_vote
    # Difficulty-filter rule applied to each candidate MCQ's solver probes.
    # "pass_band" (default): keep iff primary-mode pass_rate in
    # [difficulty_low, difficulty_high] — the historical R-Zero curriculum.
    # "margin": probe BOTH primary and direct modes and keep iff
    #   (primary pass_rate - direct pass_rate) >= margin_delta
    #   AND primary pass_rate >= margin_min_tool_pass
    # — i.e. keep questions the tool actually helps on (the acc_margin
    # reward-optimal population), with no upper bound on primary pass_rate.
    # Doubles per-candidate probe cost. difficulty_low/high are unused.
    filter_kind: str = "pass_band"     # pass_band | margin
    margin_delta: float = 0.25
    margin_min_tool_pass: float = 0.25


@dataclass
class EvalBenchmark:
    name: str
    questions: str = ""      # legacy backend only; harness loads by name
    image_root: str = ""


@dataclass
class EvalConfig:
    n_samples: int = 1
    temperature: float = 0.0
    repetition_penalty: float = 1.05
    max_tokens: int = 10240
    max_tool_turns: int = 10
    modes: str = "both"          # tool | direct | code | pyvision | both (=tool+direct) | all
    num_workers: int = 64
    interval: int = 1            # eval every N rounds (round-0 baseline and the final round always eval)
    save_trace: bool = True      # persist full tool-mode traces (solver_trace_tool.jsonl)
    serve_gpus: int | None = None  # default: all visible GPUs
    # Reference-faithful pyvision eval; set when the run trains strict.
    strict_reference: bool = False
    # "legacy" = pipeline/eval_phase.py (v1 metrics, in-pipeline only).
    # "harness" = the standalone benchmark harness (eval/ BenchJob path):
    # benchmarks are loaded BY NAME from eval/benchmarks.LOADERS (the
    # EvalBenchmark questions/image_root fields are unused), scoring is the
    # harness's (TIR per-task judges, partial credit, pass@n/maj@n), and the
    # metrics land in data/eval/round_<r>/<bench>/.
    backend: str = "legacy"      # legacy | harness
    # Harness-mode protocol knobs (mirror eval/config.py EvalSamplingConfig).
    official_reference: bool = False
    top_p: float = 1.0
    top_k: int | None = None
    min_p: float | None = None
    max_episode_retries: int = 5
    # Episode image cap under official_reference (official eval = 50).
    # Inter-round quick-validation evals tighten it to match the training
    # rollout budget (20) — the deep-episode tail is the wall-clock driver.
    max_images: int = 50
    benchmarks: list[EvalBenchmark] = field(default_factory=list)


@dataclass
class ResourcesConfig:
    # Challenger phase: served Solver on the top `solver_serve_gpus`; the
    # Challenger trains on the rest.
    solver_serve_gpus: int = 4
    # Collection: Solver server on the low `collect_solver_gpus`, Challenger
    # server on the high `collect_challenger_gpus` (disjoint).
    collect_solver_gpus: int = 4
    collect_challenger_gpus: int = 4
    # Fleet sizes for the collection servers (override the serve block's
    # fleet for this phase only): each fleet worker is one sglang process with
    # its own mm preprocessing gate. 6 solver workers (dp1) / 2 challenger
    # workers (dp1) maximize gates on the 6/2 split; 1 = single dpN server.
    collect_solver_fleet: int = 1
    collect_challenger_fleet: int = 1
    # Tensor-parallel size per collection server worker (1 = legacy dp-per-
    # slice). tp=4 with fleet=1 on a 4-GPU side gives ONE tp4 server instead
    # of a 4xdp1 fleet (single mm gate but one batched engine).
    collect_solver_tp: int = 1
    collect_challenger_tp: int = 1


@dataclass
class Config:
    run: RunConfig = field(default_factory=RunConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    challenger: ChallengerConfig = field(default_factory=ChallengerConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    collection: CollectionConfig = field(default_factory=CollectionConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    resources: ResourcesConfig = field(default_factory=ResourcesConfig)


def _coerce_benchmarks(data: list[dict] | None) -> list[EvalBenchmark]:
    return [_coerce(EvalBenchmark, b, f"eval.benchmarks[{i}]") for i, b in enumerate(data or [])]


def load_config(path: str | Path) -> Config:
    """Load + validate the unified training config from YAML."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    known = {f.name for f in dataclasses.fields(Config)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"{path}: unknown top-level sections {unknown}; known: {sorted(known)}")

    cfg = Config()
    for section, value in raw.items():
        if section == "eval":
            value = dict(value or {})
            value["benchmarks"] = _coerce_benchmarks(value.get("benchmarks"))
        setattr(cfg, section, _coerce(type(getattr(cfg, section)), value, section))

    if not cfg.run.ckpt_root:
        raise ValueError(f"{path}: run.ckpt_root is required")
    _TRAIN_MODES = ("tool", "direct", "both", "code", "code_both", "pyvision", "pyvision_both")
    if cfg.solver.train_mode not in _TRAIN_MODES:
        raise ValueError(
            f"solver.train_mode must be {'|'.join(_TRAIN_MODES)}, got {cfg.solver.train_mode!r}"
        )
    _REWARD_MODES = ("tool", "direct", "code", "pyvision", "both", "")
    for field_name in ("reward_solver_mode", "reward_solver_primary_mode"):
        value = getattr(cfg.challenger, field_name)
        if value not in _REWARD_MODES:
            raise ValueError(
                f"challenger.{field_name} must be tool|direct|code|both, got {value!r}"
            )
    _EVAL_MODES = ("tool", "direct", "code", "pyvision", "both", "all")
    # Comma-separated explicit lists are allowed (e.g. "pyvision,direct" —
    # the acc_margin pair) since "both"/"all" keep their v1 meanings.
    eval_modes = [m.strip() for m in cfg.eval.modes.split(",")]
    if not eval_modes or any(m not in _EVAL_MODES for m in eval_modes):
        raise ValueError(f"eval.modes must be {'|'.join(_EVAL_MODES)}, got {cfg.eval.modes!r}")
    if cfg.eval.interval < 1:
        raise ValueError(f"eval.interval must be >= 1, got {cfg.eval.interval!r}")
    if cfg.eval.backend not in ("legacy", "harness"):
        raise ValueError(f"eval.backend must be legacy|harness, got {cfg.eval.backend!r}")
    if cfg.eval.backend == "harness":
        # Harness benchmarks load by registry name; questions/image_root are
        # legacy-only fields.
        for b in cfg.eval.benchmarks:
            if b.questions or b.image_root:
                raise ValueError(
                    f"eval.benchmarks[{b.name}]: questions/image_root are "
                    "unused with backend=harness (the harness registry loads "
                    "by name) — drop them"
                )
    _LABEL_SOURCES = ("challenger", "solver_vote")
    if cfg.collection.label_source not in _LABEL_SOURCES:
        raise ValueError(
            f"collection.label_source must be {'|'.join(_LABEL_SOURCES)}, "
            f"got {cfg.collection.label_source!r}"
        )
    _FILTER_KINDS = ("pass_band", "margin")
    if cfg.collection.filter_kind not in _FILTER_KINDS:
        raise ValueError(
            f"collection.filter_kind must be {'|'.join(_FILTER_KINDS)}, "
            f"got {cfg.collection.filter_kind!r}"
        )
    if cfg.collection.filter_kind == "margin":
        if cfg.challenger.reward_solver_primary_mode == "direct":
            raise ValueError(
                "collection.filter_kind=margin needs a non-direct primary mode "
                "to contrast against direct (challenger.reward_solver_primary_mode "
                "is 'direct')"
            )
        for name in ("margin_delta", "margin_min_tool_pass"):
            v = getattr(cfg.collection, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"collection.{name} must be in [0, 1], got {v}")
    return cfg


def dump_resolved(cfg: Config) -> dict:
    """The fully-resolved config as a plain dict (for snapshots/manifests)."""
    return _asdict(cfg)


# --- worker config (orchestrator -> slime workers) ------------------------------
@dataclass
class WorkerConfig:
    """The slice of the run config a slime training worker needs.

    Serialized to JSON by the orchestrator and passed to the training
    entrypoint via ``--rz2-config <path>``; ``agents.dispatch`` reads it back
    to construct the model plugin, agent, and reward inside the worker.
    """

    model: str                       # policy model plugin (name or dotted path)
    agent: PluginSpec
    reward: PluginSpec
    # Served-Solver connection for solver_scored rewards (empty when unused).
    served_solver_api_url: str = ""
    served_solver_model: str = ""    # served Solver's model plugin
    served_solver_sampling: SamplingConfig = field(default_factory=SamplingConfig)
    # Which Solver modes the reward runs (solver_scored): tool | direct | code | both.
    reward_solver_mode: str = "both"
    reward_solver_primary_mode: str = "tool"

    def to_json(self) -> str:
        return json.dumps(_asdict(self))

    @classmethod
    def from_json(cls, payload: str) -> "WorkerConfig":
        d = json.loads(payload)
        return cls(
            model=d["model"],
            agent=_coerce(PluginSpec, d["agent"], "worker.agent"),
            reward=_coerce(PluginSpec, d["reward"], "worker.reward"),
            served_solver_api_url=d.get("served_solver_api_url", ""),
            served_solver_model=d.get("served_solver_model", ""),
            served_solver_sampling=_coerce(
                SamplingConfig, d.get("served_solver_sampling"), "worker.served_solver_sampling",
            ),
            reward_solver_mode=d.get("reward_solver_mode", "both"),
            reward_solver_primary_mode=d.get("reward_solver_primary_mode", "tool"),
        )

    @classmethod
    def load(cls, path: str | Path) -> "WorkerConfig":
        return cls.from_json(Path(path).read_text())

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())
        return path


__all__ = [
    "Config",
    "RunConfig",
    "ModelsConfig",
    "ModelSideConfig",
    "DataConfig",
    "TrainingConfig",
    "PluginSpec",
    "SamplingConfig",
    "ChallengerConfig",
    "SolverConfig",
    "CollectionConfig",
    "EvalBenchmark",
    "EvalConfig",
    "ResourcesConfig",
    "WorkerConfig",
    "load_config",
    "dump_resolved",
]
