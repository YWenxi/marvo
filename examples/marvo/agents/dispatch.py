"""Slime-facing dispatch: one wiring point for every agent/reward/plugin combo.

The training entrypoint (``entrypoints/train_agent.py``) is launched with
``--rz2-config <path>`` pointing at a JSON ``WorkerConfig`` written by the
orchestrator, and the standard slime flags:

    --custom-generate-function-path examples.marvo.agents.dispatch.generate
    --custom-rm-path examples.marvo.agents.dispatch.custom_rm
    --custom-rollout-log-function-path examples.marvo.agents.dispatch.log_rollout_metrics

The functions below load that config once per worker, construct the wired
model plugin + agent + reward (registered names or dotted paths — user-defined
plugins need nothing else), and delegate.
"""

from __future__ import annotations

import logging
from typing import Any

from slime.utils import logging_utils
from slime.utils.metric_utils import compute_rollout_step
from slime.utils.types import Sample

from examples.marvo.agents import Agent, get_agent
from examples.marvo.config import WorkerConfig
from examples.marvo.models import get_model
from examples.marvo.models.base import ModelPlugin
from examples.marvo.rewards import Reward, RewardContext, get_reward

logger = logging.getLogger(__name__)

_LOADED: dict[str, tuple[WorkerConfig, ModelPlugin, Agent, Reward]] = {}


def load_worker(args: Any) -> tuple[WorkerConfig, ModelPlugin, Agent, Reward]:
    """Load + construct the wired plugins for this worker (cached per config)."""
    path = getattr(args, "rz2_config", None)
    if not path:
        raise RuntimeError(
            "rz2 dispatch requires --rz2-config <WorkerConfig JSON path> "
            "(written by the v2 orchestrator)"
        )
    if path not in _LOADED:
        worker = WorkerConfig.load(path)
        model = get_model(worker.model)
        agent = get_agent(worker.agent.name, model, **worker.agent.params)
        reward = get_reward(worker.reward.name, **worker.reward.params)
        _LOADED[path] = (worker, model, agent, reward)
        logger.info(
            "rz2 dispatch: model=%s agent=%s reward=%s (config=%s)",
            model.name, agent.name, reward.name, path,
        )
    return _LOADED[path]


async def generate(args: Any, sample: Sample, sampling_params) -> Sample:
    """slime custom-generate-function: delegate to the configured agent."""
    _worker, _model, agent, _reward = load_worker(args)
    return await agent.generate(args, sample, sampling_params)


async def custom_rm(args: Any, sample: Sample) -> float:
    """slime custom-rm: delegate to the configured reward."""
    worker, model, _agent, reward = load_worker(args)
    ctx = RewardContext(args=args, worker=worker, model=model)
    return float(await reward(ctx, sample))


# --- rollout-metrics logger (port of v1's challenger_rl/metrics.py) -------------
# metadata key -> logged metric name (anything not listed is logged verbatim).
_RENAME = {"parse_failed": "parse_fail_frac"}


def _flatten(samples) -> list[Sample]:
    flat: list[Sample] = []
    for s in samples:
        if isinstance(s, (list, tuple)):
            flat.extend(s)
        else:
            flat.append(s)
    return flat


def log_rollout_metrics(rollout_id, args, samples, rollout_extra_metrics, rollout_time) -> bool:
    """Aggregate per-sample ``metadata["rl_metrics"]`` into wandb scalars.

    Also aggregates the solver agent's top-level metadata counters
    (``solver_num_turns`` / ``solver_num_tool_calls`` — written by mcq_solver
    for the gold_answer tool_bonus) so the turn-count curve is visible during
    SOLVER training too; the challenger path only ever writes ``rl_metrics``,
    so there is no double counting.

    Returning ``False`` means slime also emits its default ``rollout/*`` +
    ``perf/*`` metrics — this is purely additive.
    """
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for sample in _flatten(samples):
        metadata = sample.metadata or {}
        per_sample = dict(metadata.get("rl_metrics") or {})
        for key in ("solver_num_turns", "solver_num_tool_calls"):
            if key in metadata and metadata[key] is not None:
                per_sample.setdefault(key, metadata[key])
        for key, val in per_sample.items():
            if val is None:
                continue
            sums[key] = sums.get(key, 0.0) + float(val)
            counts[key] = counts.get(key, 0) + 1

    log_dict = {
        f"rollout/{_RENAME.get(key, key)}": sums[key] / counts[key]
        for key in sums
    }
    if log_dict:
        log_dict["rollout/step"] = compute_rollout_step(args, rollout_id)
        logger.info(f"rz2 metrics {rollout_id}: {log_dict}")
        logging_utils.log(args, log_dict, step_key="rollout/step")

    return False


__all__ = ["generate", "custom_rm", "log_rollout_metrics", "load_worker"]
