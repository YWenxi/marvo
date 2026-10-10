"""Custom rollout-metrics logger for the Challenger-RL backbone.

Wired via ``--custom-rollout-log-function-path
examples.visual_rzero.exps.challenger_rl.metrics.log_rollout_metrics``.

slime calls this at the top of ``_log_rollout_data`` (slime/ray/rollout.py).
Returning ``False`` means "I logged my extras; carry on with the default
``rollout/*`` + ``perf/*`` metrics too" -- so this is purely additive and the
built-in diagnostics (response_len, zero_std, repetition_frac, ...) still fire.

It aggregates the per-sample diagnostics stashed in ``sample.metadata["rl_metrics"]``:
    - reward.py   -> parse_failed, solver_<mode>_acc, solver_<mode>_num_turns, solver_acc
    - rollout.py  -> challenger_num_turns  (tool challengers only)
into wandb/tensorboard scalars under the ``rollout/`` prefix. Each key is
averaged only over the samples that actually carry it, so per-mode keys
(solver_tool_*, solver_direct_*) appear only for the mode(s) the active reward
type ran, and challenger_num_turns appears only for the multi-turn variants.
"""

from __future__ import annotations

import logging

from slime.utils import logging_utils
from slime.utils.metric_utils import compute_rollout_step
from slime.utils.types import Sample

logger = logging.getLogger(__name__)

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
    # Collect every per-sample value under its key; average per key over only
    # the samples that carry it (per-mode keys are absent on parse failures and
    # on modes the reward type didn't run).
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for sample in _flatten(samples):
        per_sample = (sample.metadata or {}).get("rl_metrics") or {}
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
        logger.info(f"challenger_rl metrics {rollout_id}: {log_dict}")
        logging_utils.log(args, log_dict, step_key="rollout/step")

    # False -> let slime emit its default rollout/* and perf/* metrics as well.
    return False


__all__ = ["log_rollout_metrics"]
