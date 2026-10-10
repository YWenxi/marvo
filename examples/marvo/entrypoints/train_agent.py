"""Generic slime training entrypoint for any v2 agent/reward/model wiring.

Replaces v1's per-phase entrypoints (``train_challenger.py`` /
``train_solver.py``): the orchestrator passes ``--rz2-config <WorkerConfig
JSON>`` plus the agent-appropriate slime flags, and ``agents.dispatch``
constructs whatever plugins the config names. Launch via Ray, e.g.::

    ray job submit ... -- python3 examples/marvo/entrypoints/train_agent.py \
        --rz2-config $CKPT_ROOT/state/worker_challenger_round_1.json \
        --custom-generate-function-path examples.marvo.agents.dispatch.generate \
        --custom-rm-path examples.marvo.agents.dispatch.custom_rm \
        ... (all the regular slime flags) ...
"""

from __future__ import annotations

import argparse

from slime.utils.arguments import parse_args

from train import train


def add_custom_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    grp = parser.add_argument_group("rz2")
    grp.add_argument(
        "--rz2-config",
        type=str,
        default=None,
        help="Path to the WorkerConfig JSON written by the v2 orchestrator. "
        "Names the model plugin, agent, and reward (registered names or "
        "dotted paths) that agents.dispatch constructs in this worker.",
    )
    grp.add_argument(
        "--model-plugin",
        type=str,
        default=None,
        help="Optional explicit policy model-plugin name for plain "
        "user-defined generate functions (engine.resolve_policy_model). "
        "Default: auto-detect from --hf-checkpoint config.json model_type.",
    )
    return parser


if __name__ == "__main__":
    args = parse_args(add_custom_arguments=add_custom_arguments)
    train(args)
