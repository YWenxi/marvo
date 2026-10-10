"""Async (one-step-pipelined) variant of train_agent.py for timing tests.

Identical wiring, but drives slime's ``train_async.train``: while the trainer
consumes rollout N's data, the rollout engine already generates N+1. REQUIRES
disaggregated GPUs (train_async asserts ``not args.colocate``) — the engine
stays resident on its own GPUs and generates during training.

Used by scripts/test_async_solver.py to measure per-step time for the solver
phase without the colocate offload cycle.
"""

from __future__ import annotations

from slime.utils.arguments import parse_args

from train_async import train

from examples.marvo.entrypoints.train_agent import add_custom_arguments


if __name__ == "__main__":
    args = parse_args(add_custom_arguments=add_custom_arguments)
    train(args)
