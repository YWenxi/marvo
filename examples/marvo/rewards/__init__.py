"""The reward interface and registry.

A reward scores one finished episode. Two built-ins:

  * ``solver_scored`` — the Challenger reward: parse the MCQ, fan out solves
    to the served Solver, combine pass-rates into the configured margin/acc/
    uncertainty formula;
  * ``gold_answer`` — the Solver reward: 0/1 against the gold letter with a
    format penalty for uncommitted answers.

User-defined rewards: subclass ``Reward`` (gets the full ``RewardContext``:
worker config, policy model plugin) or supply a plain slime-style function
``async def my_rm(args, sample) -> float`` by dotted path.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from slime.utils.types import Sample

from examples.marvo.config import WorkerConfig
from examples.marvo.models.base import ModelPlugin
from examples.marvo.registry import register, resolve


@dataclass
class RewardContext:
    args: Any                 # slime args (rollout config; logging compat)
    worker: WorkerConfig      # the serialized per-phase worker config
    model: ModelPlugin        # the POLICY's model plugin


class Reward(ABC):
    name: str = ""

    def __init__(self, **params: Any) -> None:
        self.params = params

    @abstractmethod
    async def __call__(self, ctx: RewardContext, sample: Sample) -> float:
        ...


class FunctionReward(Reward):
    """Wraps a plain slime-style ``custom_rm(args, sample)`` function."""

    def __init__(self, fn, **params: Any) -> None:
        super().__init__(**params)
        self._fn = fn
        self.name = getattr(fn, "__name__", "function_reward")

    async def __call__(self, ctx: RewardContext, sample: Sample) -> float:
        return float(await self._fn(ctx.args, sample))


REWARDS: dict[str, type[Reward]] = {}


def register_reward(cls: type[Reward], name: str | None = None) -> type[Reward]:
    return register(REWARDS, name or cls.name, cls)


def get_reward(ref: str | Reward, **params: Any) -> Reward:
    """Resolve a reward by registered name, dotted path, or instance."""
    if isinstance(ref, Reward):
        return ref
    obj = resolve(ref, REWARDS, "reward")
    if isinstance(obj, Reward):
        return obj
    if isinstance(obj, type) and issubclass(obj, Reward):
        return obj(**params)
    if callable(obj):
        return FunctionReward(obj, **params)
    raise TypeError(f"{ref!r} resolved to {type(obj).__name__}, not a Reward or callable")


# Import built-ins so they self-register.
from examples.marvo.rewards.gold_answer import GoldAnswerReward  # noqa: E402
from examples.marvo.rewards.solver_scored import SolverScoredReward  # noqa: E402

__all__ = [
    "Reward",
    "RewardContext",
    "FunctionReward",
    "REWARDS",
    "register_reward",
    "get_reward",
    "GoldAnswerReward",
    "SolverScoredReward",
]
