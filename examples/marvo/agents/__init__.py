"""The agent (rollout-behavior) interface and registry.

An ``Agent`` is a rollout behavior, decoupled from any particular model:

  * ``build_messages(proposals)`` — the initial chat baked into training
    parquets by data prep;
  * ``generate(args, sample, sampling_params)`` — the on-policy episode,
    wired into slime via ``agents.dispatch.generate``;
  * ``needs_proposals`` / ``subsample_proposals`` — whether data prep must run
    the proposal pipeline and subsample per row.

To support a new rollout behavior you have two options:

  1. Write an ``Agent`` subclass (full control: prompt building + episode
     hooks + per-mode dispatch) and register it or reference it by dotted path.
  2. Write a plain slime-style generate function
     ``async def my_generate(args, sample, sampling_params) -> Sample`` and
     point the config's agent slot at its dotted path — it is wrapped
     automatically (prompt building is then your own data prep's job).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterable

from slime.utils.types import Sample

from examples.marvo.models.base import ModelPlugin
from examples.marvo.registry import register, resolve

BBox = tuple[int, int, int, int]


class Agent(ABC):
    name: str = ""

    def __init__(self, model: ModelPlugin, **params: Any) -> None:
        self.model = model
        self.params = params

    # --- data prep -------------------------------------------------------------
    @property
    def needs_proposals(self) -> bool:
        """Whether data prep must run the proposer/filter for this agent."""
        return False

    @property
    def subsample_proposals(self) -> bool:
        """Whether data prep subsamples the proposal set per row (sample_k)."""
        return False

    @abstractmethod
    def build_messages(self, proposals: Iterable[BBox] | None = None,
                       image_size: tuple[int, int] | None = None) -> list[dict]:
        """Return the chat list (system + user) for one training example.

        The user content embeds an ``<image>`` placeholder so slime's data
        loader can substitute the real image at load time. ``image_size``
        (pixel w/h of the loaded, edge-capped image) is for prompt regimes
        whose template carries the image resolution (pyvision); agents that
        don't need it ignore it.
        """

    # --- on-policy rollout -------------------------------------------------------
    @abstractmethod
    async def generate(self, args: Any, sample: Sample, sampling_params) -> Sample:
        """The slime custom-generate function for this behavior."""


class FunctionAgent(Agent):
    """Wraps a user-supplied slime-style generate function as an agent."""

    def __init__(self, fn, model: ModelPlugin, **params: Any) -> None:
        super().__init__(model, **params)
        self._fn = fn
        self.name = getattr(fn, "__name__", "function_agent")

    def build_messages(self, proposals: Iterable[BBox] | None = None,
                       image_size: tuple[int, int] | None = None) -> list[dict]:
        raise NotImplementedError(
            f"{self.name} is a plain generate function; build the training "
            f"parquet's messages with your own data prep."
        )

    async def generate(self, args: Any, sample: Sample, sampling_params) -> Sample:
        return await self._fn(args, sample, sampling_params)


AGENTS: dict[str, type[Agent]] = {}


def register_agent(cls: type[Agent], name: str | None = None) -> type[Agent]:
    return register(AGENTS, name or cls.name, cls)


def get_agent(ref: str | Agent, model: ModelPlugin, **params: Any) -> Agent:
    """Resolve an agent by registered name, dotted path, or instance.

    Dotted paths may point at an ``Agent`` subclass or at a plain async
    generate function (wrapped in ``FunctionAgent``).
    """
    if isinstance(ref, Agent):
        return ref
    obj = resolve(ref, AGENTS, "agent")
    if isinstance(obj, Agent):
        return obj
    if isinstance(obj, type) and issubclass(obj, Agent):
        return obj(model=model, **params)
    if callable(obj):
        return FunctionAgent(obj, model=model, **params)
    raise TypeError(f"{ref!r} resolved to {type(obj).__name__}, not an Agent or callable")


# Import built-ins so they self-register.
from examples.marvo.agents.mcq_challenger import McqChallengerAgent  # noqa: E402
from examples.marvo.agents.mcq_solver import McqSolverAgent  # noqa: E402

__all__ = [
    "Agent",
    "FunctionAgent",
    "AGENTS",
    "register_agent",
    "get_agent",
    "McqChallengerAgent",
    "McqSolverAgent",
    "BBox",
]
