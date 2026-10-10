"""The tool-plugin interface and registry.

A ``Tool`` is everything the rollout engine and the HTTP clients need to run
one kind of tool call, independent of any model:

  * ``default_spec`` — the canonical JSON spec baked into prompts (a
    ``ModelPlugin`` may carry a model-flavored override in ``tool_specs``);
  * ``parse_calls(text)`` — pull this tool's calls out of a model generation;
  * ``execute(arguments, ctx)`` — run one call against the rollout-time
    context (e.g. crop the original image) and return an ``Observation``;
  * ``render_blocks(obs)`` — render the observation as chat-content blocks
    for the next user turn.

To support a new tool: subclass ``Tool``, register it (or reference it by
dotted path from an agent's params), and give the agents that should use it a
``tools: [your_tool]`` wiring. Built-ins: ``image_zoom_in_tool`` (region crop)
and ``code_interpreter`` (sandboxed persistent Python, ported from
``references/pyvison-rl/safe_persis_shared_vis_python_exe.py``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from PIL import Image

from examples.marvo.models.base import ModelPlugin
from examples.marvo.registry import register, resolve


@dataclass
class ToolContext:
    """What a tool can see at rollout time."""

    model: ModelPlugin          # the POLICY's model plugin (bbox convention, crops)
    image: Image.Image | None = None  # the episode's original full image
    # Identifies the episode (one rollout sample = one episode). Stateless
    # tools ignore it; stateful tools (e.g. code_interpreter's persistent
    # Python namespace) key per-episode resources on it and release them in
    # ``close``.
    episode_key: str = ""


@dataclass
class Observation:
    """One executed tool call's result. ``blocks`` are chat-content parts."""

    blocks: list[dict[str, Any]]
    # Images produced by this call (PIL), in block order — the rollout engine
    # feeds them to the processor; HTTP clients encode them instead.
    images: list[Image.Image]


class Tool(ABC):
    name: str = ""
    default_spec: str = ""

    def spec_for(self, model: ModelPlugin) -> str:
        """The spec text to bake into prompts for ``model`` (model override wins)."""
        return model.tool_spec(self.name, self.default_spec)

    @abstractmethod
    def parse_calls(self, text: str) -> list[dict]:
        """Extract this tool's argument dicts from a model generation.

        An empty list means "no usable call" — the engine treats the turn as
        terminal. Malformed individual calls are skipped, not fatal.
        """

    @abstractmethod
    def execute(self, arguments: dict, ctx: ToolContext) -> Observation:
        """Run one call. Raise on a degenerate request; the engine skips it."""

    @abstractmethod
    def render_blocks(self, obs: Observation) -> list[dict]:
        """Render the observation as the chat-content blocks of a user turn."""

    def close(self, ctx: ToolContext) -> None:
        """Release per-episode resources at episode end (engine calls this in a
        ``finally``). Stateless tools inherit the no-op. Implementations must
        never raise — the engine guards anyway, but a raising close could mask
        the episode's real outcome."""


TOOLS: dict[str, type[Tool]] = {}


def register_tool(cls: type[Tool], name: str | None = None) -> type[Tool]:
    return register(TOOLS, name or cls.name, cls)


def get_tool(ref: str | Tool | type[Tool], **params) -> Tool:
    """Resolve a tool by registered name, dotted path, instance, or class."""
    if isinstance(ref, Tool):
        return ref
    if isinstance(ref, type) and issubclass(ref, Tool):
        return ref(**params)
    cls = resolve(ref, TOOLS, "tool")
    if isinstance(cls, Tool):
        return cls
    return cls(**params)


# Import built-ins so they self-register.
from examples.marvo.tools.zoom_in import ZoomInTool  # noqa: E402
from examples.marvo.tools.code_interpreter import CodeInterpreterTool  # noqa: E402
from examples.marvo.tools.pyvision_code import PyvisionCodeTool  # noqa: E402

__all__ = [
    "Tool",
    "ToolContext",
    "Observation",
    "TOOLS",
    "register_tool",
    "get_tool",
    "ZoomInTool",
    "CodeInterpreterTool",
    "PyvisionCodeTool",
]
