"""The model-plugin interface: everything model-specific in one frozen record.

A ``ModelPlugin`` consolidates what actually differs between VLMs in this
pipeline:

  * **detection** — which HF ``config.json`` ``model_type`` values map to this
    plugin (``hf_model_types``);
  * **geometry** — smart-resize factor / pixel bounds, the bbox coordinate
    convention the model grounds in (relative 0-1000 vs absolute pixels), and
    whether zoom bboxes are clamped before cropping;
  * **prompts** — verbatim prompt literals (``prompts``) and per-model tool
    spec renderings (``tool_specs``);
  * **serving** — default sglang server flags (``default_serve``), overridable
    per run from the training config.

To support a new model: create one of these (subclass-free — it's a dataclass),
register it under a name (``models.register_model``) or reference it by dotted
path from the training config, and pin its prompts/geometry with tests like
``tests/test_prompts_pinned.py`` does for the built-ins.

PROMPT-DRIFT WARNING: prompt strings must be verbatim literals. Do NOT assemble
them programmatically — a previous refactor did, the reconstructed strings
drifted from the original token sequence, and eval scores moved.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from examples.marvo.registry import register, resolve

# Named prompt keys the built-in agents/tools look up. Plugins for new models
# should provide at least these (or the agents they use must not need them).
PROMPT_SOLVER_SYSTEM_TOOL = "solver_system_tool"
PROMPT_CHALLENGER_ZOOM_SYSTEM = "challenger_zoom_system"
PROMPT_CHALLENGER_ZOOM_FREE_SYSTEM = "challenger_zoom_free_system"
PROMPT_CHALLENGER_ZOOM_FREE_USER = "challenger_zoom_free_user"
PROMPT_CHALLENGER_PROPOSAL_HINT_HEADER = "challenger_proposal_hint_header"
# code_interpreter regime (tools/code_interpreter.py). The finalize nudge is
# OPTIONAL (read via ``prompts.get``): omit it for models that commit
# unprompted, exactly like ``challenger_finalize_nudge``.
PROMPT_SOLVER_SYSTEM_CODE = "solver_system_code"
PROMPT_CHALLENGER_CODE_SYSTEM = "challenger_code_system"
PROMPT_CHALLENGER_CODE_USER = "challenger_code_user"
PROMPT_CHALLENGER_CODE_FINALIZE_NUDGE = "challenger_code_finalize_nudge"
# pyvision regime (tools/pyvision_code.py): the reference PyVision-RL solver
# regime — single user message (NO system prompt), image wrapped in
# <image_clue_0> tags, <code> blocks, <interpreter> feedback, boxed answer.
# The user template carries {query}/{width}/{height} format placeholders;
# the grounding hint is the training-free grid-display scaffold appended to
# it (both pinned byte-for-byte against references/pyvison-rl and the
# experimental harness by tests/test_pyvision_prompts_pinned.py).
PROMPT_SOLVER_USER_PYVISION = "solver_user_pyvision"
PROMPT_PYVISION_GROUNDING_HINT = "pyvision_grounding_hint"
# pyvision CHALLENGER regime (agents/mcq_challenger.py variant
# tool_pyvision_free): the same wire format (single user message, no system,
# <image_clue_0>-wrapped image, {width}/{height} template placeholders) with
# the MCQ-authoring task and the fenced-json finalize contract in place of
# the solver's boxed answer. The finalize nudge drives the COLLECTION-time
# force-commit (collect._challenge_pyvision) when the loop stops without a
# commit; training lets the reward price uncommitted episodes instead.
PROMPT_CHALLENGER_USER_PYVISION = "challenger_user_pyvision"
PROMPT_CHALLENGER_PYVISION_GROUNDING_HINT = "challenger_pyvision_grounding_hint"
PROMPT_CHALLENGER_PYVISION_FINALIZE_NUDGE = "challenger_pyvision_finalize_nudge"


@dataclass(frozen=True)
class ModelPlugin:
    """Everything the pipeline needs to know about one VLM family."""

    name: str
    # HF config.json "model_type" values that map to this plugin (the first is
    # canonical). Detection NEVER sniffs paths — only config.json.
    hf_model_types: tuple[str, ...] = ()

    # Geometry / vision preprocessing.
    image_factor: int = 28           # smart-resize tile size
    min_pixels: int = 4 * 28 * 28    # base-image smart-resize floor
    max_pixels: int = 16384 * 28 * 28  # base-image smart-resize ceiling
    crop_min_pixels: int = 4 * 28 * 28  # zoom-crop smart-resize floor
    bbox_is_relative: bool = False   # True: tool bbox_2d is 0-1000 relative
    clamp_zoom_bbox: bool = False    # True: clamp + expand before cropping

    # tool name -> verbatim spec JSON as this model was trained to emit it
    # (e.g. Qwen3-VL's zoom spec has "arguments"/img_idx; Qwen2.5-VL's has
    # "parameters"). Missing tool -> the tool's own default spec is used.
    tool_specs: Mapping[str, str] = field(default_factory=dict)

    # Named verbatim prompt literals (see PROMPT_* keys above).
    prompts: Mapping[str, str] = field(default_factory=dict)

    # Replaces the standard reminder on the last allowed challenger tool turn;
    # None => never nudge (keeps transcripts unchanged).
    challenger_finalize_nudge: str | None = None

    # Default sglang server flags for serving this model (mem-fraction-static,
    # max-running-requests, ...); the training config can override per run.
    default_serve: Mapping[str, Any] = field(default_factory=dict)

    def prompt(self, key: str) -> str:
        try:
            return self.prompts[key]
        except KeyError:
            raise KeyError(
                f"Model plugin {self.name!r} has no prompt {key!r}; "
                f"available: {sorted(self.prompts)}"
            ) from None

    def tool_spec(self, tool_name: str, default: str = "") -> str:
        return self.tool_specs.get(tool_name, default)


MODELS: dict[str, ModelPlugin] = {}
_MODEL_TYPE_INDEX: dict[str, ModelPlugin] = {}


def register_model(plugin: ModelPlugin, name: str | None = None) -> ModelPlugin:
    """Register ``plugin`` under ``name`` (default: ``plugin.name``)."""
    key = (name or plugin.name).strip().lower().replace("-", "_").replace(".", "_")
    register(MODELS, key, plugin)
    for mt in plugin.hf_model_types:
        if mt in _MODEL_TYPE_INDEX and _MODEL_TYPE_INDEX[mt] is not plugin:
            raise ValueError(
                f"model_type {mt!r} already claimed by {_MODEL_TYPE_INDEX[mt].name!r}"
            )
        _MODEL_TYPE_INDEX[mt] = plugin
    return plugin


def get_model(ref: str | ModelPlugin) -> ModelPlugin:
    """Resolve a model plugin by registered name (dash/dot aliases ok) or dotted path."""
    if isinstance(ref, ModelPlugin):
        return ref
    key = str(ref).strip().lower().replace("-", "_").replace(".", "_")
    if key in MODELS:
        return MODELS[key]
    resolved = resolve(ref, MODELS, "model plugin")
    if not isinstance(resolved, ModelPlugin):
        raise TypeError(
            f"{ref!r} resolved to {type(resolved).__name__}, not a ModelPlugin"
        )
    return resolved


def detect_model(hf_dir: str | Path) -> ModelPlugin:
    """Detect the model plugin from an HF checkpoint dir's config.json model_type.

    This is the reliable detection path: per-round exported checkpoints carry
    no model identity in their *path*, but export copies config.json from the
    origin HF, so model_type is always right. Never sniff the path string.
    """
    config_path = Path(hf_dir) / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Cannot detect model plugin: {config_path} does not exist"
        )
    model_type = json.loads(config_path.read_text()).get("model_type", "")
    plugin = _MODEL_TYPE_INDEX.get(model_type)
    if plugin is None:
        raise KeyError(
            f"Unknown model_type {model_type!r} in {config_path}; "
            f"known: {sorted(_MODEL_TYPE_INDEX)}. Register a ModelPlugin with "
            f"hf_model_types containing {model_type!r} to support this model."
        )
    return plugin


__all__ = [
    "ModelPlugin",
    "MODELS",
    "register_model",
    "get_model",
    "detect_model",
    "PROMPT_SOLVER_SYSTEM_TOOL",
    "PROMPT_CHALLENGER_ZOOM_SYSTEM",
    "PROMPT_CHALLENGER_ZOOM_FREE_SYSTEM",
    "PROMPT_CHALLENGER_ZOOM_FREE_USER",
    "PROMPT_CHALLENGER_PROPOSAL_HINT_HEADER",
    "PROMPT_SOLVER_SYSTEM_CODE",
    "PROMPT_CHALLENGER_CODE_SYSTEM",
    "PROMPT_CHALLENGER_CODE_USER",
    "PROMPT_CHALLENGER_CODE_FINALIZE_NUDGE",
    "PROMPT_SOLVER_USER_PYVISION",
    "PROMPT_PYVISION_GROUNDING_HINT",
    "PROMPT_CHALLENGER_USER_PYVISION",
    "PROMPT_CHALLENGER_PYVISION_GROUNDING_HINT",
    "PROMPT_CHALLENGER_PYVISION_FINALIZE_NUDGE",
]
