"""Model plugin registry: built-ins + resolution helpers."""

from __future__ import annotations

from examples.marvo.models.base import (
    MODELS,
    ModelPlugin,
    detect_model,
    get_model,
    register_model,
)

# Import the built-ins so they self-register.
from examples.marvo.models.qwen2_5_vl import QWEN2_5_VL
from examples.marvo.models.qwen3_vl import QWEN3_VL

__all__ = [
    "ModelPlugin",
    "MODELS",
    "register_model",
    "get_model",
    "detect_model",
    "QWEN3_VL",
    "QWEN2_5_VL",
]
