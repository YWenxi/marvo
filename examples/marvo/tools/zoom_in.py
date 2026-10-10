"""The built-in ``image_zoom_in_tool``: crop a bbox region and feed it back.

Ported from the zoom paths of ``examples/visual_rzero`` (in-rollout crop in
``challenger_rl/rollout.py``, HTTP crop in ``challenger_rl/solver_client.py``).
All geometry is delegated to the policy's ``ModelPlugin`` via
``models.geometry``, so the same tool serves every model.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from PIL import Image

from examples.marvo.models import geometry
from examples.marvo.models.base import ModelPlugin
from examples.marvo.tools import Observation, Tool, ToolContext, register_tool

logger = logging.getLogger(__name__)

TOOL_CALL_START = "<tool_call>"
TOOL_CALL_END = "</tool_call>"

_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", flags=re.DOTALL)
_BBOX_INLINE_RE = re.compile(r"\[\s*[-+0-9.,\s]+\]")


def safe_parse_tool_call(text: str) -> dict:
    """Parse a model-emitted tool-call payload more tolerantly than ``json.loads``.

    VLM tool templates sometimes emit trailing commas, single quotes, or stray
    newlines inside the JSON arguments; replicate v1's json/eval fallback with
    an empty namespace.
    """
    try:
        return json.loads(text)
    except Exception:
        return eval(text, {"__builtins__": {}}, {})  # noqa: S307


@register_tool
class ZoomInTool(Tool):
    """``image_zoom_in_tool``: crop ``bbox_2d`` from the original image."""

    name = "image_zoom_in_tool"
    # No model-neutral default spec: both built-in models carry their own
    # verbatim spec in ModelPlugin.tool_specs.
    default_spec = ""

    def parse_calls(self, text: str) -> list[dict]:
        """Every well-formed ``<tool_call>``'s arguments, in order (parallel calls)."""
        calls: list[dict] = []
        for match in _TOOL_CALL_RE.finditer(text):
            try:
                call = json.loads(match.group(1).strip())
                bbox = call["arguments"]["bbox_2d"]
            except Exception as e:
                logger.warning("zoom_in: malformed tool_call (%s); skipping", e)
                continue
            if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
                logger.warning("zoom_in: bbox_2d malformed %r; skipping", bbox)
                continue
            calls.append(call["arguments"])
        return calls

    def execute(self, arguments: dict, ctx: ToolContext) -> Observation:
        """Crop the region from the episode's original image (in-rollout path).

        Raises on a degenerate bbox; the engine skips failed calls rather than
        dropping the whole turn.
        """
        if ctx.image is None:
            raise ValueError("zoom_in: no episode image in the tool context")
        crop, abs_bbox = geometry.crop_for_zoom_in_tool(
            ctx.image, arguments["bbox_2d"], ctx.model,
        )
        return Observation(
            blocks=[
                {"type": "text", "text": "<tool_response>"},
                {"type": "image", "image": crop},
                {"type": "text", "text": "</tool_response>"},
            ],
            images=[crop],
        )

    def render_blocks(self, obs: Observation) -> list[dict]:
        return obs.blocks

    # --- HTTP-client path (reward Solver / collection / eval) ------------------
    def crop_b64(
        self, pil_img: Image.Image, bbox: list[float], model: ModelPlugin,
    ) -> str:
        """Crop + smart-resize + JPEG base64 for a model-emitted bbox (HTTP path)."""
        img_w, img_h = pil_img.size
        bbox_abs = geometry.tool_bbox_to_abs(bbox, img_w, img_h, model)
        return geometry.make_crop_b64(pil_img, bbox_abs, img_w, img_h, model)

    def parse_first_call_lenient(self, text: str) -> dict | None:
        """The first ``<tool_call>``'s full payload (tolerant parse; HTTP path)."""
        if TOOL_CALL_START not in text:
            return None
        raw = text.split(TOOL_CALL_START, 1)[1].split(TOOL_CALL_END, 1)[0].strip()
        return safe_parse_tool_call(raw)


__all__ = [
    "ZoomInTool",
    "TOOL_CALL_START",
    "TOOL_CALL_END",
    "safe_parse_tool_call",
]
