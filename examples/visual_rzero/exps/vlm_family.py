"""VLM model-family abstraction for the Visual R-Zero training pipeline.

The pipeline was originally hardcoded to Qwen3-VL; this module makes the
family a parameter so the Challenger and Solver can be different families
(e.g. Challenger=Qwen3-VL, Solver=Qwen2.5-VL). It consolidates the two
things that actually differ between families:

  * geometry: the bbox coordinate convention the model grounds in
    (Qwen3-VL: relative 0-1000; Qwen2.5-VL: absolute pixels), the
    smart-resize factor (32 vs 28), the crop pixel floor, and whether
    zoom bboxes are clamped/expanded before cropping;
  * prompts: the solver/challenger system prompts embedding the
    ``image_zoom_in_tool`` schema (Qwen3-VL's schema has ``img_idx``;
    Qwen2.5-VL's does not) and the coordinate wording in prompt text.

Family behavior mirrors the standalone eval scripts, which are the
references and must stay untouched:

  * Qwen3-VL   -> eval/vstar/eval_vstar_think_with_images_qwen3_vl.py
  * Qwen2.5-VL -> eval/vstar/eval_vstar_think_with_images_qwen2_5_vl.py

PROMPT-DRIFT WARNING: per-family prompt strings must be verbatim literals.
Do NOT assemble them programmatically (f-strings gluing schema fragments,
joins, conditionals) -- a previous refactor did, the reconstructed strings
drifted from the original token sequence, and Qwen3-VL eval scores moved.
The Qwen3-VL challenger prompts are imported from their original
definitions (single source of truth); the solver prompts are duplicated
here (importing them from solver_client would be circular) and pinned
byte-for-byte by tests/test_vlm_family_strings.py. The Qwen3-VL geometry
here is pinned against the legacy implementations by
tests/test_vlm_family_geometry.py.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from math import ceil, floor
from pathlib import Path

from PIL import Image

# Qwen3-VL challenger prompts: import the original literals rather than
# copying them, so the qwen3_vl family cannot drift from the reference
# definitions. challenger_explore.challenger imports no exps modules, so
# this is cycle-free.
from examples.visual_rzero.exps.challenger_explore.challenger import (
    _ZOOM_IN_FREE_SYSTEM_PROMPT as _QWEN3_VL_CHALLENGER_ZOOM_FREE_SYSTEM_PROMPT,
    _ZOOM_IN_FREE_USER_TEXT as _QWEN3_VL_CHALLENGER_ZOOM_FREE_USER_TEXT,
    _ZOOM_IN_SYSTEM_PROMPT as _QWEN3_VL_CHALLENGER_ZOOM_SYSTEM_PROMPT,
    _ZOOM_IN_TOOL_SPEC as _QWEN3_VL_ZOOM_IN_TOOL_SPEC,
    _MCQ_TASK_INSTRUCTION,
    _ZOOM_IN_MCQ_SCHEMA_HINT,
)


# --- solver system prompts (verbatim per family) -------------------------------

# Byte-for-byte copy of INSTRUCTION_PROMPT_SYSTEM_TOOL in
# challenger_rl/solver_client.py (itself mirroring
# eval_vstar_think_with_images_qwen3_vl.py). Pinned by test.
_QWEN3_VL_SOLVER_SYSTEM_TOOL = """
Your role is that of a research assistant specializing in visual information. Answer
questions about images by looking at them closely and then using research tools. Please
follow this structured thinking process and show your work.

Start an iterative loop for each question:

- **First, look closely:** Begin with a detailed description of the image, paying attention to the user's question. List what you can tell just by looking, and what you'll need to look up.
- **Next, find information:** Use a tool to research the things you need to find out.
- **Then, review the findings:** Carefully analyze what the tool tells you and decide on your next action.

Continue this loop until your research is complete.

To finish, bring everything together in a clear, synthesized answer that fully responds to the user's question.

# Tools
You may call one or more functions to assist with the user query.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{ "type":"function", "function": {"name": "image_zoom_in_tool", "description": "Zoom in on a specific region of an image by cropping it based on a bounding box (bbox) and an optional object label", "arguments": {"type": "object", "properties": {"bbox_2d": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4, "description": "The bounding box of the region to zoom in, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner"}, "label": {"type": "string", "description": "The name or label of the object in the specified bounding box"}, "img_idx": {"type": "number", "description": "The index of the zoomed-in image (starting from 0)"}}, "required": ["bbox_2d", "label", "img_idx"] } } }
</tools>

For each function call, return a JSON object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
"""

# Byte-for-byte copy of ``instruction_prompt_system`` in
# eval/vstar/eval_vstar_think_with_images_qwen2_5_vl.py (the DeepEyes-style
# prompt Qwen2.5-VL was evaluated with). Pinned by test.
_QWEN2_5_VL_SOLVER_SYSTEM_TOOL = """You are a helpful assistant.

# Tools
You may call one or more functions to assist with the user query.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type":"function","function":{"name":"image_zoom_in_tool","description":"Zoom in on a specific region of an image by cropping it based on a bounding box (bbox) and an optional object label.","parameters":{"type":"object","properties":{"bbox_2d":{"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4,"description":"The bounding box of the region to zoom in, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner."},"label":{"type":"string","description":"The name or label of the object in the specified bounding box (optional)."}},"required":["bbox"]}}}
</tools>

# How to call a tool
Return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

**Example**:
<tool_call>
{"name": "image_zoom_in_tool", "arguments": {"bbox_2d": [10, 20, 100, 200], "label": "the apple on the desk"}}
</tool_call>"""


# --- challenger prompts: Qwen2.5-VL variants ------------------------------------
# Same authoring workflow as the Qwen3-VL challenger prompts (imported above),
# with two family substitutions: the <tools> block carries the Qwen2.5-VL tool
# schema (no img_idx), and coordinate wording says absolute pixels instead of
# the 0-1000 scale. Written as complete literals -- see the module docstring.

_QWEN2_5_VL_ZOOM_IN_TOOL_SPEC = (
    '{"type":"function","function":{"name":"image_zoom_in_tool","description":'
    '"Zoom in on a specific region of an image by cropping it based on a '
    'bounding box (bbox) and an optional object label.","parameters":{"type":'
    '"object","properties":{"bbox_2d":{"type":"array","items":{"type":"number"},'
    '"minItems":4,"maxItems":4,"description":"The bounding box of the region to '
    'zoom in, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner and '
    '(x2, y2) is the bottom-right corner."},"label":{"type":"string",'
    '"description":"The name or label of the object in the specified bounding '
    'box (optional)."}},"required":["bbox"]}}}'
)

_QWEN2_5_VL_CHALLENGER_ZOOM_SYSTEM_PROMPT = """You are an expert at writing visual reasoning multiple-choice questions.

Your job is to author **one** challenging multiple-choice question (four
options A-D) that requires fine-grained visual examination of the image to
answer correctly. The question must be answerable purely from the image,
and the gold answer must be unambiguous.

Workflow -- you MUST follow these steps in order:

1. **Inspect first.** Before writing anything, call **image_zoom_in_tool**
   to look closely at one or more interesting regions (small text, faces,
   objects in clutter, fine textures, etc.). You should make at least one
   tool call, and you may make several across multiple turns. Do NOT
   propose the final MCQ until you have actually inspected the image with
   the tool.
2. **Synthesize.** Once you have gathered enough detail from your
   inspections, decide on a question that hinges on what you observed in
   the zoomed-in views.
3. **Emit.** When -- and only when -- you are ready to finalize, stop
   calling tools and output a single fenced ```json ... ``` block with
   keys ``question`` / ``options`` (A-D) / ``answer`` (one letter). The
   JSON block is the signal that you are done; do not emit it earlier.

# Tools
You may call one or more functions to assist with your task.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type":"function","function":{"name":"image_zoom_in_tool","description":"Zoom in on a specific region of an image by cropping it based on a bounding box (bbox) and an optional object label.","parameters":{"type":"object","properties":{"bbox_2d":{"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4,"description":"The bounding box of the region to zoom in, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner."},"label":{"type":"string","description":"The name or label of the object in the specified bounding box (optional)."}},"required":["bbox"]}}}
</tools>

For each function call, return a JSON object with function name and arguments
within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
"""

_QWEN2_5_VL_CHALLENGER_ZOOM_FREE_SYSTEM_PROMPT = """You are an expert at writing visual reasoning multiple-choice questions.

Your job is to author **one** challenging multiple-choice question (four
options A-D) that requires fine-grained visual examination of the image to
answer correctly. The question must be answerable purely from the image,
and the gold answer must be unambiguous.

You will receive **only the image** -- no candidate regions, no hints. You
must explore the image yourself by repeatedly calling **image_zoom_in_tool**
on regions that look interesting (small text, faces, objects in clutter,
fine textures, partially occluded items, etc.) and decide what to ask based
on what you discover.

Workflow -- you MUST follow these steps in order:

1. **Explore.** Survey the full image, then call **image_zoom_in_tool** on
   at least one region you believe is worth a closer look. You may make
   several calls across multiple turns to inspect different parts of the
   image. Do NOT propose the final MCQ until you have actually inspected
   the image with the tool.
2. **Synthesize.** Once you have gathered enough detail from your
   inspections, decide on a question that hinges on something you observed
   in the zoomed-in views.
3. **Emit.** When -- and only when -- you are ready to finalize, stop
   calling tools and output a single fenced ```json ... ``` block with
   keys ``question`` / ``options`` (A-D) / ``answer`` (one letter). The
   JSON block is the signal that you are done; do not emit it earlier.

# Tools
You may call one or more functions to assist with your task.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type":"function","function":{"name":"image_zoom_in_tool","description":"Zoom in on a specific region of an image by cropping it based on a bounding box (bbox) and an optional object label.","parameters":{"type":"object","properties":{"bbox_2d":{"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4,"description":"The bounding box of the region to zoom in, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner."},"label":{"type":"string","description":"The name or label of the object in the specified bounding box (optional)."}},"required":["bbox"]}}}
</tools>

For each function call, return a JSON object with function name and arguments
within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
"""

_QWEN2_5_VL_CHALLENGER_ZOOM_FREE_USER_TEXT = (
    _MCQ_TASK_INSTRUCTION
    + "\n\n"
    + "You are NOT given any candidate regions. Explore the image freely: "
      "think first, then call image_zoom_in_tool on regions you find "
      "interesting (using [x1, y1, x2, y2] in absolute pixel coordinates "
      "of the image). Make at least one tool call and review the result(s) "
      "before finalizing the MCQ as a fenced ```json ... ``` block."
    + "\n\n"
    + _ZOOM_IN_MCQ_SCHEMA_HINT
)

# Proposal-hint headers used by challenger_rl._format_proposal_block. The
# qwen3_vl header is the byte-for-byte text that function embedded before the
# family split (pinned by test); the qwen2.5 header swaps the coordinate
# wording.
_QWEN3_VL_PROPOSAL_HINT_HEADER = (
    "Here are some candidate regions that may be worth examining (format "
    "[x1, y1, x2, y2] on a 0-1000 scale, the same format the "
    "image_zoom_in_tool expects). Treat them as hints, not requirements:\n"
)
_QWEN2_5_VL_PROPOSAL_HINT_HEADER = (
    "Here are some candidate regions that may be worth examining (format "
    "[x1, y1, x2, y2] in absolute pixel coordinates, the same format the "
    "image_zoom_in_tool expects). Treat them as hints, not requirements:\n"
)

# Last-turn finalize nudge for the challenger's zoom loop. Base Qwen2.5-VL
# follows the tool-call protocol but keeps zooming and never commits the MCQ
# within the turn budget (verified empirically: 0% commit rate over 6 turns
# without the nudge, 100% parse rate with it). Injected in place of the
# standard workflow reminder on the last allowed tool turn -- qwen2_5_vl
# only; qwen3_vl has None here, so its transcripts are UNCHANGED.
_QWEN2_5_VL_CHALLENGER_FINALIZE_NUDGE = (
    "You have used your tool budget. Do NOT call image_zoom_in_tool again. "
    "Finalize NOW: output only the single fenced ```json ... ``` block with "
    'keys "question" / "options" (A-D) / "answer".'
)


# --- family definition ----------------------------------------------------------

@dataclass(frozen=True)
class VLMFamily:
    name: str                # == HF config.json "model_type"
    image_factor: int        # smart-resize tile size
    min_pixels: int          # base-image smart-resize floor
    max_pixels: int          # base-image smart-resize ceiling
    crop_min_pixels: int     # zoom-crop smart-resize floor
    bbox_is_relative: bool   # True: tool bbox_2d is 0-1000 relative; False: absolute px
    clamp_zoom_bbox: bool    # True: clamp + expand-to->=factor before cropping
    solver_system_tool: str
    challenger_zoom_system_prompt: str
    challenger_zoom_free_system_prompt: str
    challenger_zoom_free_user_text: str
    challenger_proposal_hint_header: str
    zoom_in_tool_spec: str
    # Replaces the standard reminder on the last allowed challenger tool turn;
    # None => never nudge (keeps the family's transcripts unchanged).
    challenger_finalize_nudge: str | None = None


QWEN3_VL = VLMFamily(
    name="qwen3_vl",
    image_factor=32,
    min_pixels=56 * 56,
    max_pixels=12_845_056,
    crop_min_pixels=256 * 32 * 32,
    bbox_is_relative=True,
    clamp_zoom_bbox=True,
    solver_system_tool=_QWEN3_VL_SOLVER_SYSTEM_TOOL,
    challenger_zoom_system_prompt=_QWEN3_VL_CHALLENGER_ZOOM_SYSTEM_PROMPT,
    challenger_zoom_free_system_prompt=_QWEN3_VL_CHALLENGER_ZOOM_FREE_SYSTEM_PROMPT,
    challenger_zoom_free_user_text=_QWEN3_VL_CHALLENGER_ZOOM_FREE_USER_TEXT,
    challenger_proposal_hint_header=_QWEN3_VL_PROPOSAL_HINT_HEADER,
    zoom_in_tool_spec=_QWEN3_VL_ZOOM_IN_TOOL_SPEC,
)

QWEN2_5_VL = VLMFamily(
    name="qwen2_5_vl",
    image_factor=28,
    min_pixels=4 * 28 * 28,
    max_pixels=16384 * 28 * 28,
    # The qwen2.5 eval resizes crops with the DEFAULT min_pixels (no separate
    # crop floor like qwen3's 256*32*32), so the crop floor equals min_pixels.
    crop_min_pixels=4 * 28 * 28,
    bbox_is_relative=False,
    clamp_zoom_bbox=False,
    solver_system_tool=_QWEN2_5_VL_SOLVER_SYSTEM_TOOL,
    challenger_zoom_system_prompt=_QWEN2_5_VL_CHALLENGER_ZOOM_SYSTEM_PROMPT,
    challenger_zoom_free_system_prompt=_QWEN2_5_VL_CHALLENGER_ZOOM_FREE_SYSTEM_PROMPT,
    challenger_zoom_free_user_text=_QWEN2_5_VL_CHALLENGER_ZOOM_FREE_USER_TEXT,
    challenger_proposal_hint_header=_QWEN2_5_VL_PROPOSAL_HINT_HEADER,
    zoom_in_tool_spec=_QWEN2_5_VL_ZOOM_IN_TOOL_SPEC,
    challenger_finalize_nudge=_QWEN2_5_VL_CHALLENGER_FINALIZE_NUDGE,
)

FAMILIES: dict[str, VLMFamily] = {f.name: f for f in (QWEN3_VL, QWEN2_5_VL)}

# HF config.json model_type -> family. Kept separate from FAMILIES so variant
# model_types (e.g. a future qwen3_vl_moe) can map onto an existing family.
_MODEL_TYPE_TO_FAMILY: dict[str, VLMFamily] = {
    "qwen3_vl": QWEN3_VL,
    "qwen3_vl_moe": QWEN3_VL,
    "qwen2_5_vl": QWEN2_5_VL,
}


def get_family(name: str | VLMFamily) -> VLMFamily:
    """Resolve a family by name ("qwen3_vl" / "qwen2_5_vl", dot/dash aliases ok)."""
    if isinstance(name, VLMFamily):
        return name
    key = str(name).strip().lower().replace("-", "_").replace(".", "_")
    if key in FAMILIES:
        return FAMILIES[key]
    if key in _MODEL_TYPE_TO_FAMILY:
        return _MODEL_TYPE_TO_FAMILY[key]
    raise KeyError(f"Unknown VLM family {name!r}; known: {sorted(FAMILIES)}")


def detect_family_from_hf(hf_dir: str | Path) -> VLMFamily:
    """Detect the family from an HF checkpoint dir's config.json model_type.

    This is the reliable detection path: per-round exported checkpoints
    (.../hf/solver/round_N) carry no family in their *path*, but export_hf
    copies config.json from the per-side origin HF, so model_type is always
    right. Never sniff the family from a model name / path string.
    """
    config_path = Path(hf_dir) / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Cannot detect VLM family: {config_path} does not exist"
        )
    model_type = json.loads(config_path.read_text()).get("model_type", "")
    family = _MODEL_TYPE_TO_FAMILY.get(model_type)
    if family is None:
        raise KeyError(
            f"Unknown model_type {model_type!r} in {config_path}; "
            f"known: {sorted(_MODEL_TYPE_TO_FAMILY)}"
        )
    return family


# --- geometry --------------------------------------------------------------------

def _round_by_factor(n: float, factor: int) -> int:
    return round(n / factor) * factor


def _ceil_by_factor(n: float, factor: int) -> int:
    return math.ceil(n / factor) * factor


def _floor_by_factor(n: float, factor: int) -> int:
    return math.floor(n / factor) * factor


def smart_resize(
    height: int, width: int, family: VLMFamily,
    min_pixels: int | None = None, max_pixels: int | None = None,
) -> tuple[int, int]:
    """Return the (height, width) the model actually sees after preprocessing.

    The algorithm is identical across families (verified against both eval
    scripts); only the factor and the pixel bounds differ.
    """
    factor = family.image_factor
    min_pixels = family.min_pixels if min_pixels is None else min_pixels
    max_pixels = family.max_pixels if max_pixels is None else max_pixels
    h_bar = max(factor, _round_by_factor(height, factor))
    w_bar = max(factor, _round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = _floor_by_factor(height / beta, factor)
        w_bar = _floor_by_factor(width / beta, factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = _ceil_by_factor(height * beta, factor)
        w_bar = _ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


def maybe_resize_bbox(
    left: float, top: float, right: float, bottom: float,
    img_w: int, img_h: int, family: VLMFamily,
) -> list[int]:
    """Family-conditional zoom-bbox normalization.

    Qwen3-VL: clamp to image bounds and expand crops smaller than one factor
    tile around their center (mirrors ``maybe_resize_bbox`` in the qwen3 eval).
    Qwen2.5-VL: int-cast pass-through with NO clamping -- the qwen2.5 eval
    crops the raw model coordinates directly (PIL tolerates out-of-bounds).
    """
    if not family.clamp_zoom_bbox:
        return [int(left), int(top), int(right), int(bottom)]
    left = max(0, left)
    top = max(0, top)
    right = min(img_w, right)
    bottom = min(img_h, bottom)
    height = bottom - top
    width = right - left
    if height < 32 or width < 32:
        center_x = (left + right) / 2.0
        center_y = (top + bottom) / 2.0
        ratio = 32 / max(min(height, width), 1e-6)
        nh = ceil(height * ratio * 0.5)
        nw = ceil(width * ratio * 0.5)
        nl = max(0, floor(center_x - nw))
        nr = min(img_w, ceil(center_x + nw))
        nt = max(0, floor(center_y - nh))
        nb = min(img_h, ceil(center_y + nh))
        if (nb - nt) > 32 and (nr - nl) > 32:
            return [int(nl), int(nt), int(nr), int(nb)]
    return [int(left), int(top), int(right), int(bottom)]


def tool_bbox_to_abs(
    bbox: list[float] | tuple[float, float, float, float],
    img_w: int, img_h: int, family: VLMFamily,
) -> tuple[float, float, float, float]:
    """Convert a model-emitted ``bbox_2d`` to absolute pixels on the image."""
    x1, y1, x2, y2 = bbox
    if family.bbox_is_relative:
        return (
            x1 / 1000.0 * img_w,
            y1 / 1000.0 * img_h,
            x2 / 1000.0 * img_w,
            y2 / 1000.0 * img_h,
        )
    return (x1, y1, x2, y2)


# qwen_vl_utils.process_vision_info (the rollout/training image encoder) raises
# if an image's longer/shorter side ratio is >= 200 -- for ANY family. A
# degenerate model bbox (e.g. full-width, ~1px tall) can otherwise crash the
# whole rollout, so the crop path rejects such crops for both families. This
# guard exists in the legacy qwen3 crop path too (qwen3 behavior unchanged);
# for qwen2.5 it is crash protection only, not an eval-parity concern (the
# standalone eval has no encoder in the loop).
MAX_ASPECT_RATIO = 200


def crop_for_zoom_in_tool(
    image: Image.Image,
    bbox: list[float] | tuple[float, float, float, float],
    family: VLMFamily,
) -> tuple[Image.Image, list[int]]:
    """Crop ``image`` from a model-emitted ``bbox_2d``; resize per family.

    Returns ``(cropped_pil, abs_bbox_xyxy)``. This is the training-rollout
    crop path (challenger + solver rollouts). The qwen3_vl branch is
    behavior-identical to the legacy
    ``challenger_explore.challenger.crop_for_zoom_in_tool`` (pinned by test);
    the qwen2_5_vl branch mirrors the qwen2.5 eval's crop (absolute coords,
    factor 28, default pixel floor, no clamping).
    """
    img_w, img_h = image.size
    abs_bbox = tool_bbox_to_abs(bbox, img_w, img_h, family)
    left, top, right, bottom = maybe_resize_bbox(*abs_bbox, img_w, img_h, family)
    width = right - left
    height = bottom - top
    if width <= 0 or height <= 0:
        # Degenerate region (zero-area / inverted bbox). Raising here -- instead
        # of letting smart_resize divide by zero -- gives the caller a clear
        # reason to end the episode.
        raise ValueError(f"degenerate zoom bbox {[left, top, right, bottom]} (w={width}, h={height})")
    new_h, new_w = smart_resize(height, width, family, min_pixels=family.crop_min_pixels)
    ratio = max(new_h, new_w) / min(new_h, new_w)
    if ratio > MAX_ASPECT_RATIO * 0.95:
        raise ValueError(
            f"zoom crop aspect ratio {ratio:.1f} exceeds the encoder's "
            f"{MAX_ASPECT_RATIO} limit (resized {new_w}x{new_h} from bbox "
            f"{[left, top, right, bottom]}); degenerate zoom region"
        )
    crop = image.crop((left, top, right, bottom))
    crop = crop.resize((new_w, new_h), resample=Image.BICUBIC)
    return crop, [left, top, right, bottom]


def make_crop_b64(
    pil_img: Image.Image, bbox_abs: tuple[float, float, float, float],
    img_w: int, img_h: int, family: VLMFamily,
) -> str:
    """Crop -> smart-resize -> JPEG base64. The HTTP-client crop path
    (SolverClient / collect_mcqs / eval_solver). Pure CPU; callers run it via
    asyncio.to_thread. The qwen3_vl branch is byte-identical to the legacy
    ``solver_client._make_crop_b64`` (pinned by test).

    Exceptions (degenerate bboxes etc.) intentionally propagate: callers
    already map them to no_format/error statuses, exactly as before.
    """
    from io import BytesIO
    import base64

    abs_x1, abs_y1, abs_x2, abs_y2 = bbox_abs
    left, top, right, bottom = maybe_resize_bbox(
        abs_x1, abs_y1, abs_x2, abs_y2, img_w, img_h, family
    )
    cropped = pil_img.crop((left, top, right, bottom))
    # NB: (width, height) argument order matches the legacy client and both
    # eval scripts; smart_resize is symmetric in its two extents, so the
    # (new_w, new_h) unpacking is consistent.
    new_w, new_h = smart_resize(
        (right - left), (bottom - top), family, min_pixels=family.crop_min_pixels,
    )
    cropped = cropped.resize((new_w, new_h), resample=Image.BICUBIC)
    buf = BytesIO()
    if cropped.mode != "RGB":
        cropped = cropped.convert("RGB")
    cropped.save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def format_proposals_for_prompt(
    bboxes: list[tuple[int, int, int, int]], orig_w: int, orig_h: int,
    family: VLMFamily,
) -> list[tuple[int, int, int, int]]:
    """Map original-resolution pixel proposals into the coordinate frame the
    family's ``image_zoom_in_tool`` expects (what we bake into prompts).

    Qwen3-VL: the 0-1000 grounding scale (same math as the legacy
    ``bboxes_to_qwen3_vl_relative``; pinned by test). Qwen2.5-VL: absolute
    pixel coordinates, unchanged (they are already in the frame the crops are
    taken from; the model sees the image after factor-28 smart-resize, a
    <=1-tile shift we accept just as the qwen2.5 eval does).
    """
    if not family.bbox_is_relative:
        return [(int(x1), int(y1), int(x2), int(y2)) for (x1, y1, x2, y2) in bboxes]
    out: list[tuple[int, int, int, int]] = []
    for x1, y1, x2, y2 in bboxes:
        out.append(
            (
                int(round(x1 / orig_w * 1000)),
                int(round(y1 / orig_h * 1000)),
                int(round(x2 / orig_w * 1000)),
                int(round(y2 / orig_h * 1000)),
            )
        )
    return out


__all__ = [
    "VLMFamily",
    "QWEN3_VL",
    "QWEN2_5_VL",
    "FAMILIES",
    "get_family",
    "detect_family_from_hf",
    "smart_resize",
    "maybe_resize_bbox",
    "tool_bbox_to_abs",
    "crop_for_zoom_in_tool",
    "make_crop_b64",
    "format_proposals_for_prompt",
    "MAX_ASPECT_RATIO",
]
