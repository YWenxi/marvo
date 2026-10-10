"""Model-parameterized VLM geometry: smart-resize, bbox handling, zoom crops.

Ported from ``examples/visual_rzero/exps/vlm_family.py`` with the family
dataclass replaced by ``ModelPlugin``. The algorithms are identical across
models; only the factor / pixel bounds / bbox conventions differ, and those
now come from the plugin. Numeric parity with v1 is pinned by
``tests/test_geometry_pinned.py``.
"""

from __future__ import annotations

import math
from math import ceil, floor

from PIL import Image

from examples.marvo.models.base import ModelPlugin


def _round_by_factor(n: float, factor: int) -> int:
    return round(n / factor) * factor


def _ceil_by_factor(n: float, factor: int) -> int:
    return math.ceil(n / factor) * factor


def _floor_by_factor(n: float, factor: int) -> int:
    return math.floor(n / factor) * factor


def smart_resize(
    height: int, width: int, model: ModelPlugin,
    min_pixels: int | None = None, max_pixels: int | None = None,
) -> tuple[int, int]:
    """Return the (height, width) the model actually sees after preprocessing."""
    factor = model.image_factor
    min_pixels = model.min_pixels if min_pixels is None else min_pixels
    max_pixels = model.max_pixels if max_pixels is None else max_pixels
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
    img_w: int, img_h: int, model: ModelPlugin,
) -> list[int]:
    """Model-conditional zoom-bbox normalization.

    clamp_zoom_bbox models (Qwen3-VL): clamp to image bounds and expand crops
    smaller than one factor tile around their center. Others (Qwen2.5-VL):
    int-cast pass-through with NO clamping (PIL tolerates out-of-bounds).
    """
    if not model.clamp_zoom_bbox:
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
    img_w: int, img_h: int, model: ModelPlugin,
) -> tuple[float, float, float, float]:
    """Convert a model-emitted ``bbox_2d`` to absolute pixels on the image."""
    x1, y1, x2, y2 = bbox
    if model.bbox_is_relative:
        return (
            x1 / 1000.0 * img_w,
            y1 / 1000.0 * img_h,
            x2 / 1000.0 * img_w,
            y2 / 1000.0 * img_h,
        )
    return (x1, y1, x2, y2)


# qwen_vl_utils.process_vision_info (the rollout/training image encoder) raises
# if an image's longer/shorter side ratio is >= 200. A degenerate model bbox
# (e.g. full-width, ~1px tall) can otherwise crash the whole rollout, so the
# crop path rejects such crops for every model.
MAX_ASPECT_RATIO = 200


def crop_for_zoom_in_tool(
    image: Image.Image,
    bbox: list[float] | tuple[float, float, float, float],
    model: ModelPlugin,
) -> tuple[Image.Image, list[int]]:
    """Crop ``image`` from a model-emitted ``bbox_2d``; resize per model.

    Returns ``(cropped_pil, abs_bbox_xyxy)``. This is the training-rollout
    crop path (in-process PIL images).
    """
    img_w, img_h = image.size
    abs_bbox = tool_bbox_to_abs(bbox, img_w, img_h, model)
    left, top, right, bottom = maybe_resize_bbox(*abs_bbox, img_w, img_h, model)
    width = right - left
    height = bottom - top
    if width <= 0 or height <= 0:
        raise ValueError(f"degenerate zoom bbox {[left, top, right, bottom]} (w={width}, h={height})")
    new_h, new_w = smart_resize(height, width, model, min_pixels=model.crop_min_pixels)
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
    img_w: int, img_h: int, model: ModelPlugin,
) -> str:
    """Crop -> smart-resize -> JPEG base64. The HTTP-client crop path.

    Pure CPU; callers run it via asyncio.to_thread. Exceptions (degenerate
    bboxes etc.) intentionally propagate: callers map them to no_format/error.
    """
    from io import BytesIO
    import base64

    abs_x1, abs_y1, abs_x2, abs_y2 = bbox_abs
    left, top, right, bottom = maybe_resize_bbox(
        abs_x1, abs_y1, abs_x2, abs_y2, img_w, img_h, model
    )
    cropped = pil_img.crop((left, top, right, bottom))
    # NB: (width, height) argument order matches the legacy client and both
    # eval scripts; smart_resize is symmetric in its two extents, so the
    # (new_w, new_h) unpacking is consistent.
    new_w, new_h = smart_resize(
        (right - left), (bottom - top), model, min_pixels=model.crop_min_pixels,
    )
    cropped = cropped.resize((new_w, new_h), resample=Image.BICUBIC)
    buf = BytesIO()
    if cropped.mode != "RGB":
        cropped = cropped.convert("RGB")
    cropped.save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def format_proposals_for_prompt(
    bboxes: list[tuple[int, int, int, int]], orig_w: int, orig_h: int,
    model: ModelPlugin,
) -> list[tuple[int, int, int, int]]:
    """Map original-resolution pixel proposals into the coordinate frame the
    model's ``image_zoom_in_tool`` expects (what we bake into prompts)."""
    if not model.bbox_is_relative:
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
    "smart_resize",
    "maybe_resize_bbox",
    "tool_bbox_to_abs",
    "crop_for_zoom_in_tool",
    "make_crop_b64",
    "format_proposals_for_prompt",
    "MAX_ASPECT_RATIO",
]
