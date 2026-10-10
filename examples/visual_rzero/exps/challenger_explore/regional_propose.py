"""Regional proposal generators and filters for the Visual R-Zero Challenger.

Two pluggable steps composed by ``run_challenger.py``:
- ``BaseProposer``: image -> list of (x, y, w, h) bboxes in original-resolution
  pixel coordinates.
- ``BaseFilter``: (image, bboxes) -> bboxes (e.g. dedup, NMS, area filter).

Register new candidates with the ``@register_proposer("name")`` /
``@register_filter("name")`` decorators; they are then selectable from the CLI
by name via ``get_proposer(name)`` / ``get_filter(name)``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import cv2
import numpy as np
from PIL import Image


# Absolute pixel bbox on the *original-resolution* image: (x1, y1, x2, y2).
BBox = tuple[int, int, int, int]


class BaseProposer(ABC):
    name: str = ""

    @abstractmethod
    def propose(self, image: Image.Image) -> list[BBox]:
        ...


class BaseFilter(ABC):
    name: str = ""

    @abstractmethod
    def filter(self, image: Image.Image, bboxes: list[BBox]) -> list[BBox]:
        ...


PROPOSERS: dict[str, type[BaseProposer]] = {}
FILTERS: dict[str, type[BaseFilter]] = {}


def register_proposer(name: str) -> Callable[[type[BaseProposer]], type[BaseProposer]]:
    def decorator(cls: type[BaseProposer]) -> type[BaseProposer]:
        if name in PROPOSERS:
            raise ValueError(f"Proposer {name!r} already registered")
        cls.name = name
        PROPOSERS[name] = cls
        return cls
    return decorator


def register_filter(name: str) -> Callable[[type[BaseFilter]], type[BaseFilter]]:
    def decorator(cls: type[BaseFilter]) -> type[BaseFilter]:
        if name in FILTERS:
            raise ValueError(f"Filter {name!r} already registered")
        cls.name = name
        FILTERS[name] = cls
        return cls
    return decorator


def get_proposer(name: str, **kwargs) -> BaseProposer:
    if name not in PROPOSERS:
        raise KeyError(f"Unknown proposer {name!r}; registered: {sorted(PROPOSERS)}")
    return PROPOSERS[name](**kwargs)


def get_filter(name: str, **kwargs) -> BaseFilter:
    if name not in FILTERS:
        raise KeyError(f"Unknown filter {name!r}; registered: {sorted(FILTERS)}")
    return FILTERS[name](**kwargs)


# --- proposers ----------------------------------------------------------------


@register_proposer("noop")
class NoopProposer(BaseProposer):
    """Skip regional proposal entirely; emits no bboxes.

    Pairs with challengers that do their own region discovery (e.g.
    ``tool_zoom_in_free``, where the VLM explores the image via the
    ``image_zoom_in_tool`` without any external hints).
    """

    def propose(self, image: Image.Image) -> list[BBox]:
        return []


@register_proposer("selective_search")
class SelectiveSearchProposer(BaseProposer):
    """OpenCV ximgproc Selective Search (lifted from ``selective_search.ipynb``).

    The notebook resizes the image with ``thumbnail((thumbnail_max, thumbnail_max))``
    before running SS for speed; we run SS on the thumbnail and then rescale the
    bboxes back to the original-resolution image so downstream Challengers always
    see absolute pixel coordinates on the input image.
    """

    def __init__(
        self,
        mode: str = "fast",
        top_n: int = 8,
        thumbnail_max: int | None = 500,
    ):
        if mode not in ("fast", "quality"):
            raise ValueError(f"mode must be 'fast' or 'quality', got {mode!r}")
        self.mode = mode
        self.top_n = top_n
        self.thumbnail_max = thumbnail_max

    def propose(self, image: Image.Image) -> list[BBox]:
        orig_w, orig_h = image.size
        if self.thumbnail_max is not None:
            ss_img = image.copy()
            ss_img.thumbnail((self.thumbnail_max, self.thumbnail_max))
        else:
            ss_img = image
        ss_w, ss_h = ss_img.size

        rgb = np.array(ss_img.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
        ss.setBaseImage(bgr)
        if self.mode == "fast":
            ss.switchToSelectiveSearchFast()
        else:
            ss.switchToSelectiveSearchQuality()
        rects = ss.process()[: self.top_n]

        sx = orig_w / ss_w if ss_w else 1.0
        sy = orig_h / ss_h if ss_h else 1.0
        out: list[BBox] = []
        for x, y, w, h in rects:
            x1 = int(round(x * sx))
            y1 = int(round(y * sy))
            x2 = int(round((x + w) * sx))
            y2 = int(round((y + h) * sy))
            out.append((x1, y1, x2, y2))
        return out


# --- filters ------------------------------------------------------------------


@register_filter("passthrough")
class PassthroughFilter(BaseFilter):
    """No-op filter; returns bboxes unchanged."""

    def filter(self, image: Image.Image, bboxes: list[BBox]) -> list[BBox]:
        return list(bboxes)


def _bbox_area(b: BBox) -> int:
    x1, y1, x2, y2 = b
    return max(0, x2 - x1) * max(0, y2 - y1)


def _bbox_iou(a: BBox, b: BBox) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = _bbox_area(a) + _bbox_area(b) - inter
    return inter / union if union else 0.0


def _crop_bgr(image: Image.Image, b: BBox) -> np.ndarray:
    x1, y1, x2, y2 = b
    rgb = np.array(image.convert("RGB"))[y1:y2, x1:x2]
    if rgb.size == 0:
        return rgb
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


@register_filter("info_intensity")
class InfoIntensityFilter(BaseFilter):
    """Keep mid-sized, edge-rich, textured proposals; dedup by NMS.

    Mirrors the ``info_intensity`` pipeline in
    ``selective_search_with_filters.ipynb`` so the production driver and the
    notebook explorations apply the same post-hoc filtering. Pairs naturally
    with a high ``top_n`` SS proposer; the filter chains:

    1. ``min_area_frac`` -- drop boxes smaller than ``frac * W * H``.
    2. ``max_area_frac`` -- drop boxes larger than ``frac * W * H``.
    3. ``edge_density``  -- keep boxes with Canny edge density >= threshold.
    4. ``gradient_var``  -- keep boxes whose Laplacian variance >= threshold
       (proxy for texture / information density).
    5. ``nms``           -- IoU-based dedup, score = box area.
    """

    def __init__(
        self,
        min_area_frac: float = 0.005,
        max_area_frac: float = 0.5,
        min_edge_density: float = 0.04,
        canny_thresh: tuple[int, int] = (80, 160),
        min_grad_var: float = 50.0,
        nms_iou_thresh: float = 0.4,
    ):
        self.min_area_frac = min_area_frac
        self.max_area_frac = max_area_frac
        self.min_edge_density = min_edge_density
        self.canny_thresh = tuple(canny_thresh)
        self.min_grad_var = min_grad_var
        self.nms_iou_thresh = nms_iou_thresh

    def filter(self, image: Image.Image, bboxes: list[BBox]) -> list[BBox]:
        W, H = image.size
        img_area = W * H
        min_a = self.min_area_frac * img_area
        max_a = self.max_area_frac * img_area

        kept: list[BBox] = []
        for b in bboxes:
            a = _bbox_area(b)
            if a < min_a or a > max_a:
                continue
            crop = _crop_bgr(image, b)
            if crop.size == 0:
                continue
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, self.canny_thresh[0], self.canny_thresh[1])
            if float((edges > 0).mean()) < self.min_edge_density:
                continue
            grad_var = float(cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F).var())
            if grad_var < self.min_grad_var:
                continue
            kept.append(b)

        # NMS by area, larger first.
        order = sorted(kept, key=_bbox_area, reverse=True)
        out: list[BBox] = []
        for b in order:
            if all(_bbox_iou(b, k) < self.nms_iou_thresh for k in out):
                out.append(b)
        return out
