"""Image-pool IO and the regional-proposal pipeline.

Ported from ``challenger_rl/data_prep.py`` (jsonl reading, image capping,
data-URL encoding) and ``challenger_explore/regional_propose.py`` (selective
search proposer + info-intensity filter), with proposers/filters on the v2
registry so new ones are pluggable from the config (``data.proposer`` /
``data.filter`` accept a name or dotted path).
"""

from __future__ import annotations

import base64
import io
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

from examples.marvo.registry import register, resolve

BBox = tuple[int, int, int, int]

_IMAGE_KEY_CANDIDATES = ("image_path", "image")


# --- jsonl / image IO -------------------------------------------------------------
def read_jsonl(path: str | Path) -> Iterable[dict]:
    with Path(path).open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def pick_image_path(rec: dict, explicit: str | None = None) -> str | None:
    if explicit:
        return rec.get(explicit)
    for k in _IMAGE_KEY_CANDIDATES:
        if rec.get(k):
            return rec[k]
    return None


def resolve_image_path(image_root: str | Path | None, image_path: str) -> Path:
    p = Path(image_path)
    if p.is_absolute() or not image_root:
        return p
    return Path(image_root) / p


def pil_to_data_url(image: Image.Image) -> str:
    if image.mode != "RGB":
        image = image.convert("RGB")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def cap_image_edge(image: Image.Image, max_edge: int | None) -> Image.Image:
    """Downscale so the longest side is <= ``max_edge`` (never upscales).

    These source images are high-res; an uncapped image becomes ~3.3k-8k
    interleaved image tokens -- the dominant cost of each training sequence.
    """
    if max_edge is None or max_edge <= 0:
        return image
    w, h = image.size
    longest = max(w, h)
    if longest <= max_edge:
        return image
    scale = max_edge / longest
    return image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)


# --- proposers / filters -----------------------------------------------------------
class BaseProposer(ABC):
    name: str = ""

    @abstractmethod
    def propose(self, image: Image.Image) -> list[BBox]:
        """Absolute pixel bboxes (x1, y1, x2, y2) on the original image."""


class BaseFilter(ABC):
    name: str = ""

    @abstractmethod
    def filter(self, image: Image.Image, bboxes: list[BBox]) -> list[BBox]:
        ...


PROPOSERS: dict[str, type[BaseProposer]] = {}
FILTERS: dict[str, type[BaseFilter]] = {}


def register_proposer(cls: type[BaseProposer], name: str | None = None) -> type[BaseProposer]:
    return register(PROPOSERS, name or cls.name, cls)


def register_filter(cls: type[BaseFilter], name: str | None = None) -> type[BaseFilter]:
    return register(FILTERS, name or cls.name, cls)


def get_proposer(ref: str | BaseProposer, **params: Any) -> BaseProposer:
    if isinstance(ref, BaseProposer):
        return ref
    cls = resolve(ref, PROPOSERS, "proposer")
    return cls(**params) if isinstance(cls, type) else cls


def get_filter(ref: str | BaseFilter, **params: Any) -> BaseFilter:
    if isinstance(ref, BaseFilter):
        return ref
    cls = resolve(ref, FILTERS, "filter")
    return cls(**params) if isinstance(cls, type) else cls


@register_proposer
class NoopProposer(BaseProposer):
    """Skip regional proposal entirely (free-exploration challengers)."""

    name = "noop"

    def propose(self, image: Image.Image) -> list[BBox]:
        return []


@register_proposer
class SelectiveSearchProposer(BaseProposer):
    """OpenCV ximgproc Selective Search on a thumbnail, rescaled back up."""

    name = "selective_search"

    def __init__(self, mode: str = "fast", top_n: int = 8, thumbnail_max: int | None = 500):
        if mode not in ("fast", "quality"):
            raise ValueError(f"mode must be 'fast' or 'quality', got {mode!r}")
        self.mode = mode
        self.top_n = top_n
        self.thumbnail_max = thumbnail_max

    def propose(self, image: Image.Image) -> list[BBox]:
        import cv2
        import numpy as np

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


@register_filter
class PassthroughFilter(BaseFilter):
    name = "passthrough"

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


def _crop_bgr(image: Image.Image, b: BBox):
    import cv2
    import numpy as np

    x1, y1, x2, y2 = b
    rgb = np.array(image.convert("RGB"))[y1:y2, x1:x2]
    if rgb.size == 0:
        return rgb
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


@register_filter
class InfoIntensityFilter(BaseFilter):
    """Keep mid-sized, edge-rich, textured proposals; dedup by NMS.

    Chains: min/max area fraction -> Canny edge density -> Laplacian variance
    -> IoU NMS (score = box area, larger first).
    """

    name = "info_intensity"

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
        import cv2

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
            grad_var = float(cv2.Laplacian(gray.astype("float32"), cv2.CV_32F).var())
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


__all__ = [
    "BBox",
    "read_jsonl",
    "pick_image_path",
    "resolve_image_path",
    "pil_to_data_url",
    "cap_image_edge",
    "BaseProposer",
    "BaseFilter",
    "PROPOSERS",
    "FILTERS",
    "register_proposer",
    "register_filter",
    "get_proposer",
    "get_filter",
    "NoopProposer",
    "SelectiveSearchProposer",
    "PassthroughFilter",
    "InfoIntensityFilter",
]
