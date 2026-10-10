"""Challenger candidates for the Visual R-Zero pipeline.

A Challenger consumes (image, regional proposals) and produces zero or more
multimodal multiple-choice questions in V* schema:

    {"image", "text", "label", "category", "question_id"}

Register new candidates with ``@register_challenger("name")`` and select them
on the CLI via ``get_challenger(name, **kwargs)``. The driver lives in
``run_challenger.py``.
"""

from __future__ import annotations

import base64
import json
import math
import random
import re
from abc import ABC, abstractmethod
from io import BytesIO
from typing import Callable

import requests
from openai import OpenAI
from PIL import Image


# Absolute pixel bbox on the original-resolution image: (x1, y1, x2, y2).
BBox = tuple[int, int, int, int]
VALID_LABELS = ("A", "B", "C", "D")

# Qwen3-VL smart_resize parameters (mirrors
# eval/vstar/eval_vstar_think_with_images_qwen3_vl.py). The model "sees" the
# image at the smart-resized resolution, so any pixel coordinates we hand it
# in the prompt must be expressed in that frame, not the original.
QWEN3_VL_IMAGE_FACTOR = 32
QWEN3_VL_MIN_PIXELS = 56 * 56
QWEN3_VL_MAX_PIXELS = 12_845_056
# Crop floor for the zoom-in tool (matches CROP_MIN_PIXELS in
# eval_vstar_think_with_images_qwen3_vl.py).
QWEN3_VL_CROP_MIN_PIXELS = 256 * 32 * 32
# qwen_vl_utils.process_vision_info (the rollout/training image encoder) raises
# if an image's longer/shorter side ratio is >= MAX_RATIO (200). Our
# qwen3_vl_smart_resize does NOT enforce that, so a degenerate model bbox (e.g.
# a full-width, ~1px-tall region at an image edge) can yield a crop the encoder
# later rejects -- which, unguarded, crashes the whole rollout. Reject such
# crops here (with margin below 200 for the encoder's own factor re-rounding) so
# the caller's crop-failure handling ends just that episode instead.
QWEN3_VL_MAX_ASPECT_RATIO = 200


class BaseChallenger(ABC):
    name: str = ""

    @abstractmethod
    def generate(
        self,
        image: Image.Image,
        image_rel_path: str,
        proposals: list[BBox],
    ) -> tuple[list[dict], dict]:
        """Produce ``(records, trajectory)`` for one image.

        ``records`` is zero or more V*-schema MCQ dicts with at least
        ``image`` (relative path), ``text`` (V* MCQ block: stem +
        ``(A) ... (B) ... (C) ... (D) ...``), and ``label`` in
        ``{A, B, C, D}``. ``category`` and ``question_id`` are filled in by
        the driver if missing.

        ``trajectory`` is a dict the viewer renders verbatim; required keys:

        - ``status``: ``"success"`` for the happy path, or a short tag like
          ``"parse_failed"`` / ``"api_error"`` for failures.
        - ``messages``: the full chat conversation (system + user(s) +
          assistant(s)), in OpenAI message shape, with ``image_url``
          payloads stripped (use ``strip_image_payload``).
        - ``error``: human-readable error string, or ``None`` on success.
        """
        ...


CHALLENGERS: dict[str, type[BaseChallenger]] = {}


def register_challenger(name: str) -> Callable[[type[BaseChallenger]], type[BaseChallenger]]:
    def decorator(cls: type[BaseChallenger]) -> type[BaseChallenger]:
        if name in CHALLENGERS:
            raise ValueError(f"Challenger {name!r} already registered")
        cls.name = name
        CHALLENGERS[name] = cls
        return cls
    return decorator


def get_challenger(name: str, **kwargs) -> BaseChallenger:
    if name not in CHALLENGERS:
        raise KeyError(f"Unknown challenger {name!r}; registered: {sorted(CHALLENGERS)}")
    return CHALLENGERS[name](**kwargs)


# --- shared helpers -----------------------------------------------------------
# TODO(consolidate): also defined in eval_solver.py; move to a shared
# `_vlm_utils.py` once the second consumer arrives.


def _encode_pil_image_to_base64(pil_image: Image.Image) -> str:
    buffered = BytesIO()
    pil_image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def _autodetect_model(api_url: str) -> str:
    response = requests.get(f"{api_url}/models")
    return response.json()["data"][0]["id"]


def strip_image_payload(messages: list[dict]) -> list[dict]:
    """Return a copy of ``messages`` with ``image_url`` data URIs blanked.

    Mirrors the idiom in ``eval_solver.py`` for ``pred_output``: we keep the
    structural shape so the viewer can still render ``[image]`` placeholders,
    but the saved JSONL stays small.
    """
    out: list[dict] = []
    for m in messages:
        m = dict(m)
        content = m.get("content")
        if isinstance(content, list):
            stripped = []
            for c in content:
                if isinstance(c, dict) and c.get("type") == "image_url":
                    stripped.append({
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64,"},
                    })
                else:
                    stripped.append(c)
            m["content"] = stripped
        out.append(m)
    return out


def _round_by_factor(n: float, factor: int) -> int:
    return round(n / factor) * factor


def _ceil_by_factor(n: float, factor: int) -> int:
    return math.ceil(n / factor) * factor


def _floor_by_factor(n: float, factor: int) -> int:
    return math.floor(n / factor) * factor


def qwen3_vl_smart_resize(
    height: int,
    width: int,
    factor: int = QWEN3_VL_IMAGE_FACTOR,
    min_pixels: int = QWEN3_VL_MIN_PIXELS,
    max_pixels: int = QWEN3_VL_MAX_PIXELS,
) -> tuple[int, int]:
    """Return (height, width) Qwen3-VL actually sees after preprocessing.

    Mirrors the canonical implementation in
    ``eval/vstar/eval_vstar_think_with_images_qwen3_vl.py``.
    """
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


def rescale_bboxes_to_qwen3_vl(
    bboxes: list[BBox], orig_w: int, orig_h: int
) -> tuple[list[BBox], int, int]:
    """Map bboxes from original-resolution pixels to Qwen3-VL view-space.

    Returns ``(rescaled_bboxes, view_w, view_h)`` so callers can also tell
    the model the image dimensions in its own frame.
    """
    view_h, view_w = qwen3_vl_smart_resize(orig_h, orig_w)
    sx = view_w / orig_w
    sy = view_h / orig_h
    rescaled: list[BBox] = []
    for x1, y1, x2, y2 in bboxes:
        rescaled.append(
            (
                int(round(x1 * sx)),
                int(round(y1 * sy)),
                int(round(x2 * sx)),
                int(round(y2 * sy)),
            )
        )
    return rescaled, view_w, view_h


def bboxes_to_qwen3_vl_relative(
    bboxes: list[BBox], orig_w: int, orig_h: int
) -> list[BBox]:
    """Map original-resolution pixel bboxes to Qwen3-VL's 0-1000 grounding scale."""
    out: list[BBox] = []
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


def _maybe_resize_zoom_bbox(
    left: float, top: float, right: float, bottom: float, img_w: int, img_h: int
) -> list[int]:
    """Clamp a zoom-in bbox; expand around its center if smaller than 32x32.

    Mirrors ``maybe_resize_bbox`` in the canonical tool-use eval. Qwen3-VL
    cannot meaningfully process crops smaller than one factor tile.
    """
    left = max(0, left)
    top = max(0, top)
    right = min(img_w, right)
    bottom = min(img_h, bottom)
    height = bottom - top
    width = right - left
    if height < 32 or width < 32:
        cx = (left + right) / 2.0
        cy = (top + bottom) / 2.0
        ratio = 32 / max(min(height, width), 1e-6)
        new_half_h = math.ceil(height * ratio * 0.5)
        new_half_w = math.ceil(width * ratio * 0.5)
        nl = max(0, math.floor(cx - new_half_w))
        nr = min(img_w, math.ceil(cx + new_half_w))
        nt = max(0, math.floor(cy - new_half_h))
        nb = min(img_h, math.ceil(cy + new_half_h))
        if (nb - nt) > 32 and (nr - nl) > 32:
            return [int(nl), int(nt), int(nr), int(nb)]
    return [int(left), int(top), int(right), int(bottom)]


def crop_for_zoom_in_tool(
    image: Image.Image, rel_bbox: list[float] | tuple[float, float, float, float]
) -> tuple[Image.Image, list[int]]:
    """Crop ``image`` from a Qwen3-VL 0-1000 relative bbox; resize the crop.

    Returns ``(cropped_pil, abs_bbox_xyxy)``. Mirrors the cropping path in
    ``eval_vstar_think_with_images_qwen3_vl.py`` so the model's tool replies
    line up with what it learned at training time.
    """
    img_w, img_h = image.size
    rel_x1, rel_y1, rel_x2, rel_y2 = rel_bbox
    abs_x1 = rel_x1 / 1000.0 * img_w
    abs_y1 = rel_y1 / 1000.0 * img_h
    abs_x2 = rel_x2 / 1000.0 * img_w
    abs_y2 = rel_y2 / 1000.0 * img_h
    left, top, right, bottom = _maybe_resize_zoom_bbox(abs_x1, abs_y1, abs_x2, abs_y2, img_w, img_h)
    width = right - left
    height = bottom - top
    if width <= 0 or height <= 0:
        # Degenerate region (model emitted a zero-area / inverted bbox). Raising
        # here -- instead of letting qwen3_vl_smart_resize divide by zero -- gives
        # the caller a clear reason to end the episode.
        raise ValueError(f"degenerate zoom bbox {[left, top, right, bottom]} (w={width}, h={height})")
    new_h, new_w = qwen3_vl_smart_resize(
        height, width, min_pixels=QWEN3_VL_CROP_MIN_PIXELS
    )
    ratio = max(new_h, new_w) / min(new_h, new_w)
    if ratio > QWEN3_VL_MAX_ASPECT_RATIO * 0.95:
        raise ValueError(
            f"zoom crop aspect ratio {ratio:.1f} exceeds the encoder's "
            f"{QWEN3_VL_MAX_ASPECT_RATIO} limit (resized {new_w}x{new_h} from bbox "
            f"{[left, top, right, bottom]}); degenerate zoom region"
        )
    crop = image.crop((left, top, right, bottom))
    crop = crop.resize((new_w, new_h), resample=Image.BICUBIC)
    return crop, [left, top, right, bottom]


def _format_vstar_text(stem: str, options: dict[str, str]) -> str:
    lines = [stem.strip()]
    for letter in VALID_LABELS:
        lines.append(f"({letter}) {options[letter]}")
    return "\n".join(lines)


def _validate_mcq(parsed: dict) -> tuple[dict | None, str, str | None]:
    """Validate a parsed MCQ object; return ``(record_no_image, status, error)``.

    On the happy path, ``record_no_image`` is ``{"text", "label"}`` and
    ``status`` is ``"success"``. On a schema problem, it is ``None`` and
    ``status`` is one of ``"invalid_options"`` / ``"bad_answer"``.
    """
    opts = parsed.get("options")
    if not isinstance(opts, dict) or not all(L in opts for L in VALID_LABELS):
        err = (
            f"options missing A-D keys: "
            f"{list(opts) if isinstance(opts, dict) else type(opts).__name__}"
        )
        return None, "invalid_options", err
    ans = str(parsed.get("answer", "")).strip().upper()
    if ans not in VALID_LABELS:
        return None, "bad_answer", f"answer {ans!r} not in {VALID_LABELS}"
    text = _format_vstar_text(
        str(parsed.get("question", "")),
        {L: str(opts[L]) for L in VALID_LABELS},
    )
    return {"text": text, "label": ans}, "success", None


def _parse_mcq_json(raw: str) -> dict | None:
    """Best-effort parse of an MCQ JSON object from the model's output.

    Accepts a fenced `````json {...} ````` block, falls back to the first
    top-level brace span. Returns ``None`` if no parseable object with keys
    ``question`` / ``options`` / ``answer`` is found.
    """
    if not raw:
        return None
    candidates: list[str] = []
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
    if fence_match:
        candidates.append(fence_match.group(1))
    brace_match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if brace_match:
        candidates.append(brace_match.group(0))
    for c in candidates:
        try:
            obj = json.loads(c)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if not all(k in obj for k in ("question", "options", "answer")):
            continue
        return obj
    return None


# --- seed: one-shot MCQ challengers -------------------------------------------
#
# Two registered variants share ``_NaiveBase``: ``naive`` writes one MCQ purely
# from the image (proposals ignored in the prompt), ``naive_proposal_in_prompt``
# also lists the bbox proposals as inspiration. Either way, the driver still
# stores the proposals on the record so the viewer can overlay them.


_MCQ_SCHEMA_INSTRUCTIONS = (
    "Return only a single JSON object, fenced with ```json ... ```, in this schema:\n"
    "\n"
    "{\n"
    '  "question": "<question text only, no options>",\n'
    '  "options": {"A": "...", "B": "...", "C": "...", "D": "..."},\n'
    '  "answer": "<one of A, B, C, D>"\n'
    "}\n"
    "\n"
    "Do not include any other text."
)

_MCQ_TASK_INSTRUCTION = (
    "Write **exactly one** multiple-choice question with **four options A-D** "
    "about the image. The question must be answerable purely from the image "
    "(no outside knowledge), and the gold answer must be unambiguous."
)


class _NaiveBase(BaseChallenger, ABC):
    """Shared scaffolding for one-shot MCQ challengers.

    Subclasses set ``SYSTEM_PROMPT`` and override ``_build_user_text()`` to
    control whether/how regional proposals are surfaced to the model.
    """

    SYSTEM_PROMPT: str = ""

    def __init__(
        self,
        api_url: str,
        api_key: str = "EMPTY",
        eval_model_name: str | None = None,
        temperature: float = 1.0,
        repetition_penalty: float = 1.05,
        max_tokens: int = 2048,
    ):
        self.client = OpenAI(api_key=api_key, base_url=api_url)
        self.model = eval_model_name or _autodetect_model(api_url)
        self.temperature = temperature
        self.repetition_penalty = repetition_penalty
        self.max_tokens = max_tokens

    @abstractmethod
    def _build_user_text(self, image: Image.Image, proposals: list[BBox]) -> str:
        ...

    def generate(
        self,
        image: Image.Image,
        image_rel_path: str,
        proposals: list[BBox],
    ) -> tuple[list[dict], dict]:
        user_text = self._build_user_text(image, proposals)
        b64 = _encode_pil_image_to_base64(image)

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": user_text},
                ],
            },
        ]

        def _traj(status: str, error: str | None) -> dict:
            return {
                "status": status,
                "messages": strip_image_payload(messages),
                "error": error,
            }

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                extra_body={"repetition_penalty": self.repetition_penalty},
            )
            raw = resp.choices[0].message.content or ""
        except Exception as e:
            print(f"[challenger:{self.name}] api error for {image_rel_path}: {e}")
            return [], _traj("api_error", str(e))

        # Append the assistant turn so the viewer sees the model's reply too.
        messages = list(messages) + [{"role": "assistant", "content": raw}]

        parsed = _parse_mcq_json(raw)
        if parsed is None:
            err = "could not extract MCQ JSON object"
            print(f"[challenger:{self.name}] parse failed for {image_rel_path}: {raw[:200]!r}")
            return [], _traj("parse_failed", err)

        mcq, status, err = _validate_mcq(parsed)
        if mcq is None:
            print(f"[challenger:{self.name}] {err} for {image_rel_path}")
            return [], _traj(status, err)
        return [{"image": image_rel_path, **mcq}], _traj("success", None)


@register_challenger("naive")
class NaiveChallenger(_NaiveBase):
    """One VLM call: image -> one MCQ. Proposals are not surfaced in the prompt."""

    SYSTEM_PROMPT = (
        "You are an expert at writing visual reasoning multiple-choice questions. "
        "Write a single, challenging multiple-choice question that requires "
        "fine-grained visual examination of the image to answer correctly."
    )

    def _build_user_text(self, image: Image.Image, proposals: list[BBox]) -> str:
        return _MCQ_TASK_INSTRUCTION + "\n\n" + _MCQ_SCHEMA_INSTRUCTIONS


@register_challenger("naive_proposal_in_prompt")
class NaiveProposalInPromptChallenger(_NaiveBase):
    """One VLM call: image + bbox list -> one MCQ. Proposals are listed in the prompt."""

    SYSTEM_PROMPT = (
        "You are an expert at writing visual reasoning multiple-choice questions. "
        "You will be given an image and a list of bounding boxes (regional proposals) "
        "highlighting interesting regions. Use them as inspiration to write a single, "
        "challenging multiple-choice question that requires fine-grained visual "
        "examination of the image to answer correctly."
    )

    def _build_user_text(self, image: Image.Image, proposals: list[BBox]) -> str:
        # Bboxes come in as original-resolution pixels, but Qwen3-VL sees the
        # image after smart_resize. Rescale into the model's view-space so the
        # coordinates it reads in the prompt line up with what its vision tower
        # actually attends to.
        orig_w, orig_h = image.size
        rescaled, view_w, view_h = rescale_bboxes_to_qwen3_vl(proposals, orig_w, orig_h)
        bbox_block = (
            "\n".join(f"- ({x1}, {y1}, {x2}, {y2})" for (x1, y1, x2, y2) in rescaled)
            or "(none provided)"
        )
        prefix = (
            f"The image is {view_w}x{view_h} pixels (width x height) in your view. "
            "Bounding boxes (x1, y1, x2, y2, in those pixel coordinates):\n"
            f"{bbox_block}\n\n"
        )
        return prefix + _MCQ_TASK_INSTRUCTION + "\n\n" + _MCQ_SCHEMA_INSTRUCTIONS


# --- candidate: zoom-in tool challenger ---------------------------------------
#
# Same MCQ output as the naive variants, but the model can iteratively call
# ``image_zoom_in_tool`` to inspect regions before committing to a question.
# Tool spec, 0-1000 relative bbox convention, and crop/resize logic are
# lifted from ``eval_vstar_think_with_images_qwen3_vl.py`` so the model sees
# exactly the format it was trained on.


_ZOOM_IN_TOOL_SPEC = (
    '{ "type":"function", "function": {"name": "image_zoom_in_tool", '
    '"description": "Zoom in on a specific region of an image by cropping it '
    'based on a bounding box (bbox) and an optional object label", '
    '"arguments": {"type": "object", "properties": {"bbox_2d": {"type": "array", '
    '"items": {"type": "number"}, "minItems": 4, "maxItems": 4, "description": '
    '"The bounding box of the region to zoom in, as [x1, y1, x2, y2], where '
    '(x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner"}, '
    '"label": {"type": "string", "description": "The name or label of the object '
    'in the specified bounding box"}, "img_idx": {"type": "number", "description": '
    '"The index of the zoomed-in image (starting from 0)"}}, "required": '
    '["bbox_2d", "label", "img_idx"]}}}'
)

_ZOOM_IN_SYSTEM_PROMPT = f"""You are an expert at writing visual reasoning multiple-choice questions.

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
{_ZOOM_IN_TOOL_SPEC}
</tools>

For each function call, return a JSON object with function name and arguments
within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>
"""


_ZOOM_IN_MCQ_SCHEMA_HINT = (
    "When you finalize, the JSON block must look like:\n"
    "\n"
    "```json\n"
    "{\n"
    '  "question": "<question text only, no options>",\n'
    '  "options": {"A": "...", "B": "...", "C": "...", "D": "..."},\n'
    '  "answer": "<one of A, B, C, D>"\n'
    "}\n"
    "```"
)


_ZOOM_IN_USER_REMINDER = (
    "Continue the workflow: think first, then either call image_zoom_in_tool again to inspect "
    "another region, or, only if you have already gathered enough detail, "
    "finalize by emitting the MCQ as a fenced ```json ... ``` block."
)


@register_challenger("tool_zoom_in")
class ToolZoomInChallenger(BaseChallenger):
    """Multi-turn challenger: model can call ``image_zoom_in_tool`` to inspect regions.

    Loop ends when the assistant emits a parseable MCQ JSON instead of a
    ``<tool_call>``, or after ``max_turns`` calls. Proposals are surfaced
    as inspiration in the initial user turn (in Qwen3-VL's 0-1000 grounding
    scale, matching the tool's expected coordinate format) when
    ``include_proposals`` is true.
    """

    SYSTEM_PROMPT = _ZOOM_IN_SYSTEM_PROMPT

    def __init__(
        self,
        api_url: str,
        api_key: str = "EMPTY",
        eval_model_name: str | None = None,
        temperature: float = 1.0,
        repetition_penalty: float = 1.05,
        max_tokens: int = 4096,
        max_turns: int = 8,
        include_proposals: bool = True,
    ):
        self.client = OpenAI(api_key=api_key, base_url=api_url)
        self.model = eval_model_name or _autodetect_model(api_url)
        self.temperature = temperature
        self.repetition_penalty = repetition_penalty
        self.max_tokens = max_tokens
        self.max_turns = max_turns
        self.include_proposals = include_proposals

    def _post_validate_mcq(
        self, parsed: dict, mcq: dict
    ) -> tuple[dict | None, str, str | None]:
        """Hook for subclasses to validate extra schema fields and extend the MCQ.

        Default: pass through unchanged. Override to enforce a richer output
        schema (e.g. a region-grounded solution path).
        """
        del parsed
        return mcq, "success", None

    def _build_initial_user_text(self, image: Image.Image, proposals: list[BBox]) -> str:
        if self.include_proposals and proposals:
            orig_w, orig_h = image.size
            rel = bboxes_to_qwen3_vl_relative(proposals, orig_w, orig_h)
            bbox_block = "\n".join(f"- [{x1}, {y1}, {x2}, {y2}]" for (x1, y1, x2, y2) in rel)
            prefix = (
                "Here are some candidate regions that may be worth examining "
                "(format [x1, y1, x2, y2] on a 0-1000 scale, the same format the "
                "image_zoom_in_tool expects). Treat them as hints, not requirements:\n"
                f"{bbox_block}\n\n"
            )
        else:
            prefix = ""
        # NB: do NOT use ``_MCQ_SCHEMA_INSTRUCTIONS`` here -- that variant tells
        # the model "Return only a single JSON object... Do not include any
        # other text", which would suppress the tool-call turns we want.
        instructions = (
            _MCQ_TASK_INSTRUCTION
            + "\n\n"
            + "Think first, then start by inspecting the image with image_zoom_in_tool -- do not "
              "propose the final MCQ in your first reply. Only after you have "
              "made at least one tool call and reviewed the result(s) should you "
              "finalize by emitting the JSON block."
            + "\n\n"
            + _ZOOM_IN_MCQ_SCHEMA_HINT
        )
        return prefix + instructions

    def generate(
        self,
        image: Image.Image,
        image_rel_path: str,
        proposals: list[BBox],
    ) -> tuple[list[dict], dict]:
        b64 = _encode_pil_image_to_base64(image)
        user_text = self._build_initial_user_text(image, proposals)

        messages: list[dict] = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": user_text},
                ],
            },
        ]

        def _traj(status: str, error: str | None) -> dict:
            return {
                "status": status,
                "messages": strip_image_payload(messages),
                "error": error,
            }

        tool_call_re = re.compile(r"<tool_call>(.*?)</tool_call>", flags=re.DOTALL)

        for turn in range(self.max_turns):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    extra_body={"repetition_penalty": self.repetition_penalty},
                )
                raw = resp.choices[0].message.content or ""
            except Exception as e:
                print(f"[challenger:{self.name}] api error for {image_rel_path} (turn {turn}): {e}")
                return [], _traj("api_error", str(e))

            messages.append({"role": "assistant", "content": raw})

            tool_match = tool_call_re.search(raw)
            if tool_match:
                # Tool call turn: parse, crop, reply with <tool_response>.
                try:
                    call = json.loads(tool_match.group(1).strip())
                    rel_bbox = call["arguments"]["bbox_2d"]
                    if not (isinstance(rel_bbox, (list, tuple)) and len(rel_bbox) == 4):
                        raise ValueError(f"bbox_2d malformed: {rel_bbox!r}")
                except Exception as e:
                    err = f"failed to parse tool call: {e}"
                    print(f"[challenger:{self.name}] {err} for {image_rel_path}")
                    return [], _traj("tool_parse_failed", err)

                try:
                    crop_img, _abs = crop_for_zoom_in_tool(image, rel_bbox)
                except Exception as e:
                    err = f"failed to crop for zoom-in: {e}"
                    print(f"[challenger:{self.name}] {err} for {image_rel_path}")
                    return [], _traj("crop_failed", err)

                crop_b64 = _encode_pil_image_to_base64(crop_img)
                messages.append({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "<tool_response>"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{crop_b64}"}},
                        {"type": "text", "text": "</tool_response>"},
                        {"type": "text", "text": _ZOOM_IN_USER_REMINDER},
                    ],
                })
                continue

            # No tool call -- the model is (we hope) committing to a final MCQ.
            parsed = _parse_mcq_json(raw)
            if parsed is None:
                err = "no tool_call and no parseable MCQ JSON"
                print(f"[challenger:{self.name}] parse failed for {image_rel_path}: {raw[:200]!r}")
                return [], _traj("parse_failed", err)

            mcq, status, ferr = _validate_mcq(parsed)
            if mcq is None:
                print(f"[challenger:{self.name}] {ferr} for {image_rel_path}")
                return [], _traj(status, ferr)
            mcq, status, ferr = self._post_validate_mcq(parsed, mcq)
            if mcq is None:
                print(f"[challenger:{self.name}] {ferr} for {image_rel_path}")
                return [], _traj(status, ferr)
            return [{"image": image_rel_path, **mcq}], _traj("success", None)

        err = f"exceeded max_turns={self.max_turns} without producing an MCQ"
        print(f"[challenger:{self.name}] {err} for {image_rel_path}")
        return [], _traj("max_turns_no_mcq", err)


# --- candidate: random-sample wrapper around tool_zoom_in ---------------------
#
# Pairs with a high-recall proposer/filter (e.g. selective_search top_n=128 +
# info_intensity): the filter yields more candidates than fit in a single
# tool-use loop, so each roll randomly picks ``sample_k`` to keep the
# inspection focused. With n_rolls > 1 the rolls naturally cover different
# region combinations across calls.


@register_challenger("tool_zoom_in_sample")
class ToolZoomInSampleChallenger(ToolZoomInChallenger):
    """``tool_zoom_in`` variant that subsamples ``sample_k`` proposals per roll.

    Same multi-turn ``image_zoom_in_tool`` loop as :class:`ToolZoomInChallenger`,
    but before invoking the loop the proposals are randomly down-sampled to
    ``sample_k`` (default 4) so the model sees a small, varied hint set per
    roll instead of the full filtered list. The actually-used subset is
    written into both the trajectory and each emitted record so the viewer
    overlays match what the model actually saw.
    """

    def __init__(
        self,
        api_url: str,
        api_key: str = "EMPTY",
        eval_model_name: str | None = None,
        temperature: float = 1.0,
        repetition_penalty: float = 1.05,
        max_tokens: int = 4096,
        max_turns: int = 8,
        include_proposals: bool = True,
        sample_k: int = 4,
        sample_seed: int | None = None,
    ):
        super().__init__(
            api_url=api_url,
            api_key=api_key,
            eval_model_name=eval_model_name,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            max_tokens=max_tokens,
            max_turns=max_turns,
            include_proposals=include_proposals,
        )
        self.sample_k = sample_k
        self._rng = random.Random(sample_seed)

    def generate(
        self,
        image: Image.Image,
        image_rel_path: str,
        proposals: list[BBox],
    ) -> tuple[list[dict], dict]:
        if proposals and len(proposals) > self.sample_k:
            sampled = self._rng.sample(list(proposals), self.sample_k)
        else:
            sampled = list(proposals)

        records, trajectory = super().generate(image, image_rel_path, sampled)

        # Surface the actually-used subset so the driver / viewer reflect what
        # the model saw, not the full filter output.
        sampled_serializable = [list(b) for b in sampled]
        trajectory["proposals"] = sampled_serializable
        for rec in records:
            rec["proposals"] = sampled_serializable
        return records, trajectory


# --- candidate: free-exploration zoom-in challenger ---------------------------
#
# No external regional proposals at all -- the VLM is handed only the image
# and must discover interesting regions on its own via image_zoom_in_tool.
# Pairs with the ``noop`` proposer to skip selective search entirely.


_ZOOM_IN_FREE_SYSTEM_PROMPT = f"""You are an expert at writing visual reasoning multiple-choice questions.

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
{_ZOOM_IN_TOOL_SPEC}
</tools>

For each function call, return a JSON object with function name and arguments
within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>
"""


_ZOOM_IN_FREE_USER_TEXT = (
    _MCQ_TASK_INSTRUCTION
    + "\n\n"
    + "You are NOT given any candidate regions. Explore the image freely: "
      "think first, then call image_zoom_in_tool on regions you find "
      "interesting (using [x1, y1, x2, y2] on a 0-1000 scale). Make at "
      "least one tool call and review the result(s) before finalizing the "
      "MCQ as a fenced ```json ... ``` block."
    + "\n\n"
    + _ZOOM_IN_MCQ_SCHEMA_HINT
)


@register_challenger("tool_zoom_in_free")
class ToolZoomInFreeChallenger(ToolZoomInChallenger):
    """Free-exploration variant of ``tool_zoom_in``: no proposals surfaced.

    Same multi-turn ``image_zoom_in_tool`` loop as :class:`ToolZoomInChallenger`,
    but the model receives only the image -- no bbox hints in the user turn
    and no proposals in the trajectory. It must discover regions of interest
    itself. Pairs with the ``noop`` proposer to skip the SS step entirely.
    """

    SYSTEM_PROMPT = _ZOOM_IN_FREE_SYSTEM_PROMPT

    def __init__(
        self,
        api_url: str,
        api_key: str = "EMPTY",
        eval_model_name: str | None = None,
        temperature: float = 1.0,
        repetition_penalty: float = 1.05,
        max_tokens: int = 4096,
        max_turns: int = 8,
    ):
        super().__init__(
            api_url=api_url,
            api_key=api_key,
            eval_model_name=eval_model_name,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            max_tokens=max_tokens,
            max_turns=max_turns,
            include_proposals=False,
        )

    def _build_initial_user_text(self, image: Image.Image, proposals: list[BBox]) -> str:
        # Ignore image/proposals entirely -- the whole point of this candidate
        # is that the model explores without external hints.
        del image, proposals
        return _ZOOM_IN_FREE_USER_TEXT


# --- candidate: tool_zoom_in + region-grounded solution path ------------------
#
# Same SS + per-roll bbox subsample + multi-turn image_zoom_in_tool loop as
# tool_zoom_in_sample, but the challenger must also emit a ``solution_path``:
# an ordered list of ``{bbox_2d, label, observation}`` steps describing which
# regions a Solver should examine and what to notice in each. The path is
# stored on each record so downstream consumers can use it as gold reasoning
# grounded in image regions.


_ZOOM_IN_SOLUTION_SYSTEM_PROMPT = f"""You are an expert at writing visual reasoning multiple-choice questions.

Your job is to author **one** challenging multiple-choice question (four
options A-D) that requires fine-grained visual examination of the image to
answer correctly, AND to write out a **solution path**: the ordered list of
regions a Solver should inspect (and what to observe in each) to arrive at
the gold answer. The question must be answerable purely from the image, and
the gold answer must be unambiguous.

Workflow -- you MUST follow these steps in order:

1. **Inspect first.** Before writing anything, call **image_zoom_in_tool**
   to look closely at one or more interesting regions (small text, faces,
   objects in clutter, fine textures, etc.). You should make at least one
   tool call, and you may make several across multiple turns. Do NOT
   propose the final MCQ until you have actually inspected the image with
   the tool.
2. **Synthesize.** Once you have gathered enough detail, decide on a
   question that hinges on what you observed. Pick the **specific regions**
   a Solver would need to examine to answer it, and for each region note the
   key observation that supports the gold answer.
3. **Emit.** When -- and only when -- you are ready to finalize, stop
   calling tools and output a single fenced ```json ... ``` block with
   keys ``question`` / ``options`` (A-D) / ``answer`` (one letter) /
   ``solution_path`` (ordered list of region steps). The JSON block is the
   signal that you are done; do not emit it earlier.

# Tools
You may call one or more functions to assist with your task.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{_ZOOM_IN_TOOL_SPEC}
</tools>

For each function call, return a JSON object with function name and arguments
within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>
"""


_ZOOM_IN_SOLUTION_MCQ_SCHEMA_HINT = (
    "When you finalize, the JSON block must look like:\n"
    "\n"
    "```json\n"
    "{\n"
    '  "question": "<question text only, no options>",\n'
    '  "options": {"A": "...", "B": "...", "C": "...", "D": "..."},\n'
    '  "answer": "<one of A, B, C, D>",\n'
    '  "solution_path": [\n'
    "    {\n"
    '      "bbox_2d": [<x1>, <y1>, <x2>, <y2>],\n'
    '      "label": "<short region tag>",\n'
    '      "observation": "<what a Solver should notice in this region>"\n'
    "    }\n"
    "  ]\n"
    "}\n"
    "```\n"
    "\n"
    "``solution_path`` must contain at least one step. Each ``bbox_2d`` is on "
    "the 0-1000 relative scale (same format as image_zoom_in_tool). The steps "
    "should be in the order a Solver would walk them, and the union of their "
    "observations must make the gold answer unambiguous."
)


_ZOOM_IN_SOLUTION_TASK_INSTRUCTION = (
    _MCQ_TASK_INSTRUCTION
    + "\n\n"
    + "In addition to the MCQ, you must produce a **solution_path**: an "
      "ordered list of regions a Solver should examine to answer your "
      "question. Each step is ``{bbox_2d (0-1000 scale), label, observation}``. "
      "The steps should reference what you actually inspected with "
      "image_zoom_in_tool, and together their observations must make the "
      "gold answer unambiguous."
)


@register_challenger("tool_zoom_in_solution")
class ToolZoomInSolutionChallenger(ToolZoomInSampleChallenger):
    """``tool_zoom_in_sample`` variant that also emits a region-grounded solution path.

    Same SS + (sampled) bbox hints + multi-turn ``image_zoom_in_tool`` loop as
    :class:`ToolZoomInSampleChallenger`, but the challenger must additionally
    output a ``solution_path``: an ordered list of ``{bbox_2d, label,
    observation}`` steps describing which regions a Solver should examine and
    what to notice in each. The path is stored on each record (as a top-level
    field) so the viewer / training code can use it as gold reasoning anchored
    to image regions.
    """

    SYSTEM_PROMPT = _ZOOM_IN_SOLUTION_SYSTEM_PROMPT

    def _build_initial_user_text(self, image: Image.Image, proposals: list[BBox]) -> str:
        if self.include_proposals and proposals:
            orig_w, orig_h = image.size
            rel = bboxes_to_qwen3_vl_relative(proposals, orig_w, orig_h)
            bbox_block = "\n".join(f"- [{x1}, {y1}, {x2}, {y2}]" for (x1, y1, x2, y2) in rel)
            prefix = (
                "Here are some candidate regions that may be worth examining "
                "(format [x1, y1, x2, y2] on a 0-1000 scale, the same format the "
                "image_zoom_in_tool expects). Treat them as hints, not requirements:\n"
                f"{bbox_block}\n\n"
            )
        else:
            prefix = ""
        instructions = (
            _ZOOM_IN_SOLUTION_TASK_INSTRUCTION
            + "\n\n"
            + "Think first, then start by inspecting the image with image_zoom_in_tool -- do not "
              "propose the final MCQ in your first reply. Only after you have "
              "made at least one tool call and reviewed the result(s) should you "
              "finalize by emitting the JSON block."
            + "\n\n"
            + _ZOOM_IN_SOLUTION_MCQ_SCHEMA_HINT
        )
        return prefix + instructions

    def _post_validate_mcq(
        self, parsed: dict, mcq: dict
    ) -> tuple[dict | None, str, str | None]:
        path = parsed.get("solution_path")
        if not isinstance(path, list) or not path:
            return None, "missing_solution_path", "solution_path must be a non-empty list"
        cleaned: list[dict] = []
        for i, step in enumerate(path):
            if not isinstance(step, dict):
                return None, "invalid_solution_path", f"step {i} is not an object"
            bbox = step.get("bbox_2d")
            if not (
                isinstance(bbox, (list, tuple))
                and len(bbox) == 4
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in bbox)
            ):
                return None, "invalid_solution_path", f"step {i} bbox_2d malformed: {bbox!r}"
            obs = step.get("observation")
            if not isinstance(obs, str) or not obs.strip():
                return (
                    None,
                    "invalid_solution_path",
                    f"step {i} observation must be a non-empty string",
                )
            cleaned.append({
                "bbox_2d": [float(v) for v in bbox],
                "label": str(step.get("label") or ""),
                "observation": obs.strip(),
            })
        return {**mcq, "solution_path": cleaned}, "success", None
