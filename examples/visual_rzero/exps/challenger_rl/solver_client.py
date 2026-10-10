"""Async Solver client used by the RL reward.

A single sglang server hosts the Solver. This module talks to it two ways:

  * ``mode='direct'`` — single API call with the V*-style direct prompt.
  * ``mode='tool'``   — multi-turn ``image_zoom_in_tool`` loop in the
    Qwen3-VL relative-bbox convention.

Both paths are direct ports of ``eval_solver.py`` (``process_direct`` and
``process_tool``) into async, with two changes:

  * The image arrives as a ``data:image/...;base64,...`` URL (from the
    training parquet) rather than a filesystem path. We decode it once per
    solve call and reuse the PIL ``Image`` across tool-loop crops.
  * ``n_samples`` calls are fanned out with ``asyncio.gather`` under a
    bounded semaphore instead of a multiprocessing pool, because we live
    inside slime's async rollout loop.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import re
from dataclasses import dataclass
from io import BytesIO
from math import ceil, floor

import httpx
import requests
from openai import AsyncOpenAI
from PIL import Image

from examples.visual_rzero.eval.utils.multiple_choice import extract_mc_letter
from examples.visual_rzero.exps import vlm_family as _vlm

# --- Qwen3-VL constants (mirror eval_vstar_think_with_images_qwen3_vl.py) ------
# Kept verbatim: they are the qwen3_vl reference implementation that
# tests/test_vlm_family_{strings,geometry}.py pin vlm_family against. The
# client itself dispatches through vlm_family (family-aware) below.
IMAGE_FACTOR = 32
MIN_PIXELS = 56 * 56
MAX_PIXELS = 12_845_056
CROP_MIN_PIXELS = 256 * 32 * 32

INSTRUCTION_PROMPT_SYSTEM_TOOL = """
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

INSTRUCTION_PROMPT_SYSTEM_DIRECT = "You are a helpful assistant."

USER_PROMPT_TOOL = (
    "\nThink first, call **image_zoom_in_tool** if needed, then answer. "
    "Format strictly as:  <think>...</think>  <tool_call>...</tool_call> (if tools needed)  <answer>...</answer> "
)
USER_PROMPT_DIRECT = (
    "\nThink first, then select the correct answer from the options above. "
    "Format strictly as:  <think>...</think>  <answer>...</answer> "
)

START_TOKEN = "<tool_call>"
END_TOKEN = "</tool_call>"

# A V*-flavoured suffix that some Challenger templates append; we strip it
# from MCQ text before re-prompting the Solver because it directly conflicts
# with the structured-output instruction.
DIRECT_ANSWER_TAIL = "Answer with the option's letter from the given choices directly."


# --- image helpers (mirror eval_solver.py) ------------------------------------
def _decode_image_data_url(data_url: str) -> Image.Image:
    if not data_url.startswith("data:"):
        raise ValueError(f"Expected data: URL, got {data_url[:32]!r}...")
    _, _, payload = data_url.partition("base64,")
    if not payload:
        raise ValueError("data URL has no base64 payload")
    img = Image.open(BytesIO(base64.b64decode(payload)))
    # Force a full decode here. The tool path shares this single Image across
    # n_samples solves running in worker threads; Image.open is lazy, and a
    # concurrent first .crop()/.load() from several threads can race. Loading
    # now (off the event loop, before the fan-out) makes it read-only safe.
    img.load()
    return img


def _encode_pil_image_to_base64(pil_image: Image.Image) -> str:
    # JPEG (not PNG): far faster to encode and much smaller on the wire, which
    # also speeds the Solver's server-side decode. JPEG needs an RGB surface.
    buf = BytesIO()
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")
    pil_image.save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _make_crop_b64(
    pil_img: Image.Image, bbox_abs: tuple[float, float, float, float],
    img_w: int, img_h: int,
) -> str:
    """Crop -> smart-resize -> base64-encode. Pure CPU; run via asyncio.to_thread
    so it never blocks slime's rollout event loop."""
    abs_x1, abs_y1, abs_x2, abs_y2 = bbox_abs
    left, top, right, bottom = maybe_resize_bbox(abs_x1, abs_y1, abs_x2, abs_y2, img_w, img_h)
    cropped = pil_img.crop((left, top, right, bottom))
    new_w, new_h = smart_resize(
        (right - left), (bottom - top), factor=IMAGE_FACTOR, min_pixels=CROP_MIN_PIXELS,
    )
    cropped = cropped.resize((new_w, new_h), resample=Image.BICUBIC)
    return _encode_pil_image_to_base64(cropped)


def _round_by_factor(n: float, factor: int) -> int:
    return round(n / factor) * factor


def _ceil_by_factor(n: float, factor: int) -> int:
    return math.ceil(n / factor) * factor


def _floor_by_factor(n: float, factor: int) -> int:
    return math.floor(n / factor) * factor


def smart_resize(
    height: int, width: int, factor: int = IMAGE_FACTOR,
    min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS,
) -> tuple[int, int]:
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
    img_width: int, img_height: int,
) -> list[int]:
    left = max(0, left)
    top = max(0, top)
    right = min(img_width, right)
    bottom = min(img_height, bottom)
    height = bottom - top
    width = right - left
    if height < 32 or width < 32:
        center_x = (left + right) / 2.0
        center_y = (top + bottom) / 2.0
        ratio = 32 / max(min(height, width), 1e-6)
        nh = ceil(height * ratio * 0.5)
        nw = ceil(width * ratio * 0.5)
        nl = max(0, floor(center_x - nw))
        nr = min(img_width, ceil(center_x + nw))
        nt = max(0, floor(center_y - nh))
        nb = min(img_height, ceil(center_y + nh))
        if (nb - nt) > 32 and (nr - nl) > 32:
            return [int(nl), int(nt), int(nr), int(nb)]
    return [int(left), int(top), int(right), int(bottom)]


def _extract_answer_span(response_message: str) -> str:
    if "</answer>" in response_message and "<answer>" in response_message:
        return response_message.split("<answer>")[1].split("</answer>")[0].strip()
    return response_message


# --- result type --------------------------------------------------------------
@dataclass
class SolveResult:
    pred_letter: str | None       # extracted A/B/C/D, or None when uncommitted
    raw_answer: str               # the <answer>...</answer> span (or whole reply)
    status: str                   # "success" | "no_format" | "error"
    error: str | None = None
    num_turns: int = 1            # model inference calls this solve took (direct=1)


# --- client -------------------------------------------------------------------
def _autodetect_model(api_url: str) -> str:
    resp = requests.get(f"{api_url}/models")
    return resp.json()["data"][0]["id"]


class SolverClient:
    def __init__(
        self,
        *,
        api_url: str,
        mode: str,
        model_name: str | None = None,
        api_key: str = "EMPTY",
        n_samples: int = 8,
        temperature: float = 1.0,
        repetition_penalty: float = 1.05,
        max_tokens: int = 1024 * 4,
        max_tool_turns: int = 10,
        concurrency: int = 16,
        request_timeout: float = 300.0,
        family: str | _vlm.VLMFamily = "qwen3_vl",
    ):
        if mode not in ("tool", "direct"):
            raise ValueError(f"mode must be 'tool' or 'direct', got {mode!r}")
        self.api_url = api_url
        self.mode = mode
        self.family = _vlm.get_family(family)
        self.model_name = model_name or _autodetect_model(api_url)
        self.n_samples = n_samples
        self.temperature = temperature
        self.repetition_penalty = repetition_penalty
        self.max_tokens = max_tokens
        self.max_tool_turns = max_tool_turns
        self._sem = asyncio.Semaphore(concurrency)
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=api_url,
            timeout=httpx.Timeout(request_timeout),
        )

    async def aclose(self) -> None:
        await self._client.close()

    async def solve_many(self, image_data_url: str, mcq_text: str) -> list[SolveResult]:
        """Run ``n_samples`` independent solves and return their results."""
        # Tool mode decodes the full image once here (off the event loop) and
        # shares the read-only PIL image across all solves, instead of decoding
        # it n_samples times. Direct mode passes the data URL straight to the
        # server, so no client-side decode is needed.
        pil_img = None
        if self.mode == "tool":
            pil_img = await asyncio.to_thread(_decode_image_data_url, image_data_url)
        tasks = [
            self._solve_with_sem(image_data_url, pil_img, mcq_text, i)
            for i in range(self.n_samples)
        ]
        return await asyncio.gather(*tasks)

    async def _solve_with_sem(
        self, image_data_url: str, pil_img: Image.Image | None, mcq_text: str, idx: int
    ) -> SolveResult:
        async with self._sem:
            try:
                if self.mode == "direct":
                    return await self._solve_direct(image_data_url, mcq_text)
                return await self._solve_tool(image_data_url, pil_img, mcq_text)
            except Exception as e:
                return SolveResult(pred_letter=None, raw_answer="", status="error", error=str(e))

    # --- direct mode -----------------------------------------------------------
    async def _solve_direct(self, image_data_url: str, mcq_text: str) -> SolveResult:
        cleaned = mcq_text.replace(DIRECT_ANSWER_TAIL, "").strip()
        prompt = cleaned + USER_PROMPT_DIRECT
        messages = [
            {"role": "system", "content": INSTRUCTION_PROMPT_SYSTEM_DIRECT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                    {"type": "text", "text": prompt},
                ],
            },
        ]
        resp = await self._client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stop=["<|im_end|>"],
            extra_body={"repetition_penalty": self.repetition_penalty},
        )
        raw = resp.choices[0].message.content or ""
        answer_span = _extract_answer_span(raw)
        letter = extract_mc_letter(answer_span)
        if "<answer>" in raw and "</answer>" in raw:
            status = "success"
        elif letter is not None:
            status = "success"
        else:
            status = "no_format"
        return SolveResult(pred_letter=letter, raw_answer=answer_span, status=status)

    # --- tool mode -------------------------------------------------------------
    async def _solve_tool(
        self, image_data_url: str, pil_img: Image.Image, mcq_text: str
    ) -> SolveResult:
        # ``pil_img`` is the already-decoded full image (shared, read-only) used
        # for crops; ``image_data_url`` is reused verbatim for the first prompt.
        img_w, img_h = pil_img.size

        cleaned = mcq_text.replace(DIRECT_ANSWER_TAIL, "").strip()
        prompt = cleaned + USER_PROMPT_TOOL
        messages: list[dict] = [
            {"role": "system", "content": self.family.solver_system_tool},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                    {"type": "text", "text": prompt},
                ],
            },
        ]

        response_message = ""
        status = "success"
        num_turns = 0
        for _ in range(self.max_tool_turns + 1):
            if "</answer>" in response_message and "<answer>" in response_message:
                break
            resp = await self._client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stop=["<|im_end|>"],
                extra_body={"repetition_penalty": self.repetition_penalty},
            )
            num_turns += 1
            response_message = resp.choices[0].message.content or ""

            if START_TOKEN in response_message:
                # Parse tool call, crop, re-prompt with cropped image.
                try:
                    raw_call = response_message.split(START_TOKEN, 1)[1].split(END_TOKEN, 1)[0].strip()
                    call = _safe_parse_tool_call(raw_call)
                    # bbox_2d is in the family's grounding frame (qwen3_vl:
                    # relative 0-1000; qwen2_5_vl: absolute pixels).
                    bbox_abs = _vlm.tool_bbox_to_abs(
                        call["arguments"]["bbox_2d"], img_w, img_h, self.family
                    )
                    # crop + resize + encode is pure CPU; keep it off the loop.
                    cropped_b64 = await asyncio.to_thread(
                        _vlm.make_crop_b64, pil_img, bbox_abs, img_w, img_h, self.family
                    )
                except Exception as e:
                    # Malformed tool call: keep the assistant turn but bail with no_format
                    # so the sample contributes to the no_format counter rather than NaN.
                    messages.append({"role": "assistant", "content": response_message})
                    return SolveResult(
                        pred_letter=None,
                        raw_answer=response_message,
                        status="no_format",
                        error=f"tool_call_parse: {e}",
                        num_turns=num_turns,
                    )

                messages.append({"role": "assistant", "content": response_message})
                messages.append({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "<tool_response>"},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{cropped_b64}"}},
                        {"type": "text", "text": USER_PROMPT_TOOL},
                        {"type": "text", "text": "</tool_response>"},
                    ],
                })
                continue

            # No tool call -- expect a final answer.
            messages.append({"role": "assistant", "content": response_message})
            if "<answer>" not in response_message:
                status = "no_format"
            break
        else:
            status = "no_format"

        answer_span = _extract_answer_span(response_message)
        letter = extract_mc_letter(answer_span)
        if status == "success" and letter is None:
            status = "no_format"
        return SolveResult(
            pred_letter=letter, raw_answer=answer_span, status=status, num_turns=num_turns
        )


_BBOX_INLINE_RE = re.compile(r"\[\s*[-+0-9.,\s]+\]")


def _safe_parse_tool_call(text: str) -> dict:
    """Parse a model-emitted tool-call payload more tolerantly than ``json.loads``.

    The Qwen3-VL tool template sometimes emits trailing commas, single quotes,
    or stray newlines inside the JSON arguments. ``eval_solver.py`` uses
    ``eval()`` to side-step this; we replicate that lenience with a json/eval
    fallback while keeping the namespace empty.
    """
    try:
        return json.loads(text)
    except Exception:
        return eval(text, {"__builtins__": {}}, {})  # noqa: S307
