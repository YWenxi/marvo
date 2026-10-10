"""Standalone inference script: Qwen2.5-VL with the image_zoom_in_tool.

Runs multi-turn "think + zoom + answer" inference against an OpenAI-compatible
endpoint (e.g. vLLM / SGLang serving a Qwen2.5-VL checkpoint). The tool
contract follows DeepEyes' V*Bench pipeline: bbox is expressed in **absolute**
pixel coordinates [x1, y1, x2, y2] over the original image, and the crop is
smart-resized with factor=28 (Qwen2.5-VL's patch size) before being fed back
to the model inside a <tool_response> turn.

References:
  - examples/visual_reasoning_zero/eval/reference/deepeyes_eval_vstar.py
  - https://github.com/Visual-Agent/DeepEyes/blob/main/eval/eval_vstar.py
  
Usage:
    python inference_thinking_with_images_qwen2_5_vl.py \
        --api_url http://127.0.0.1:30000/v1 \
        --image /root/visual-thinking-zero/datasets/vstar_bench/direct_attributes/sa_17.jpg \
        --question "What can you see in the image?"
"""

import argparse
import base64
import json
import math
import os
import re
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple

import requests
from openai import OpenAI
from PIL import Image


# ---------------------------------------------------------------------------
# Qwen2.5-VL zoom-in tool constants (match the DeepEyes V*Bench pipeline).
# ---------------------------------------------------------------------------
IMAGE_FACTOR = 28
MIN_PIXELS = 4 * 28 * 28
MAX_PIXELS = 16384 * 28 * 28

START_TOKEN = "<tool_call>"
END_TOKEN = "</tool_call>"
ANSWER_OPEN = "<answer>"
ANSWER_CLOSE = "</answer>"

SYSTEM_PROMPT = """You are a helpful assistant.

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

USER_SUFFIX = (
    "\nThink first, call **image_zoom_in_tool** if needed, then answer. "
    "Format strictly as: <think>...</think> <tool_call>...</tool_call> (if tools needed) "
    "<answer>...</answer>"
)


# ---------------------------------------------------------------------------
# Smart-resize helpers (copied from qwen-vl-utils, factor=28 for Qwen2.5-VL).
# ---------------------------------------------------------------------------
def _round_by_factor(number: float, factor: int) -> int:
    return round(number / factor) * factor


def _ceil_by_factor(number: float, factor: int) -> int:
    return math.ceil(number / factor) * factor


def _floor_by_factor(number: float, factor: int) -> int:
    return math.floor(number / factor) * factor


def smart_resize(
    height: int,
    width: int,
    factor: int = IMAGE_FACTOR,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
) -> Tuple[int, int]:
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


def clamp_bbox(
    left: float,
    top: float,
    right: float,
    bottom: float,
    img_width: int,
    img_height: int,
) -> Tuple[int, int, int, int]:
    left = max(0, int(math.floor(left)))
    top = max(0, int(math.floor(top)))
    right = min(img_width, int(math.ceil(right)))
    bottom = min(img_height, int(math.ceil(bottom)))
    return left, top, right, bottom


# ---------------------------------------------------------------------------
# Image + message helpers.
# ---------------------------------------------------------------------------
def load_image(path_or_url: str) -> Image.Image:
    if path_or_url.startswith("http://") or path_or_url.startswith("https://"):
        r = requests.get(path_or_url, timeout=30)
        r.raise_for_status()
        return Image.open(BytesIO(r.content)).convert("RGB")
    if path_or_url.startswith("file://"):
        path_or_url = path_or_url[len("file://"):]
    return Image.open(path_or_url).convert("RGB")


def encode_pil_to_base64(img: Image.Image, fmt: str = "PNG") -> str:
    buf = BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def image_content(img: Image.Image, fmt: str = "PNG") -> Dict[str, Any]:
    mime = "png" if fmt.upper() == "PNG" else "jpeg"
    b64 = encode_pil_to_base64(img, fmt=fmt)
    return {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{b64}"}}


# ---------------------------------------------------------------------------
# Tool-call extraction & execution.
# ---------------------------------------------------------------------------
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def parse_tool_call(response: str) -> Optional[Dict[str, Any]]:
    m = _TOOL_CALL_RE.search(response)
    if not m:
        return None
    raw = m.group(1).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        try:
            return eval(raw, {"__builtins__": {}}, {})  # tolerate single quotes
        except Exception:
            return None


def execute_zoom_in(
    call: Dict[str, Any],
    base_image: Image.Image,
) -> Tuple[Optional[Image.Image], str]:
    """Run the image_zoom_in_tool call against the original image.

    Qwen2.5-VL's DeepEyes contract uses absolute pixel coordinates on the
    original image, so `base_image` is always the source image (not a
    previously-cropped one).
    """
    args = call.get("arguments", {}) or {}
    bbox = args.get("bbox_2d") or args.get("bbox")
    label = args.get("label", "")

    if not bbox or len(bbox) != 4:
        return None, f"Invalid bbox_2d: {bbox!r}"

    w, h = base_image.size
    left, top, right, bottom = clamp_bbox(bbox[0], bbox[1], bbox[2], bbox[3], w, h)
    if right <= left or bottom <= top:
        return None, f"Degenerate bbox after clamping: [{left},{top},{right},{bottom}]"

    cropped = base_image.crop((left, top, right, bottom))
    new_w, new_h = smart_resize(bottom - top, right - left, factor=IMAGE_FACTOR)
    cropped = cropped.resize((new_w, new_h), resample=Image.BICUBIC)
    debug = f"label={label!r} bbox=[{left},{top},{right},{bottom}] -> {new_w}x{new_h}"
    return cropped, debug


# ---------------------------------------------------------------------------
# Inference loop.
# ---------------------------------------------------------------------------
def run_inference(
    client: OpenAI,
    model: str,
    image_paths: List[str],
    question: str,
    max_turns: int = 10,
    temperature: float = 0.0,
    max_tokens: int = 10240,
    verbose: bool = False,
) -> Dict[str, Any]:
    if len(image_paths) != 1:
        # DeepEyes' V*Bench pipeline is single-image; if given multiple, we
        # zoom relative to the first one (matching the reference).
        if verbose:
            print(f"[warn] received {len(image_paths)} images; zoom uses image 0 only.")
    base_image = load_image(image_paths[0])
    extra_images = [load_image(p) for p in image_paths[1:]]
    all_inputs = [base_image] + extra_images

    user_content: List[Dict[str, Any]] = [image_content(img) for img in all_inputs]
    user_content.append({"type": "text", "text": question + USER_SUFFIX})

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    trace: List[Dict[str, Any]] = []
    final_text = ""
    num_zoom_crops = 0

    for turn in range(max_turns):
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stop=["<|im_end|>"],
        )
        assistant_text = resp.choices[0].message.content or ""
        trace.append({"turn": turn, "assistant": assistant_text})
        if verbose:
            print(f"\n===== Turn {turn} assistant =====\n{assistant_text}\n")

        if ANSWER_CLOSE in assistant_text and ANSWER_OPEN in assistant_text:
            messages.append({"role": "assistant", "content": assistant_text})
            final_text = assistant_text.split(ANSWER_OPEN, 1)[1].split(ANSWER_CLOSE, 1)[0].strip()
            break

        call = parse_tool_call(assistant_text) if START_TOKEN in assistant_text else None
        if call is None:
            messages.append({"role": "assistant", "content": assistant_text})
            final_text = assistant_text
            break

        cropped, debug = execute_zoom_in(call, base_image)
        trace[-1]["tool_call"] = call
        trace[-1]["tool_debug"] = debug

        if cropped is None:
            tool_user = [
                {"type": "text", "text": "<tool_response>"},
                {"type": "text", "text": f"Tool error: {debug}. Please revise and continue."},
                {"type": "text", "text": USER_SUFFIX.strip()},
                {"type": "text", "text": "</tool_response>"},
            ]
        else:
            num_zoom_crops += 1
            tool_user = [
                {"type": "text", "text": "<tool_response>"},
                image_content(cropped),
                {"type": "text", "text": USER_SUFFIX.strip()},
                {"type": "text", "text": "</tool_response>"},
            ]

        messages.append({"role": "assistant", "content": assistant_text})
        messages.append({"role": "user", "content": tool_user})
    else:
        # Loop exhausted without <answer>; surface the last assistant message.
        final_text = trace[-1]["assistant"] if trace else ""

    return {
        "answer": final_text,
        "turns": len(trace),
        "trace": trace,
        "num_zoom_crops": num_zoom_crops,
    }


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--image", action="append", required=True,
                   help="Image path or URL. Repeat to pass multiple images (zoom uses the first).")
    p.add_argument("--question", required=True, help="User question about the image(s).")
    p.add_argument("--api_url", default=os.environ.get("OPENAI_BASE_URL", "http://localhost:30000/v1"))
    p.add_argument("--api_key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    p.add_argument("--model_name", default=None,
                   help="Served model id. If omitted, the first model from /models is used.")
    p.add_argument("--max_turns", type=int, default=10)
    p.add_argument("--max_tokens", type=int, default=10240)
    p.add_argument("--temperature", "-t", type=float, default=0.0)
    p.add_argument("--output", default=None, help="Optional JSON path to dump the full trace.")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    client = OpenAI(api_key=args.api_key, base_url=args.api_url)

    model = args.model_name
    if model is None:
        resp = requests.get(f"{args.api_url.rstrip('/')}/models",
                            headers={"Authorization": f"Bearer {args.api_key}"}, timeout=30)
        resp.raise_for_status()
        model = resp.json()["data"][0]["id"]

    result = run_inference(
        client=client,
        model=model,
        image_paths=args.image,
        question=args.question,
        max_turns=args.max_turns,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        verbose=args.verbose,
    )

    print("\n===== Final answer =====")
    print(result["answer"])
    print(f"\n(turns={result['turns']}, zoom_crops={result['num_zoom_crops']})")

    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
