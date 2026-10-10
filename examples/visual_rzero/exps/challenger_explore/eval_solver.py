"""Solver inference for Challenger-generated MCQs.

Reads a JSONL of MCQs in V* ``test_questions.jsonl`` schema
(``{image, text, label, category, question_id}``), then runs the Solver
``n`` times in tool mode (``image_zoom_in_tool`` available) and ``n`` times
in direct mode (no tools). Writes two JSONL files
(``solver_responses_tool.jsonl`` and ``solver_responses_direct.jsonl``) that
``compute_metrics.py`` consumes to score the four Challenger metrics.

Tool-mode chat loop (smart_resize / maybe_resize_bbox / coordinate
unscaling) is copied from
``examples/visual_rzero/eval/vstar/eval_vstar_think_with_images_qwen3_vl.py``;
direct-mode single-shot is copied from
``examples/visual_rzero/eval/vstar/eval_vstar_direct_qwenvl.py``. Temperature
is exposed as a CLI flag (the source scripts hard-code 0.0) so that ``n``
samples can diverge.

``--model_family`` selects the served Solver's family (default qwen3_vl,
which is byte/behavior-identical to the original single-family version of
this script): it picks the tool system prompt, the bbox_2d coordinate
convention, and the crop smart-resize parameters via
``examples.visual_rzero.exps.vlm_family``.
"""

import argparse
import base64
import json
import math
import multiprocessing
import os
import re
from io import BytesIO
from math import ceil, floor

import requests
from openai import OpenAI
from PIL import Image
from tqdm import tqdm

from examples.visual_rzero.exps import vlm_family as _vlm

multiprocessing.set_start_method('spawn', force=True)


parser = argparse.ArgumentParser()
parser.add_argument('--model_name', type=str, default='qwen', help='Model name for result save')
parser.add_argument('--api_key', type=str, default='EMPTY', help='API key')
parser.add_argument('--api_url', type=str, default='http://127.0.0.1:30000/v1', help='API URL')
parser.add_argument('--questions_path', type=str, required=True,
                    help='JSONL of MCQs (V* test_questions.jsonl schema).')
parser.add_argument('--image_root', type=str, required=True,
                    help='Directory used to resolve entry["image"] relative paths.')
parser.add_argument('--save_path', type=str, required=True,
                    help='Output directory; writes solver_responses_{tool,direct}.jsonl.')
parser.add_argument('--eval_model_name', type=str, default=None,
                    help='Model id served by --api_url (autodetected if omitted).')
parser.add_argument('--temperature', type=float, default=0.0,
                    help='Sampling temperature (0 = greedy). Set >0 to make the n '
                         'samples per question diverge for the uncertainty/margin metrics.')
parser.add_argument('--repetition_penalty', type=float, default=1.05)
parser.add_argument('--n_samples', type=int, default=8,
                    help='Number of solver samples per mode per question.')
parser.add_argument('--modes', type=str, default='both', choices=['tool', 'direct', 'both'])
parser.add_argument('--num_workers', type=int, default=32)
parser.add_argument('--model_family', type=str, default='qwen3_vl',
                    choices=sorted(_vlm.FAMILIES),
                    help='Served Solver model family: picks the tool system prompt, '
                         'bbox coordinate convention, and crop resize parameters.')
args = parser.parse_args()

FAMILY = _vlm.get_family(args.model_family)


client = OpenAI(api_key=args.api_key, base_url=args.api_url)
if args.eval_model_name is None:
    response = requests.get(f"{args.api_url}/models")
    eval_model_name = response.json()['data'][0]['id']
else:
    eval_model_name = args.eval_model_name

save_path = os.path.join(args.save_path, args.model_name)
os.makedirs(save_path, exist_ok=True)


# --- Qwen3-VL constants (factor=32; see eval_vstar_think_with_images_qwen3_vl.py) ---
IMAGE_FACTOR = 32
MIN_PIXELS = 56 * 56
MAX_PIXELS = 12845056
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
    "\nThink first, then select the correct answer from the options above. Format strictly as:  <think>...</think>  <answer>...</answer> "
)

START_TOKEN = "<tool_call>"
END_TOKEN = "</tool_call>"

# Conflicts with the structured-output prompt; strip if the upstream V*-style
# tail leaks into the challenger MCQ text.
DIRECT_ANSWER_TAIL = "Answer with the option's letter from the given choices directly."


def encode_image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def encode_pil_image_to_base64(pil_image):
    buffered = BytesIO()
    pil_image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode('utf-8')


def round_by_factor(number: int, factor: int) -> int:
    return round(number / factor) * factor


def ceil_by_factor(number: int, factor: int) -> int:
    return math.ceil(number / factor) * factor


def floor_by_factor(number: int, factor: int) -> int:
    return math.floor(number / factor) * factor


def smart_resize(height, width, factor=IMAGE_FACTOR, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS):
    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = floor_by_factor(height / beta, factor)
        w_bar = floor_by_factor(width / beta, factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


def maybe_resize_bbox(left, top, right, bottom, img_width, img_height):
    """Clamp bbox to image bounds and expand around center if smaller than 32x32."""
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
        new_half_height = ceil(height * ratio * 0.5)
        new_half_width = ceil(width * ratio * 0.5)
        new_left = floor(center_x - new_half_width)
        new_right = ceil(center_x + new_half_width)
        new_top = floor(center_y - new_half_height)
        new_bottom = ceil(center_y + new_half_height)

        new_left = max(0, new_left)
        new_top = max(0, new_top)
        new_right = min(img_width, new_right)
        new_bottom = min(img_height, new_bottom)

        new_height = new_bottom - new_top
        new_width = new_right - new_left

        if new_height > 32 and new_width > 32:
            return [new_left, new_top, new_right, new_bottom]
    return [left, top, right, bottom]


def _extract_answer_span(response_message: str) -> str:
    if '</answer>' in response_message and '<answer>' in response_message:
        return response_message.split('<answer>')[1].split('</answer>')[0].strip()
    return response_message


def process_tool(worker_arg):
    entry, sample_idx, image_root, temperature, repetition_penalty = worker_arg
    img_rel = entry['image']
    img_path = os.path.join(image_root, img_rel)
    label = entry.get('label', '')

    cleaned_question = entry['text'].replace(DIRECT_ANSWER_TAIL, '').strip()
    prompt = cleaned_question + USER_PROMPT_TOOL
    pil_img = Image.open(img_path)
    img_width, img_height = pil_img.size
    base64_image = encode_image_to_base64(img_path)

    messages = [
        {"role": "system", "content": FAMILY.solver_system_tool},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
                {"type": "text", "text": prompt},
            ],
        },
    ]
    print_messages = [
        {"role": "system", "content": FAMILY.solver_system_tool},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"}},
                {"type": "text", "text": prompt},
            ],
        },
    ]

    chat_message = messages
    response_message = ""
    status = 'success'
    try_count = 0

    try:
        while '</answer>' not in response_message:
            if '</answer>' in response_message and '<answer>' in response_message:
                break
            if try_count > 10:
                break

            params = {
                "model": eval_model_name,
                "messages": chat_message,
                "temperature": temperature,
                "max_tokens": 10240,
                "stop": ["<|im_end|>\n".strip()],
                "extra_body": {"repetition_penalty": repetition_penalty},
            }
            response = client.chat.completions.create(**params)
            response_message = response.choices[0].message.content

            if START_TOKEN in response_message:
                action_list = response_message.split(START_TOKEN)[1].split(END_TOKEN)[0].strip()
                action_list = eval(action_list)

                # bbox_2d is in the family's grounding frame (qwen3_vl:
                # relative 0-1000; qwen2_5_vl: absolute pixels).
                abs_x1, abs_y1, abs_x2, abs_y2 = _vlm.tool_bbox_to_abs(
                    action_list['arguments']['bbox_2d'], img_width, img_height, FAMILY
                )
                if FAMILY.clamp_zoom_bbox:
                    # qwen3_vl: this module's original clamp+expand, kept verbatim
                    # (its non-expanded branch passes FLOAT coords through to
                    # PIL.crop, unlike vlm_family's int-cast variant -- preserved
                    # exactly so the qwen3 eval path is byte-identical).
                    left, top, right, bottom = maybe_resize_bbox(
                        abs_x1, abs_y1, abs_x2, abs_y2, img_width, img_height
                    )
                else:
                    # qwen2_5_vl: raw coords, no clamping (mirrors the qwen2.5 eval).
                    left, top, right, bottom = abs_x1, abs_y1, abs_x2, abs_y2

                cropped_image = pil_img.crop((left, top, right, bottom))
                new_w, new_h = smart_resize(
                    (right - left), (bottom - top), factor=FAMILY.image_factor,
                    min_pixels=FAMILY.crop_min_pixels, max_pixels=FAMILY.max_pixels,
                )
                cropped_image = cropped_image.resize((new_w, new_h), resample=Image.BICUBIC)
                cropped_pil_image = encode_pil_image_to_base64(cropped_image)
                cropped_content = {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{cropped_pil_image}"},
                }

                content_f = [
                    {"type": "text", "text": "<tool_response>"},
                    cropped_content,
                    {"type": "text", "text": USER_PROMPT_TOOL},
                    {"type": "text", "text": "</tool_response>"},
                ]
                chat_message.extend([
                    {"role": "assistant", "content": response_message},
                    {"role": "user", "content": content_f},
                ])
                print_messages.extend([
                    {"role": "assistant", "content": response_message},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"}},
                            {"type": "text", "text": USER_PROMPT_TOOL},
                        ],
                    },
                ])
            else:
                print_messages.append({"role": "assistant", "content": response_message})
                if '<answer>' not in response_message:
                    status = 'no_format'
                    break

            try_count += 1
    except Exception as e:
        print(f"Error (tool, qid={entry.get('question_id')}, idx={sample_idx}):", e)
        status = 'error'

    return {
        'question_id': entry['question_id'],
        'category': entry.get('category', ''),
        'image': img_rel,
        'label': label,
        'mode': 'tool',
        'sample_idx': sample_idx,
        'pred_ans': _extract_answer_span(response_message),
        'pred_output': print_messages,
        'status': status,
    }


def process_direct(worker_arg):
    entry, sample_idx, image_root, temperature, repetition_penalty = worker_arg
    img_rel = entry['image']
    img_path = os.path.join(image_root, img_rel)
    label = entry.get('label', '')

    cleaned_question = entry['text'].replace(DIRECT_ANSWER_TAIL, '').strip()
    prompt = cleaned_question + USER_PROMPT_DIRECT
    base64_image = encode_image_to_base64(img_path)

    messages = [
        {"role": "system", "content": INSTRUCTION_PROMPT_SYSTEM_DIRECT},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
                {"type": "text", "text": prompt},
            ],
        },
    ]
    print_messages = [
        {"role": "system", "content": INSTRUCTION_PROMPT_SYSTEM_DIRECT},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"}},
                {"type": "text", "text": prompt},
            ],
        },
    ]

    response_message = ""
    status = 'success'
    try:
        params = {
            "model": eval_model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 10240,
            "stop": ["<|im_end|>\n".strip()],
            "extra_body": {"repetition_penalty": repetition_penalty},
        }
        response = client.chat.completions.create(**params)
        response_message = response.choices[0].message.content
        print_messages.append({"role": "assistant", "content": response_message})
    except Exception as e:
        print(f"Error (direct, qid={entry.get('question_id')}, idx={sample_idx}):", e)
        status = 'error'

    return {
        'question_id': entry['question_id'],
        'category': entry.get('category', ''),
        'image': img_rel,
        'label': label,
        'mode': 'direct',
        'sample_idx': sample_idx,
        'pred_ans': _extract_answer_span(response_message),
        'pred_output': print_messages,
        'status': status,
    }


def _load_entries(path: str) -> list[dict]:
    entries = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    return entries


def _run_mode(mode: str, entries: list[dict]) -> None:
    process_fn = process_tool if mode == 'tool' else process_direct
    worker_args = [
        (entry, sample_idx, args.image_root, args.temperature, args.repetition_penalty)
        for entry in entries
        for sample_idx in range(args.n_samples)
    ]
    out_path = os.path.join(save_path, f"solver_responses_{mode}.jsonl")
    with multiprocessing.Pool(processes=args.num_workers) as pool, \
            open(out_path, 'w') as f, \
            tqdm(total=len(worker_args), desc=f"Solver {mode} (n={args.n_samples})") as pbar:
        for result in pool.imap_unordered(process_fn, worker_args):
            f.write(json.dumps(result) + '\n')
            f.flush()
            pbar.update(1)
    print(f"[eval_solver] wrote {len(worker_args)} {mode} responses -> {out_path}")


if __name__ == "__main__":
    entries = _load_entries(args.questions_path)
    print(f"[eval_solver] loaded {len(entries)} questions <- {args.questions_path}")

    modes = ['tool', 'direct'] if args.modes == 'both' else [args.modes]
    for mode in modes:
        _run_mode(mode, entries)
