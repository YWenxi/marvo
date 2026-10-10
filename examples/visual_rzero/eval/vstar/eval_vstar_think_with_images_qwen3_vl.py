"""Proper V* bench eval for Qwen3-VL with thinking-with-images inference.

Sibling of ``eval_vstar_think_with_images_qwen2_5_vl.py`` adapted for the
Qwen3-VL series. The main differences:

* Qwen3-VL emits zoom-in bboxes in *relative* coordinates (normalized to a
  0-1000 scale per axis); we convert back to absolute pixel coordinates
  before cropping.
* Smart-resize uses ``factor=32`` (vs. 28 for Qwen2.5-VL), with
  ``max_pixels=12845056`` and a per-crop ``min_pixels=256*32*32``.
* Bboxes are passed through ``maybe_resize_bbox`` so that crops smaller than
  32x32 are expanded around their center, matching the official
  ``qwen_agent`` ``image_zoom_in_tool`` (see
  ``../reference/qwen_agent_image_zoom_in_tool.py``).
* The tool schema exposes the ``img_idx`` field used by Qwen3-VL.
"""

import os
import json
import re
import multiprocessing

multiprocessing.set_start_method('spawn', force=True)
import argparse
import math
from io import BytesIO
from math import ceil, floor
from PIL import Image
import base64
from openai import OpenAI
import requests
from tqdm import tqdm


parser = argparse.ArgumentParser()
parser.add_argument('--model_name', type=str, default='qwen', help='Model name for result save')
parser.add_argument('--api_key', type=str, default='EMPTY', help='API key')
parser.add_argument('--api_url', type=str, default='http://127.0.0.1:30000/v1', help='API URL')
parser.add_argument('--vstar_bench_path', type=str, default=None, help='Path to the V* benchmark')
parser.add_argument('--save_path', type=str, default=None, help='Path to save the results')
parser.add_argument('--eval_model_name', type=str, default=None, help='Model name for evaluation')
parser.add_argument('--temperature', type=float, default=0.0, help='Temperature')
parser.add_argument('--repetition_penalty', type=float, default=1.05, help='Repetition penalty')
parser.add_argument('--num_workers', type=int, default=8)
args = parser.parse_args()


openai_api_key = args.api_key
openai_api_base = args.api_url

client = OpenAI(
    api_key=openai_api_key,
    base_url=openai_api_base,
)
if args.eval_model_name is None:
    response = requests.get(f"{openai_api_base}/models")
    models = response.json()
    eval_model_name = models['data'][0]['id']
else:
    eval_model_name = args.eval_model_name

vstar_bench_path = args.vstar_bench_path
save_path = args.save_path
save_path = os.path.join(save_path, args.model_name)
os.makedirs(save_path, exist_ok=True)

IMAGE_FACTOR = 32
MIN_PIXELS = 56 * 56
MAX_PIXELS = 12845056
CROP_MIN_PIXELS = 256 * 32 * 32

# instruction_prompt_system = """You are a helpful assistant.

# # Tools
# You may call one or more functions to assist with the user query.
# You are provided with function signatures within <tools></tools> XML tags:
# <tools>
# {"type":"function","function":{"name":"image_zoom_in_tool","description":"Zoom in on a specific region of an image by cropping it based on a bounding box (bbox) and an optional object label.","parameters":{"type":"object","properties":{"bbox_2d":{"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4,"description":"The bounding box of the region to zoom in, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner."},"label":{"type":"string","description":"The name or label of the object in the specified bounding box."},"img_idx":{"type":"number","description":"The index of the zoomed-in image (starting from 0)."}},"required":["bbox_2d","label","img_idx"]}}}
# </tools>

# # How to call a tool
# Return a json object with function name and arguments within <tool_call></tool_call> XML tags:
# <tool_call>
# {"name": <function-name>, "arguments": <args-json-object>}
# </tool_call>

# **Example**:
# <tool_call>
# {"name": "image_zoom_in_tool", "arguments": {"bbox_2d": [10, 20, 100, 200], "label": "the apple on the desk", "img_idx": 0}}
# </tool_call>"""

# evaluation prompt from qwen3-vl report
instruction_prompt_system = """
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
{ "type":"function", "function": {"name": "image_zoom_in_tool", "description": "Zoom in on a specific region of an image by cropping it based on a bounding box (bbox) and an optional object label", "arguments": {"type": "object", "properties": {"bbox_2d": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4, "description": "The bounding box of the region to zoom in, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner"}, "label": {"type": "string", "description": "The name or label of the object in the specified bounding box"}, "img_idx": {"type": "number", "description": "The index of the zoomed-in image (starting from 0)"}}, "required": ["bbox_2d", "label", "img_idx"]}}}
</tools>

For each function call, return a JSON object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>
"""

USER_PROMPT_V2 = "\nThink first, call **image_zoom_in_tool** if needed, then answer. Format strictly as:  <think>...</think>  <tool_call>...</tool_call> (if tools needed)  <answer>...</answer> "

start_token = "<tool_call>"
end_token = "</tool_call>"

# Matches "(A) rubber" / "(B) cotton" etc. from the test_questions.jsonl text.
CHOICE_LINE_RE = re.compile(r"\(([A-Z])\)\s*([^\n]+)")

# V* test_questions.jsonl appends this LMMs-Eval-style instruction, which
# conflicts with USER_PROMPT_V2's request for <think>/<tool_call>/<answer>
# tags and pushes small models toward bare-letter answers + degenerate loops.
DIRECT_ANSWER_TAIL = "Answer with the option's letter from the given choices directly."


def encode_image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def encode_pil_image_to_base64(pil_image):
    buffered = BytesIO()
    pil_image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
    return img_str


# Smart resize / bbox handling ported from qwen_agent's image_zoom_in_tool
# (see ../reference/qwen_agent_image_zoom_in_tool.py). Qwen3-VL uses
# factor=32 and validates the bbox to be at least 32x32.
def round_by_factor(number: int, factor: int) -> int:
    return round(number / factor) * factor


def ceil_by_factor(number: int, factor: int) -> int:
    return math.ceil(number / factor) * factor


def floor_by_factor(number: int, factor: int) -> int:
    return math.floor(number / factor) * factor


def smart_resize(
    height: int, width: int, factor: int = IMAGE_FACTOR, min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS
) -> tuple[int, int]:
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


def process(worker_arg):
    entry, bench_path = worker_arg
    img_rel = entry['image']
    img_path = os.path.join(bench_path, img_rel)

    question_text = entry['text']
    label = entry['label']
    choices = {m.group(1): m.group(2).strip() for m in CHOICE_LINE_RE.finditer(question_text)}
    gold_text = choices.get(label, '')

    cleaned_question = question_text.replace(DIRECT_ANSWER_TAIL, '').strip()
    prompt = cleaned_question + USER_PROMPT_V2
    pil_img = Image.open(img_path)
    img_width, img_height = pil_img.size
    base64_image = encode_image_to_base64(img_path)

    messages = [
        {
            "role": "system",
            "content": instruction_prompt_system,
        },
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    print_messages = [
        {
            "role": "system",
            "content": instruction_prompt_system,
        },
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"}},
                {"type": "text", "text": prompt},
            ],
        }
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
                "temperature": args.temperature,
                "max_tokens": 10240,
                "stop": ["<|im_end|>\n".strip()],
                # repetition_penalty is an sglang/vLLM extra; harmless for
                # OpenAI servers that reject unknown kwargs only via strict
                # mode. Guards against the small-model degenerate loop where
                # "The correct answer is (B)." repeats to max_tokens.
                "extra_body": {"repetition_penalty": args.repetition_penalty},
            }
            response = client.chat.completions.create(**params)
            response_message = response.choices[0].message.content

            if start_token in response_message:
                action_list = response_message.split(start_token)[1].split(end_token)[0].strip()
                action_list = eval(action_list)

                bbox_list = []
                cropped_pil_image_content_list = []

                # Qwen3-VL emits relative coordinates on a 0-1000 scale; convert
                # to absolute pixel coordinates before cropping.
                rel_bbox = action_list['arguments']['bbox_2d']
                rel_x1, rel_y1, rel_x2, rel_y2 = rel_bbox
                abs_x1 = rel_x1 / 1000. * img_width
                abs_y1 = rel_y1 / 1000. * img_height
                abs_x2 = rel_x2 / 1000. * img_width
                abs_y2 = rel_y2 / 1000. * img_height
                left, top, right, bottom = maybe_resize_bbox(
                    abs_x1, abs_y1, abs_x2, abs_y2, img_width, img_height
                )

                cropped_image = pil_img.crop((left, top, right, bottom))
                new_w, new_h = smart_resize(
                    (right - left), (bottom - top), factor=IMAGE_FACTOR, min_pixels=CROP_MIN_PIXELS
                )
                cropped_image = cropped_image.resize((new_w, new_h), resample=Image.BICUBIC)
                cropped_pil_image = encode_pil_image_to_base64(cropped_image)
                bbox_list.append(rel_bbox)
                cropped_pil_image_content = {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{cropped_pil_image}"}}
                cropped_pil_image_content_list.append(cropped_pil_image_content)

                if len(bbox_list) == 1:
                    bbox_list = bbox_list[0]
                user_msg = USER_PROMPT_V2

                content_f = []
                content_f.append({"type": "text", "text": "<tool_response>"})
                for cropped_pil_image_content in cropped_pil_image_content_list:
                    content_f.append(cropped_pil_image_content)
                content_f.append({"type": "text", "text": user_msg})
                content_f.append({"type": "text", "text": "</tool_response>"})

                _message = [
                    {
                        "role": "assistant",
                        "content": response_message,
                    },
                    {
                        "role": "user",
                        "content": content_f,
                    }
                ]
                chat_message.extend(_message)

                p_message = [
                    {
                        "role": "assistant",
                        "content": response_message,
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"}},
                            {"type": "text", "text": user_msg},
                        ],
                    }
                ]
                print_messages.extend(p_message)
            else:
                p_message = [
                    {
                        "role": "assistant",
                        "content": response_message,
                    }
                ]
                print_messages.extend(p_message)
                # No tool call AND no <answer> tag: the model has misformatted
                # the response. Retrying would re-send the same chat_message
                # and (under near-greedy decoding) yield the same garbage.
                # Bail out and let the caller treat this as a no-format result.
                if '<answer>' not in response_message:
                    status = 'no_format'
                    break

            try_count += 1
    except Exception as e:
        print(f"Error!!!!", e)
        status = 'error'

    if '</answer>' in response_message and '<answer>' in response_message:
        output_text = response_message.split('<answer>')[1].split('</answer>')[0].strip()
    else:
        output_text = response_message

    return {
        'image': img_rel,
        'question_id': entry['question_id'],
        'question': question_text,
        'label': label,
        'answer': gold_text,
        'pred_ans': output_text,
        'pred_output': print_messages,
        'status': status,
    }


if __name__ == "__main__":
    test_questions_path = os.path.join(vstar_bench_path, 'test_questions.jsonl')
    entries_by_category: dict[str, list[dict]] = {}
    with open(test_questions_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            entries_by_category.setdefault(entry['category'], []).append(entry)

    for test_type, entries in entries_by_category.items():
        save_name = f"result_{test_type}_{args.model_name}_thinking_with_images.jsonl"
        worker_args = [(entry, vstar_bench_path) for entry in entries]

        save_json = []
        pool = multiprocessing.Pool(processes=args.num_workers)
        with tqdm(total=len(worker_args), desc=f"Processing V* {test_type}") as pbar:
            for result in pool.imap(process, worker_args):
                if result is not None:
                    save_json.append(result)
                    pbar.update(1)
        pool.close()
        pool.join()

        with open(os.path.join(save_path, save_name), 'w') as f:
            for item in save_json:
                f.write(json.dumps(item) + '\n')
