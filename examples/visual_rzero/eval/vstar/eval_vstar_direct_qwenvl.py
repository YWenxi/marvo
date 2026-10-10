"""Direct-answer V* bench eval (no tool use).

Sibling of :mod:`eval_vstar`, same CLI and same record schema so results can be
scored by the same ``check_multiple_choices.py``. The only differences:

* The system prompt does not expose the ``image_zoom_in_tool`` function.
* The user prompt does not request ``<tool_call>`` formatting.
* Inference is a single completion call (no zoom/crop/retry loop).
"""

import os
import json
import re
import multiprocessing
multiprocessing.set_start_method('spawn', force=True)
import argparse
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

instruction_prompt_system = "You are a helpful assistant."
USER_PROMPT_DIRECT = "\nThink first, then answer. Format strictly as:  <think>...</think>  <answer>...</answer> "

# Matches "(A) rubber" / "(B) cotton" etc. from the test_questions.jsonl text.
CHOICE_LINE_RE = re.compile(r"\(([A-Z])\)\s*([^\n]+)")


def encode_image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def process(worker_arg):
    entry, bench_path = worker_arg
    img_rel = entry['image']
    img_path = os.path.join(bench_path, img_rel)

    question_text = entry['text']
    label = entry['label']
    choices = {m.group(1): m.group(2).strip() for m in CHOICE_LINE_RE.finditer(question_text)}
    gold_text = choices.get(label, '')

    prompt = question_text + USER_PROMPT_DIRECT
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

    response_message = ""
    status = 'success'
    try:
        params = {
            "model": eval_model_name,
            "messages": messages,
            "temperature": args.temperature,
            "max_tokens": 10240,
            "stop": ["<|im_end|>\n".strip()],
            "extra_body": {"repetition_penalty": args.repetition_penalty},
        }
        response = client.chat.completions.create(**params)
        response_message = response.choices[0].message.content
        print_messages.append({"role": "assistant", "content": response_message})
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
        save_name = f"result_{test_type}_{args.model_name}_direct_answer.jsonl"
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
