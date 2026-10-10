"""Build a JSONL batch-request file that asks an LLM to convert open-ended QA -> 4-choice MCQ.

Reads a parquet produced by `extract_qa_pairs.py` (columns: problem, answer, images,
category, question_id) and emits one JSON line per row:

    {"custom_id": "<row index in the input parquet>", "method": "POST",
     "url": "/v1/chat/completions",
     "body": {"model": "...", "messages": [system, user],
              "stream": true, "max_tokens": N, "thinking_budget": N}}

`custom_id` is the 0-based row index of the input parquet so LLM responses merge
back with `df.iloc[int(result["custom_id"])] = ...`.

The system / user messages come from `datasets/visual_reasoning_zero/prompt.md`,
split on the `---` line: everything above is the system prompt, everything below is
the user template with `{question}` / `{answer}` placeholders.

`problem` in the parquet is prefixed with one `<image>\\n` per image; those
placeholders are stripped before substitution so the LLM receives a clean question.

Example:
    python examples/r_zero_thinking_with_images/data/prepare_mcq_batch.py \
        --input  datasets/visual_reasoning_zero/vstar.parquet \
        --prompt datasets/visual_reasoning_zero/prompt.md \
        --model MiniMaxAI/MiniMax-M2.5 \
        --output datasets/visual_reasoning_zero/mcq_conversion_requests.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Tuple

import pandas as pd

_IMAGE_PLACEHOLDER_RE = re.compile(r"^(?:<image>\s*)+", re.MULTILINE)


def load_prompt_template(path: str) -> Tuple[str, str]:
    with open(path) as f:
        text = f.read()
    parts = re.split(r"(?m)^---\s*$\n?", text, maxsplit=1)
    if len(parts) != 2:
        raise ValueError(
            f"Expected a single `---` separator in {path} to split system/user sections."
        )
    system = parts[0].strip()
    user_tmpl = parts[1].strip()
    if "{question}" not in user_tmpl or "{answer}" not in user_tmpl:
        raise ValueError(
            f"User template in {path} must contain {{question}} and {{answer}} placeholders."
        )
    return system, user_tmpl


def strip_image_placeholders(problem: str) -> str:
    return _IMAGE_PLACEHOLDER_RE.sub("", problem).strip()


def build_request(
    *,
    custom_id: str,
    question: str,
    answer: str,
    system_prompt: str,
    user_template: str,
    model: str,
    max_tokens: int,
    thinking_budget: int,
    url: str,
    stream: bool,
) -> dict:
    user_content = user_template.replace("{question}", question).replace("{answer}", answer)
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": url,
        "body": {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "stream": stream,
            "max_tokens": max_tokens,
            "thinking_budget": thinking_budget,
        },
    }


def prepare(args: argparse.Namespace) -> None:
    system_prompt, user_template = load_prompt_template(args.prompt)

    df = pd.read_parquet(args.input, columns=["problem", "answer"])
    print(f"[mcq] read {len(df)} rows <- {args.input}")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    skipped = 0
    with open(args.output, "w") as f:
        # custom_id is the integer row index of the input parquet, so results
        # can be merged back with `df.iloc[int(result["custom_id"])] = ...`.
        for row_idx, row in enumerate(df.itertuples(index=False)):
            question = strip_image_placeholders(str(row.problem))
            answer = str(row.answer).strip()
            if not question or not answer:
                skipped += 1
                continue
            req = build_request(
                custom_id=str(row_idx),
                question=question,
                answer=answer,
                system_prompt=system_prompt,
                user_template=user_template,
                model=args.model,
                max_tokens=args.max_tokens,
                thinking_budget=args.thinking_budget,
                url=args.url,
                stream=args.stream,
            )
            f.write(json.dumps(req, ensure_ascii=False) + "\n")

    wrote = len(df) - skipped
    print(f"[mcq] wrote {wrote} requests -> {args.output}" + (f" (skipped {skipped})" if skipped else ""))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input", default="datasets/visual_reasoning_zero/deepeyes_random_3k.parquet",
                   help="Source parquet with columns problem/answer/question_id.")
    p.add_argument("--prompt", default="datasets/visual_reasoning_zero/prompt.md",
                   help="Markdown file with system prompt, `---` separator, then user template.")
    p.add_argument("--output", default="datasets/visual_reasoning_zero/mcq_conversion_requests.jsonl",
                   help="Destination JSONL path.")
    p.add_argument("--model", default="deepseek-ai/DeepSeek-R1",
                   help="Model id to put in each request body.")
    p.add_argument("--url", default="/v1/chat/completions",
                   help="Endpoint path for each batch request.")
    p.add_argument("--max-tokens", type=int, default=2048,
                   help="`max_tokens` in each request body.")
    p.add_argument("--thinking-budget", type=int, default=32768,
                   help="`thinking_budget` in each request body.")
    p.add_argument("--no-stream", dest="stream", action="store_false", default=True,
                   help="Set stream=false in the request body (default: true).")
    return p.parse_args()


def main() -> None:
    prepare(parse_args())


if __name__ == "__main__":
    main()
