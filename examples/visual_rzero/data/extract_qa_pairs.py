"""Randomly sample QA pairs from DeepEyes parquet shards into a single vstar-format parquet.

Output schema matches `datasets/visual_reasoning_zero/vstar.parquet`:
    - problem     : str, question text prefixed with one `<image>` per image
    - answer      : str, ground-truth label
    - images      : list[str], `data:image/png;base64,...` URLs
    - category    : str, source shard tag (e.g., "vstar", "thinklite_eureka", "chart")
    - question_id : str, `"{shard_tag}_{index}"` to avoid collisions across shards

Per-shard sample counts are configurable. Pass `--shard PATH:N` once per shard;
N<=0 or N>=len(shard) keeps all rows.

Example:
    python examples/r_zero_thinking_with_images/data/extract_qa_pairs.py \
        --input-dir datasets/DeepEyes-Datasets-47k \
        --output    datasets/visual_reasoning_zero/deepeyes_random_3k.parquet \
        --shard data_0.1.2_visual_toolbox_v2.parquet:1200 \
        --shard data_v0.8_visual_toolbox_v2.parquet:1200 \
        --shard data_thinklite_reasoning_acc.parquet:600 \
        --seed 0
"""

from __future__ import annotations

import argparse
import os
from typing import List, Tuple

import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

from prepare_data import _coerce_image, _format_problem


def _parse_shard_spec(spec: str) -> Tuple[str, int]:
    if ":" not in spec:
        raise argparse.ArgumentTypeError(
            f"--shard expects 'FILENAME:N', got {spec!r}"
        )
    name, n = spec.rsplit(":", 1)
    return name, int(n)


def _row_to_vstar_record(row, row_pos: int, shard_tag: str) -> dict:
    images = [_coerce_image(e) for e in row["images"]]

    extra = row["extra_info"] if isinstance(row["extra_info"], dict) else {}
    question = extra.get("question")
    if not question:
        for msg in row["prompt"]:
            if msg.get("role") == "user":
                question = msg.get("content", "")
                break

    answer = row["reward_model"]["ground_truth"]
    category = str(row.get("data_source") or shard_tag)

    return {
        "problem": _format_problem(str(question), len(images)),
        "answer": str(answer),
        "images": images,
        "category": category,
        "question_id": f"{shard_tag}_{row_pos}",
    }


def _shard_tag(filename: str) -> str:
    base = os.path.splitext(os.path.basename(filename))[0]
    for prefix in ("data_",):
        if base.startswith(prefix):
            base = base[len(prefix):]
    return base


def extract(input_dir: str, output_path: str, shards: List[Tuple[str, int]], seed: int) -> None:
    frames: List[pd.DataFrame] = []
    for i, (filename, n) in enumerate(shards):
        src = os.path.join(input_dir, filename)
        print(f"[extract] reading {src}")
        raw = pq.read_table(src).to_pandas()
        tag = _shard_tag(filename)

        total_rows = len(raw)
        if n > 0 and total_rows > n:
            raw = raw.sample(n=n, random_state=seed + i)
            print(f"[extract]   sampled {len(raw)} / {total_rows} rows")
        else:
            print(f"[extract]   keeping all {total_rows} rows")

        # `row_pos` is the row's position in the source shard — preserved by sample()
        # and guaranteed unique even when `extra_info['index']` is not.
        records = [
            _row_to_vstar_record(row, int(row_pos), tag)
            for row_pos, row in tqdm(raw.iterrows(), total=len(raw), desc=tag)
        ]
        frames.append(pd.DataFrame(records))

    out = pd.concat(frames, ignore_index=True)
    out = out.sample(frac=1.0, random_state=seed + len(shards)).reset_index(drop=True)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    out.to_parquet(output_path, index=False)

    per_tag = out["question_id"].map(lambda s: s.rsplit("_", 1)[0]).value_counts().to_dict()
    print(f"[extract] wrote {len(out)} rows -> {output_path}")
    print(f"[extract]   per-shard: {per_tag}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input-dir", default="datasets/DeepEyes-Datasets-47k",
                   help="Directory containing DeepEyes parquet shards.")
    p.add_argument("--output", default="datasets/visual_reasoning_zero/deepeyes_random.parquet",
                   help="Destination parquet path.")
    p.add_argument(
        "--shard",
        dest="shards",
        type=_parse_shard_spec,
        action="append",
        default=None,
        help="Per-shard spec 'FILENAME:N'. Repeat for each shard. "
             "N<=0 keeps all rows. Defaults to 500 per shard for the three DeepEyes shards.",
    )
    p.add_argument("--seed", type=int, default=0, help="Sampling seed.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    shards = args.shards or [
        ("data_0.1.2_visual_toolbox_v2.parquet", 500),
        ("data_v0.8_visual_toolbox_v2.parquet", 500),
        ("data_thinklite_reasoning_acc.parquet", 500),
    ]
    extract(args.input_dir, args.output, shards, args.seed)


if __name__ == "__main__":
    main()
