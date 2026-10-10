"""Prepare a DeepEyes or V*Bench parquet file for slime (one dataset per invocation).

Output schema mirrors `examples/geo3k_vlm` (`chenhegu/geo3k_imgurl`):
    - problem : str, question text prefixed with one `<image>` placeholder per image
    - answer  : str, ground-truth label (passed to the reward model as `--label-key answer`)
    - images  : list[str], each entry is a `data:image/png;base64,...` URL

Slime's Dataset loader (`slime/utils/data.py::_build_messages`) substitutes each
`<image>` placeholder with the next image from the `images` list when the script
is launched with `--multimodal-keys '{"image": "images"}'`, so this schema plugs
straight into `run_geo3k_vlm.sh` with `--input-key problem --label-key answer`.

We use DeepEyes as the training set and V*Bench as the evaluation set.

Examples:
    # Training set (DeepEyes -> train.parquet)
    python examples/visual_reasoning_zero/data/prepare_data.py deepeyes \
        --input-dir datasets/DeepEyes-Datasets-47k \
        --output    datasets/visual_reasoning_zero/train.parquet

    # Tiny balanced train set: math (thinklite) + yes/no (v0.1.2) + ChartQA (v0.8)
    python examples/visual_reasoning_zero/data/prepare_data.py tiny \
        --input-dir datasets/DeepEyes-Datasets-47k \
        --output    datasets/visual_reasoning_zero/train_tiny.parquet \
        --num-math 600 --num-yesno 1200 --num-chartqa 600

    # Eval set (V*Bench -> test.parquet)
    python examples/r_zero_thinking_with_images/data/prepare_data.py vstar \
        --input-dir datasets/vstar_bench \
        --output    datasets/visual_reasoning_zero/test.parquet
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
from typing import Iterable, List, Optional

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm


def _pil_to_data_url(image: Image.Image) -> str:
    if image.mode != "RGB":
        image = image.convert("RGB")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def _coerce_image(entry) -> str:
    """Accept a PIL image, raw bytes, `{"bytes": ...}` dict, data URL, or path; return a data URL."""
    if isinstance(entry, Image.Image):
        return _pil_to_data_url(entry)
    if isinstance(entry, dict) and entry.get("bytes") is not None:
        return _pil_to_data_url(Image.open(io.BytesIO(entry["bytes"])))
    if isinstance(entry, (bytes, bytearray)):
        return _pil_to_data_url(Image.open(io.BytesIO(entry)))
    if isinstance(entry, str):
        if entry.startswith("data:"):
            return entry
        return _pil_to_data_url(Image.open(entry))
    raise TypeError(f"Unsupported image entry type: {type(entry)!r}")


def _format_problem(question: str, num_images: int) -> str:
    return ("<image>\n" * num_images) + question.strip()


def _row_to_record(row) -> dict:
    images = [_coerce_image(e) for e in row["images"]]
    extra = row["extra_info"] if isinstance(row["extra_info"], dict) else {}
    question = extra.get("question")
    if not question:
        for msg in row["prompt"]:
            if msg.get("role") == "user":
                question = msg.get("content", "")
                break
    answer = row["reward_model"]["ground_truth"]
    return {
        "problem": _format_problem(str(question), len(images)),
        "answer": str(answer),
        "images": images,
        "data_source": row.get("data_source"),
        "ability": row.get("ability"),
    }


def _shard_to_records(src: str, desc: str, df: Optional[pd.DataFrame] = None) -> List[dict]:
    if df is None:
        print(f"[deepeyes] reading {src}")
        df = pq.read_table(src).to_pandas()
    return [_row_to_record(row) for _, row in tqdm(df.iterrows(), total=len(df), desc=desc)]


def prepare_deepeyes(input_dir: str, shards: Iterable[str], output_path: str) -> None:
    frames: List[pd.DataFrame] = []
    for shard in shards:
        src = os.path.join(input_dir, shard)
        frames.append(pd.DataFrame(_shard_to_records(src, shard)))

    out = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    out.to_parquet(output_path, index=False)
    print(f"[deepeyes] wrote {len(out)} rows -> {output_path}")


def _answer_is_yesno(row) -> bool:
    gt = row["reward_model"]["ground_truth"]
    # return str(gt).strip().strip(".").lower() in {"yes", "no"}
    # return ("yes" in str(gt).strip().strip(".").lower()) or ("no" in str(gt).strip().strip(".").lower())
    gt = str(gt).strip().lower()
    return gt.startswith("yes") or gt.startswith("no")


def prepare_tiny(
    input_dir: str,
    output_path: str,
    num_math: int,
    num_yesno: int,
    num_chartqa: int,
    math_shard: str,
    yesno_shard: str,
    chartqa_shard: str,
    seed: int,
) -> None:
    """Tiny balanced train set drawn from three DeepEyes shards.

    - math     : sampled from `math_shard`      (thinklite reasoning)
    - yes/no   : sampled from `yesno_shard`     (v0.1.2 visual_toolbox, answers filtered to yes/no)
    - chartqa  : sampled from `chartqa_shard`   (v0.8 visual_toolbox, ChartQA-style MCQ)

    Filtering/sampling happen on the raw parquet BEFORE image decoding so we only
    pay the PNG->base64 cost for rows we keep.
    """
    math_src = os.path.join(input_dir, math_shard)
    yn_src = os.path.join(input_dir, yesno_shard)
    cq_src = os.path.join(input_dir, chartqa_shard)

    if num_math > 0:
        print(f"[tiny] reading {math_src}")
        math_raw = pq.read_table(math_src).to_pandas()
        if num_math > 0 and len(math_raw) > num_math:
            math_raw = math_raw.sample(n=num_math, random_state=seed).reset_index(drop=True)
        math_records = _shard_to_records(math_src, "math", df=math_raw)
    else:
        math_records = []

    if num_yesno > 0:
        print(f"[tiny] reading {yn_src}")
        yn_raw = pq.read_table(yn_src).to_pandas()
        mask = yn_raw.apply(_answer_is_yesno, axis=1)
        yn_raw = yn_raw[mask].reset_index(drop=True)
        print(f"[tiny]   {len(yn_raw)} yes/no rows in v0.1.2 shard")
        if num_yesno > 0 and len(yn_raw) > num_yesno:
            yn_raw = yn_raw.sample(n=num_yesno, random_state=seed + 1).reset_index(drop=True)
        yn_records = _shard_to_records(yn_src, "yesno", df=yn_raw)
    else:
        yn_records = []

    if num_chartqa > 0:
        print(f"[tiny] reading {cq_src}")
        cq_raw = pq.read_table(cq_src).to_pandas()
        if num_chartqa > 0 and len(cq_raw) > num_chartqa:
            cq_raw = cq_raw.sample(n=num_chartqa, random_state=seed + 2).reset_index(drop=True)
        cq_records = _shard_to_records(cq_src, "chartqa", df=cq_raw)
    else:
        cq_records = []
        
    out = pd.DataFrame(math_records + yn_records + cq_records)
    out = out.sample(frac=1.0, random_state=seed + 3).reset_index(drop=True)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    out.to_parquet(output_path, index=False)
    print(
        f"[tiny] wrote {len(out)} rows "
        f"(math={len(math_records)}, yesno={len(yn_records)}, chartqa={len(cq_records)}) "
        f"-> {output_path}"
    )


def prepare_vstar(input_dir: str, output_path: str, categories: Optional[List[str]]) -> None:
    jsonl = os.path.join(input_dir, "test_questions.jsonl")
    with open(jsonl) as f:
        samples = [json.loads(line) for line in f if line.strip()]
    if categories:
        samples = [s for s in samples if s.get("category") in categories]

    records = []
    for s in tqdm(samples, desc="vstar"):
        image_path = os.path.join(input_dir, s["image"])
        records.append({
            "problem": _format_problem(s["text"], 1),
            "answer": s["label"].strip().upper(),
            "images": [_coerce_image(image_path)],
            "category": s.get("category"),
            "question_id": s.get("question_id"),
        })

    out = pd.DataFrame(records)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    out.to_parquet(output_path, index=False)
    print(f"[vstar] wrote {len(out)} rows -> {output_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="dataset", required=True)

    d = sub.add_parser("deepeyes", help="Convert DeepEyes-Datasets-47k parquet shards -> slime train.parquet")
    d.add_argument("--input-dir", default="datasets/DeepEyes-Datasets-47k",
                   help="Directory containing the DeepEyes parquet shards.")
    d.add_argument("--output", default="datasets/visual_reasoning_zero/train.parquet",
                   help="Destination parquet path.")
    d.add_argument(
        "--shards",
        nargs="+",
        default=[
            "data_0.1.2_visual_toolbox_v2.parquet",
            "data_v0.8_visual_toolbox_v2.parquet",
            "data_thinklite_reasoning_acc.parquet",
        ],
        help="Parquet shards under --input-dir to concatenate.",
    )

    t = sub.add_parser(
        "tiny",
        help="Tiny balanced train set: math (thinklite) + yes/no (v0.1.2) + ChartQA (v0.8).",
    )
    t.add_argument("--input-dir", default="datasets/DeepEyes-Datasets-47k",
                   help="Directory containing the DeepEyes parquet shards.")
    t.add_argument("--output", default="datasets/visual_reasoning_zero/train_tiny.parquet",
                   help="Destination parquet path.")
    t.add_argument("--num-math", type=int, default=2000,
                   help="Max math samples drawn from the thinklite shard.")
    t.add_argument("--num-yesno", type=int, default=1000,
                   help="Max yes/no samples drawn from the v0.1.2 visual_toolbox shard.")
    t.add_argument("--num-chartqa", type=int, default=500,
                   help="Max ChartQA samples drawn from the v0.8 visual_toolbox shard.")
    t.add_argument("--math-shard", default="data_thinklite_reasoning_acc.parquet")
    t.add_argument("--yesno-shard", default="data_0.1.2_visual_toolbox_v2.parquet")
    t.add_argument("--chartqa-shard", default="data_v0.8_visual_toolbox_v2.parquet")
    t.add_argument("--seed", type=int, default=0, help="Sampling seed.")

    v = sub.add_parser("vstar", help="Convert V*Bench test_questions.jsonl -> slime test.parquet")
    v.add_argument("--input-dir", default="datasets/vstar_bench",
                   help="Directory containing test_questions.jsonl and per-category image folders.")
    v.add_argument("--output", default="datasets/visual_reasoning_zero/test.parquet",
                   help="Destination parquet path.")
    v.add_argument(
        "--categories",
        nargs="*",
        default=["direct_attributes", "relative_position"],
        help="Keep only these V*Bench categories. Pass an empty list to keep all.",
    )

    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.dataset == "deepeyes":
        prepare_deepeyes(args.input_dir, args.shards, args.output)
    elif args.dataset == "tiny":
        prepare_tiny(
            input_dir=args.input_dir,
            output_path=args.output,
            num_math=args.num_math,
            num_yesno=args.num_yesno,
            num_chartqa=args.num_chartqa,
            math_shard=args.math_shard,
            yesno_shard=args.yesno_shard,
            chartqa_shard=args.chartqa_shard,
            seed=args.seed,
        )
    elif args.dataset == "vstar":
        prepare_vstar(args.input_dir, args.output, args.categories or None)
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")


if __name__ == "__main__":
    main()
