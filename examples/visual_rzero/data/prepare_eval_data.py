"""Build R-Zero eval benchmarks (HR-Bench, RealWorldQA) from their raw repos.

Unlike ``prepare_data.py`` (which builds slime *training* parquet), this script
emits the eval framework's V* ``test_questions.jsonl`` schema consumed by
``examples/visual_rzero/exps/challenger_explore/eval_solver.py``:

    {image, text, label, category, question_id}

where ``image`` is a path relative to the dataset's output dir (used as
``EVAL_IMAGE_ROOT``), ``text`` is the question stem with inline ``(A)..(D)``
choices, ``label`` is the gold answer letter, and ``question_id`` is unique.

Each subcommand extracts the embedded images to ``<output-dir>/images/`` and
writes ``<output-dir>/questions.jsonl``; point ``EVAL_IMAGE_ROOT`` at
``<output-dir>``.

Examples:
    # HR-Bench (run once per variant; entirely multiple-choice)
    python examples/visual_rzero/data/prepare_eval_data.py hrbench \
        --input datasets/HR-Bench/hr_bench_4k.parquet \
        --output-dir datasets/hrbench4k_eval --variant 4k
    python examples/visual_rzero/data/prepare_eval_data.py hrbench \
        --input datasets/HR-Bench/hr_bench_8k.parquet \
        --output-dir datasets/hrbench8k_eval --variant 8k

    # RealWorldQA (multiple-choice questions only)
    python examples/visual_rzero/data/prepare_eval_data.py realworldqa \
        --input-dir datasets/RealworldQA/data \
        --output-dir datasets/realworldqa_eval
"""

from __future__ import annotations

import argparse
import base64
import glob
import io
import json
import os

import pandas as pd
from PIL import Image
from tqdm import tqdm

# RealWorldQA encodes "this is a multiple-choice question" only via this trailing
# instruction line (option lines use mixed "A."/"A:" formatting, so they are not a
# reliable discriminator). Open-ended rows end with a different line instead.
RWQA_MC_INSTR = (
    "Please answer directly with only the letter of the correct option and nothing else."
)


def _save_image(data, images_dir: str, name: str) -> str:
    """Decode raw image bytes (or a PIL image) to ``images/<name>.jpg``; return the
    path relative to the dataset output dir."""
    if isinstance(data, Image.Image):
        img = data
    else:
        img = Image.open(io.BytesIO(data))
    if img.mode != "RGB":
        img = img.convert("RGB")
    rel_path = os.path.join("images", f"{name}.jpg")
    img.save(os.path.join(images_dir, f"{name}.jpg"), format="JPEG", quality=95)
    return rel_path


def _write_jsonl(records: list, output_dir: str) -> None:
    out_path = os.path.join(output_dir, "questions.jsonl")
    with open(out_path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    print(f"wrote {len(records)} questions -> {out_path}")


def prepare_hrbench(input_path: str, output_dir: str, variant: str) -> None:
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    df = pd.read_parquet(input_path)

    records = []
    for row in tqdm(df.itertuples(index=False), total=len(df), desc=f"hrbench{variant}"):
        qid = f"hrbench{variant}_{row.index}"
        # `image` is base64-encoded JPEG text (no data-URI prefix).
        rel_image = _save_image(base64.b64decode(row.image), images_dir, qid)
        text = (
            f"{str(row.question).strip()}\n"
            f"(A) {row.A}\n(B) {row.B}\n(C) {row.C}\n(D) {row.D}"
        )
        records.append({
            "image": rel_image,
            "text": text,
            "label": str(row.answer).strip().upper(),
            "category": str(row.category),
            "question_id": qid,
        })

    _write_jsonl(records, output_dir)


def prepare_realworldqa(input_dir: str, output_dir: str) -> None:
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    shards = sorted(glob.glob(os.path.join(input_dir, "*.parquet")))
    if not shards:
        raise FileNotFoundError(f"no parquet shards under {input_dir}")
    df = pd.concat((pd.read_parquet(s) for s in shards), ignore_index=True)

    # Keep multiple-choice questions only (identified by the trailing instruction).
    mc_mask = df["question"].str.contains(RWQA_MC_INSTR, regex=False)
    mc_df = df[mc_mask].reset_index(drop=True)

    records = []
    for i, row in enumerate(tqdm(mc_df.itertuples(index=False), total=len(mc_df),
                                 desc="realworldqa")):
        qid = f"realworldqa_{i}"
        # HF Image feature: bytes live under image["bytes"] (WEBP).
        rel_image = _save_image(row.image["bytes"], images_dir, qid)
        # Options are already inline in the question; drop the trailing MC instruction
        # line (eval_solver.py appends its own answer-format instruction).
        text = str(row.question).replace(RWQA_MC_INSTR, "").strip()
        records.append({
            "image": rel_image,
            "text": text,
            "label": str(row.answer).strip().upper(),
            "category": "realworldqa",
            "question_id": qid,
        })

    print(f"realworldqa: kept {len(mc_df)} multiple-choice of {len(df)} total")
    _write_jsonl(records, output_dir)


def prepare_mmmu(input_dir: str, output_dir: str) -> None:
    """Convert MMMU dev split (MC-only, single-image) to eval questions.jsonl.

    Reads local parquet files under ``<input_dir>/<subject>/dev-*.parquet``.
    """
    import ast
    from pathlib import Path

    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    # Discover subjects from subdirectories containing dev parquet shards.
    subj_dirs = sorted(
        d for d in Path(input_dir).iterdir()
        if d.is_dir() and list(d.glob("dev-*.parquet"))
    )
    if not subj_dirs:
        raise FileNotFoundError(f"no subject dirs with dev-*.parquet under {input_dir}")

    records = []
    n_total = 0
    n_mc = 0
    for subj_dir in tqdm(subj_dirs, desc="mmmu"):
        subject = subj_dir.name
        for pq_file in sorted(subj_dir.glob("dev-*.parquet")):
            df = pd.read_parquet(pq_file)
            for row in df.itertuples(index=False):
                n_total += 1
                # Keep only multiple-choice questions with exactly one image.
                if row.question_type != "multiple-choice":
                    continue
                if row.image_1 is None:
                    continue
                if row.image_2 is not None:
                    continue
                n_mc += 1

                qid = f"mmmu_{row.id}"
                # image_* columns hold HF Image dicts: {"bytes": ...}
                rel_image = _save_image(row.image_1["bytes"], images_dir, qid)

                # options is a stringified Python list, e.g. "['val1', 'val2', ...]".
                options = ast.literal_eval(row.options)
                labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                lines = [str(row.question).strip()]
                for i, opt in enumerate(options):
                    letter = labels[i] if i < len(labels) else str(i)
                    lines.append(f"({letter}) {opt}")

                records.append({
                    "image": rel_image,
                    "text": "\n".join(lines),
                    "label": str(row.answer).strip().upper(),
                    "category": str(row.subfield),
                    "question_id": qid,
                })

    print(f"mmmu: kept {n_mc} multiple-choice/single-image of {n_total} dev total")
    _write_jsonl(records, output_dir)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="dataset", required=True)

    h = sub.add_parser("hrbench", help="HR-Bench parquet -> eval questions.jsonl")
    h.add_argument("--input", required=True,
                   help="HR-Bench parquet (e.g. datasets/HR-Bench/hr_bench_4k.parquet).")
    h.add_argument("--output-dir", required=True,
                   help="Destination dir (questions.jsonl + images/ written here).")
    h.add_argument("--variant", required=True,
                   help="Variant tag for question_id/dir (e.g. 4k, 8k).")

    r = sub.add_parser("realworldqa", help="RealWorldQA parquet -> eval questions.jsonl (MC only)")
    r.add_argument("--input-dir", default="datasets/RealworldQA/data",
                   help="Directory containing the RealWorldQA parquet shards.")
    r.add_argument("--output-dir", required=True,
                   help="Destination dir (questions.jsonl + images/ written here).")

    m = sub.add_parser("mmmu", help="MMMU dev split MC-only -> eval questions.jsonl")
    m.add_argument("--input-dir", default="datasets/MMMU",
                   help="Directory with MMMU subject subdirs (each with dev-*.parquet).")
    m.add_argument("--output-dir", required=True,
                   help="Destination dir (questions.jsonl + images/ written here).")

    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.dataset == "hrbench":
        prepare_hrbench(args.input, args.output_dir, args.variant)
    elif args.dataset == "realworldqa":
        prepare_realworldqa(args.input_dir, args.output_dir)
    elif args.dataset == "mmmu":
        prepare_mmmu(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
