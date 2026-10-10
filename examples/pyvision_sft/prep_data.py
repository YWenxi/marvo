#!/usr/bin/env python3
"""Convert PyVision-Image-SFT-Data (ShareGPT-style JSON) into a parquet for
slime VLM SFT (slime.rollout.sft_rollout_vlm).

Transforms:
* role map: human -> user, gpt -> assistant, observation -> user
  (the Qwen3-VL chat template SILENTLY DROPS unknown roles like "observation",
  including any image they carry -> placeholder/image-count corruption)
* image paths -> file:// URIs under the extracted images/ root
* computes the EXACT Qwen3-VL image token count per image (smart_resize with
  patch 16 / merge 2, min/max pixels from the model's preprocessor_config) —
  a chars-only estimate wildly undercounts high-res scans (one InfoVQA sample
  is 19k tokens, 17.9k of them image tokens)
* drops samples whose total (chars/3 + exact image tokens) exceeds
  --max-est-tokens, so nothing overruns --seq-length at train time

Usage:
    python3 examples/pyvision_sft/prep_data.py \
        --json datasets/PyVision-Image-SFT-Data/pyvision_image_sft_data.json \
        --image-root datasets/PyVision-Image-SFT-Data/images \
        --out datasets/PyVision-Image-SFT-Data/train_qwen3vl.parquet
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

from PIL import Image
from qwen_vl_utils import smart_resize

ROLE_MAP = {"human": "user", "gpt": "assistant", "observation": "user", "system": "system"}

# Qwen3-VL-4B-Instruct preprocessor_config: patch 16, merge 2,
# size shortest_edge 65536 / longest_edge 16777216.
# MAX_PIXELS here must match MAX_IMAGE_PIXELS in slime/rollout/sft_rollout_vlm.py:
# the rollout pre-resizes every image to this cap before the processor, so the
# token counts computed here are the ones training will actually see. The cap
# exists because the uncheckpointed ViT OOMs on uncapped InfoVQA scans
# (105k patches in one sample). 1024x1024 ~= repo max_image_edge 1024 regimes.
PATCH = 16
MERGE = 2
MIN_PIXELS = 65536
MAX_PIXELS = 1024 * 1024


def image_tokens(path):
    """Exact number of <|image_pad|> tokens the Qwen3-VL processor will emit."""
    try:
        with Image.open(path) as im:
            w, h = im.size
    except Exception:
        return None
    h2, w2 = smart_resize(h, w, factor=PATCH * MERGE, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    return (h2 // (PATCH * MERGE)) * (w2 // (PATCH * MERGE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--image-root", required=True, help="dir containing e.g. mmpr/1665_0.png")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-est-tokens", type=int, default=7000)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    image_root = os.path.abspath(args.image_root)
    data = json.load(open(args.json))

    # exact image token counts for every referenced image (cached by path)
    all_paths = sorted({os.path.join(image_root, p) for e in data for p in e["images"]})
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        counts = list(ex.map(image_tokens, all_paths, chunksize=64))
    tok_by_path = dict(zip(all_paths, counts, strict=True))
    unreadable = sum(1 for v in counts if v is None)

    rows = []
    dropped_long = 0
    dropped_bad_image = 0
    ests = []
    for e in data:
        images = e["images"]
        texts = [c.get("value") or c.get("content") or "" for c in e["conversations"]]
        paths = [os.path.join(image_root, p) for p in images]
        img_toks = [tok_by_path[p] for p in paths]
        if any(t is None for t in img_toks):
            dropped_bad_image += 1
            continue
        est = sum(len(t) for t in texts) / 3.0 + sum(img_toks)
        if est > args.max_est_tokens:
            dropped_long += 1
            continue
        ests.append(est)
        messages = [
            {"role": ROLE_MAP[c["from"]], "content": t}
            for c, t in zip(e["conversations"], texts, strict=True)
        ]
        rows.append(
            {
                "messages": messages,
                "images": ["file://" + p for p in paths],
                "metadata": {"source_dataset": e.get("source_dataset", "")},
            }
        )

    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pylist(rows)
    pq.write_table(table, args.out)
    ests.sort()
    n = len(ests)
    print(f"wrote {n} rows to {args.out}")
    print(f"dropped: {dropped_long} over token budget, {dropped_bad_image} with unreadable images")
    print(f"token estimate p50/p90/p99/max: {ests[n//2]:.0f} {ests[int(n*.9)]:.0f} {ests[int(n*.99)]:.0f} {ests[-1]:.0f}")


if __name__ == "__main__":
    main()
