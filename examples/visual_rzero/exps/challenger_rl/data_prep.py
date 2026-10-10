"""Prepare a Challenger-RL training parquet from a JSONL of image paths.

Each input line is ``{"image_path": "<abs or relative>", ...metadata}`` (any
additional keys are passed through into the ``metadata`` column). For
compatibility with V*Bench-style ``test_questions.jsonl``, ``image`` is also
accepted as the path key (controlled by ``--image-key``).

By default the same image is only emitted once even if it appears in
multiple input rows (V*Bench has several questions per image). Pass
``--keep-duplicates`` to disable.

The ``--challenger-type`` selects which prompt is baked, mirroring the runtime
``--challenger-type``:
    - ``naive`` / ``tool_zoom_in_free``: no region proposals in the prompt.
    - ``tool_zoom_in``: run selective-search + info_intensity per image and bake
      the kept regions (on Qwen3-VL's 0-1000 scale) into the first user turn.
    - ``tool_zoom_in_sample``: same, but randomly keep ``--sample-k`` regions per
      row (per-row subsample; seed with ``--sample-seed`` for reproducibility).

Output schema (matches slime's expectations with ``--input-key messages
--multimodal-keys '{"image": "images"}' --apply-chat-template
--metadata-key metadata``):

    - ``messages``: list[dict] — the Challenger's chat input (system + user
      with a single ``<image>`` placeholder), built per row by
      ``get_challenger(challenger_type).build_messages``.
    - ``images``: list[str] — exactly one ``data:image/png;base64,...`` URL,
      substituted into the ``<image>`` placeholder at load time.
    - ``metadata``: dict — carries ``image_data_url`` (so the reward function
      can hand the same URL to the Solver without re-loading), the proposals
      baked into the prompt (``proposals_rel``, on the 0-1000 scale), plus any
      pass-through keys from the input jsonl.
    - ``category``: str — column for logging/filtering.

Example:

    python examples/visual_rzero/exps/challenger_rl/data_prep.py \\
        --input  /path/to/images.jsonl \\
        --output /root/datasets/challenger_rl/tool_zoom_in.parquet \\
        --image-root /path/to/image/root \\
        --challenger-type tool_zoom_in
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Iterable

import pandas as pd
from PIL import Image
from tqdm import tqdm

from examples.visual_rzero.exps import vlm_family as _vlm
from examples.visual_rzero.exps.challenger_explore.regional_propose import get_filter, get_proposer
from examples.visual_rzero.exps.challenger_rl.challenger import get_challenger

# Challenger types whose prompt embeds region proposals (so data_prep must run
# the proposer/filter). The free variant explores on its own; naive is one-shot.
_PROPOSAL_TYPES = ("tool_zoom_in", "tool_zoom_in_sample")


def _pil_to_data_url(image: Image.Image) -> str:
    if image.mode != "RGB":
        image = image.convert("RGB")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def _cap_image_edge(image: Image.Image, max_edge: int | None) -> Image.Image:
    """Downscale so the longest side is <= ``max_edge``, preserving aspect ratio.

    Never upscales. These source images are high-res (e.g. 2250x1500), and
    Qwen3-VL tokenizes at ~32px/token, so an uncapped image becomes ~3.3k-8k
    interleaved image tokens -- the dominant cost of each training sequence and
    the cause of the colocated backward OOM. Capping the long edge bounds that
    image-token count (1024px long edge -> <=~672 tokens). ``proposals_rel`` are
    stored on the 0-1000 relative grid, so they are unaffected by the resize.
    """
    if max_edge is None or max_edge <= 0:
        return image
    w, h = image.size
    longest = max(w, h)
    if longest <= max_edge:
        return image
    scale = max_edge / longest
    return image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)


def _read_jsonl(path: Path) -> Iterable[dict]:
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _resolve_image_path(image_root: Path | None, image_path: str) -> Path:
    p = Path(image_path)
    if p.is_absolute() or image_root is None:
        return p
    return image_root / p


_IMAGE_KEY_CANDIDATES = ("image_path", "image")


def _pick_image_path(rec: dict, explicit: str | None) -> str | None:
    if explicit:
        return rec.get(explicit)
    for k in _IMAGE_KEY_CANDIDATES:
        if rec.get(k):
            return rec[k]
    return None


def _proposals_for_image(image: Image.Image, proposer, filt, sample_k: int | None, rng, family) -> list[list[int]]:
    """Run proposer -> filter on one image; optionally subsample to ``sample_k``.

    Returns proposals in the challenger family's tool coordinate frame
    (Qwen3-VL: the 0-1000 grounding scale; Qwen2.5-VL: absolute pixels) --
    the format the prompt and ``image_zoom_in_tool`` expect."""
    px_bboxes = filt.filter(image, proposer.propose(image))
    if sample_k is not None and len(px_bboxes) > sample_k:
        px_bboxes = rng.sample(px_bboxes, sample_k)
    w, h = image.size
    return [list(b) for b in _vlm.format_proposals_for_prompt(px_bboxes, w, h, family)]


# --- Parallel per-image processing -------------------------------------------
# Selective-search proposals (OpenCV) dominate data_prep for the tool_zoom_in*
# variants and run per image, so we fan images out across a process pool. Each
# worker builds its own proposer/filter/challenger once (via the initializer) and
# pins OpenCV to a single thread so we parallelize across images, not within one.
_WORKER: dict = {}


def _worker_init(challenger_type, needs_proposals, ss_mode, ss_top_n, ss_thumbnail_max, model_family):
    try:
        import cv2
        cv2.setNumThreads(1)
    except Exception:
        pass
    _WORKER["challenger"] = get_challenger(challenger_type, family=model_family)
    _WORKER["needs_proposals"] = needs_proposals
    if needs_proposals:
        _WORKER["proposer"] = get_proposer(
            "selective_search", mode=ss_mode, top_n=ss_top_n, thumbnail_max=ss_thumbnail_max,
        )
        _WORKER["filt"] = get_filter("info_intensity")
    else:
        _WORKER["proposer"] = _WORKER["filt"] = None


def _process_record(task, *, image_root, image_key, max_image_edge, sample_k,
                    sample_seed, category, challenger_type):
    """Process one (index, record) -> ('ok', row) | ('skip', image_path, err)."""
    idx, rec = task
    image_path = _pick_image_path(rec, image_key)
    try:
        full = _resolve_image_path(image_root, image_path)
        image = Image.open(full)
        if image.mode != "RGB":
            image = image.convert("RGB")
        image = _cap_image_edge(image, max_image_edge)
        data_url = _pil_to_data_url(image)
        if _WORKER["needs_proposals"]:
            # Seed the subsample RNG per record (not a shared running RNG) so the
            # kept-region choice doesn't depend on worker/order. The selective
            # search itself (OpenCV) is heuristic and not bit-reproducible across
            # runs -- fine, since proposals are just region *hints* in the prompt.
            rng = random.Random() if sample_seed is None else random.Random(sample_seed * 1_000_003 + idx)
            proposals_rel = _proposals_for_image(
                image, _WORKER["proposer"], _WORKER["filt"], sample_k, rng,
                _WORKER["challenger"].family,
            )
        else:
            proposals_rel = []
    except Exception as e:  # noqa: BLE001
        return ("skip", str(image_path), str(e))

    messages = _WORKER["challenger"].build_messages(proposals=proposals_rel or None)
    metadata = {k: v for k, v in rec.items() if k not in ("image_path", "image")}
    metadata["image_data_url"] = data_url
    metadata.setdefault("image_path", str(image_path))
    metadata["proposals_rel"] = proposals_rel
    cat = rec.get("category") or category or challenger_type
    return ("ok", {"messages": messages, "images": [data_url], "metadata": metadata, "category": cat})


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, type=Path, help="JSONL of {image_path, ...}.")
    p.add_argument("--output", required=True, type=Path, help="Output parquet path.")
    p.add_argument(
        "--image-root",
        type=Path,
        default=None,
        help="Prefix for relative image paths in the input jsonl.",
    )
    p.add_argument(
        "--image-key",
        type=str,
        default=None,
        help="JSONL key holding the image path. Auto-detected from "
             "{'image_path', 'image'} when omitted.",
    )
    p.add_argument(
        "--challenger-type",
        choices=["naive", "tool_zoom_in", "tool_zoom_in_sample", "tool_zoom_in_free"],
        default="naive",
        help="Which Challenger prompt to bake (must match the runtime "
             "--challenger-type). Drives whether region proposals are computed.",
    )
    p.add_argument(
        "--model-family",
        choices=["qwen3_vl", "qwen2_5_vl"],
        default="qwen3_vl",
        help="CHALLENGER model family: picks the tool schema/coordinate wording "
             "baked into the prompts and the coordinate frame of the region "
             "proposals (qwen3_vl: 0-1000 relative; qwen2_5_vl: absolute pixels "
             "of the capped image). Must match the model trained on this parquet.",
    )
    # Proposer / filter knobs (only used for tool_zoom_in / tool_zoom_in_sample).
    p.add_argument("--ss-mode", choices=["fast", "quality"], default="fast",
                   help="Selective-search mode.")
    p.add_argument("--ss-top-n", type=int, default=128,
                   help="Max raw selective-search proposals before filtering. "
                        "Use a high value for tool_zoom_in_sample (high recall, "
                        "then subsample); a small value (~8) for tool_zoom_in.")
    p.add_argument("--ss-thumbnail-max", type=int, default=500,
                   help="Resize the long side to this before selective search (speed).")
    p.add_argument("--max-image-edge", type=int, default=1024,
                   help="Downscale each source image so its longest side is at "
                        "most this many pixels (aspect ratio preserved; never "
                        "upscales). Bounds the interleaved image-token count "
                        "(~32px/token for Qwen3-VL) that dominates the training "
                        "sequence length. Set to 0 to disable.")
    p.add_argument("--sample-k", type=int, default=2,
                   help="tool_zoom_in_sample: number of proposals kept per row.")
    p.add_argument("--sample-seed", type=int, default=None,
                   help="tool_zoom_in_sample: RNG seed for the per-row subsample.")
    p.add_argument(
        "--category",
        type=str,
        default=None,
        help="String stamped into the `category` column (for logging/filtering). "
             "A row-level `category` field wins; otherwise falls back to "
             "--challenger-type.",
    )
    p.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Keep multiple rows for the same image (default: dedupe by image path).",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only convert N rows (after dedup + optional shuffle + offset).",
    )
    p.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip the first N (deduped, post-shuffle) records before --limit. "
             "Stepping --offset with a fixed --shuffle-seed + --limit yields "
             "disjoint slices (used for per-round R-Zero Challenger parquets).",
    )
    p.add_argument(
        "--shuffle-seed",
        type=int,
        default=None,
        help="Deterministically shuffle the deduped records before offset/limit, "
             "so stepped --offset slices are disjoint random subsets of the pool.",
    )
    p.add_argument(
        "--cycle",
        action="store_true",
        help="Take the [offset : offset+limit] slice cyclically (wrap modulo the "
             "pool size). Lets a per-round offset that runs past the end reuse "
             "images from the beginning instead of returning a short slice.",
    )
    p.add_argument(
        "--num-workers",
        type=int,
        default=min(32, os.cpu_count() or 1),
        help="Parallel worker processes for per-image processing (selective "
             "search dominates). 1 = serial. Default min(32, cpu_count).",
    )
    args = p.parse_args(argv)

    needs_proposals = args.challenger_type in _PROPOSAL_TYPES
    sample_k = args.sample_k if args.challenger_type == "tool_zoom_in_sample" else None

    # Select which records to convert: dedup by image path (unless
    # --keep-duplicates), optionally deterministically shuffle, then take the
    # [offset : offset+limit] slice. Per-round disjoint slices (fixed
    # --shuffle-seed, stepped --offset) let each R-Zero round train the
    # Challenger on a DIFFERENT subset of the pool.
    selected: list[dict] = []
    seen: set[str] = set()
    for rec in _read_jsonl(args.input):
        image_path = _pick_image_path(rec, args.image_key)
        if not image_path:
            continue
        if not args.keep_duplicates and image_path in seen:
            continue
        seen.add(image_path)
        selected.append(rec)
    if args.shuffle_seed is not None:
        random.Random(args.shuffle_seed).shuffle(selected)
    n_total = len(selected)
    if args.cycle and args.limit is not None and n_total > 0:
        start = args.offset % n_total
        selected = [selected[(start + i) % n_total] for i in range(args.limit)]
    else:
        if args.offset:
            selected = selected[args.offset:]
        if args.limit is not None:
            selected = selected[: args.limit]

    rows: list[dict] = []
    skipped = 0
    tasks = list(enumerate(selected))
    worker = partial(
        _process_record,
        image_root=args.image_root,
        image_key=args.image_key,
        max_image_edge=args.max_image_edge,
        sample_k=sample_k,
        sample_seed=args.sample_seed,
        category=args.category,
        challenger_type=args.challenger_type,
    )
    init_args = (
        args.challenger_type, needs_proposals, args.ss_mode, args.ss_top_n,
        args.ss_thumbnail_max, args.model_family,
    )

    def _consume(results):
        nonlocal skipped
        for res in tqdm(results, total=len(tasks), desc="data_prep"):
            if res[0] == "ok":
                rows.append(res[1])
            else:
                print(f"[data_prep] skipping {res[1]}: {res[2]}")
                skipped += 1

    n_workers = max(1, args.num_workers)
    if n_workers == 1 or len(tasks) <= 1:
        _worker_init(*init_args)
        _consume(worker(t) for t in tasks)
    else:
        n_workers = min(n_workers, len(tasks))
        chunksize = max(1, len(tasks) // (n_workers * 8))
        with ProcessPoolExecutor(
            max_workers=n_workers, initializer=_worker_init, initargs=init_args,
        ) as ex:
            _consume(ex.map(worker, tasks, chunksize=chunksize))

    if not rows:
        raise SystemExit(f"data_prep: no usable rows from {args.input} (skipped={skipped})")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(args.output, index=False)
    print(f"[data_prep] wrote {len(rows)} rows ({skipped} skipped) -> {args.output}")


if __name__ == "__main__":
    main()
