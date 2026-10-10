"""Build a tiny *synthetic* Solver-training parquet for pipeline debugging.

The real Solver parquet is produced by ``collect_mcqs.py``, which needs two live
sglang servers (a trained Challenger + the current Solver) and a difficulty
filter. That is overkill when all you want is to **exercise the Solver rollout
and reward mechanics** (the multi-turn ``image_zoom_in_tool`` loop, the loss-mask
layout, the ``<answer>`` parse, and ``solver_reward.custom_rm``).

This script fabricates a handful of rows straight from the image pool, using the
*same* row schema (``solver_data_prep.build_solver_row``) and the *same* image
encoding (``data_prep._cap_image_edge`` + ``_pil_to_data_url``) as the real
collector — so a row produced here is byte-for-byte loadable by the same slime
flags and crops at the same resolution. Only the MCQ text + gold letter are
synthetic (a generic "look closely" question), which is irrelevant for checking
rollout plumbing.

    python -m examples.visual_rzero.exps.rzero.debug_make_solver_parquet \\
        --images-jsonl /path/to/images.jsonl --image-root /path/to/images \\
        --output /root/slime-rzero/debug_results/solver_debug.parquet --limit 4
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from PIL import Image

from examples.visual_rzero.exps.challenger_rl.data_prep import (
    _cap_image_edge,
    _pick_image_path,
    _pil_to_data_url,
    _read_jsonl,
    _resolve_image_path,
)
from examples.visual_rzero.exps.rzero.solver_data_prep import build_mixed_rows, build_solver_row, write_parquet

logger = logging.getLogger(__name__)

# A generic detail-oriented MCQ. Content is irrelevant for rollout plumbing; the
# "smallest" phrasing nudges the Solver to actually use the zoom tool so the
# multi-turn path gets exercised. Gold is fixed so the reward has something to
# compare against (most rollouts will score 0.0/-0.5 — that is fine for a smoke).
_SYNTHETIC_MCQ = (
    "Look closely at the image and identify the smallest clearly-visible object.\n"
    "A. a person\n"
    "B. a vehicle\n"
    "C. a sign or text\n"
    "D. an animal"
)
_SYNTHETIC_GOLD = "C"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images-jsonl", required=True, type=Path)
    p.add_argument("--image-root", type=Path, default=None)
    p.add_argument("--image-key", type=str, default=None)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--limit", type=int, default=4, help="Number of rows to emit.")
    p.add_argument("--max-image-edge", type=int, default=1024)
    p.add_argument(
        "--solver-train-mode",
        choices=["tool", "direct", "both"],
        default="tool",
        help="Prompt regime for Solver-training rows. 'tool' = multi-turn zoom loop; "
        "'direct' = single-turn answer; 'both' = one row of each per image. "
        "Default: tool (backward compatible).",
    )
    p.add_argument(
        "--family",
        choices=["qwen3_vl", "qwen2_5_vl"],
        default="qwen3_vl",
        help="Solver model family: picks the tool schema embedded in the "
        "tool-mode system prompt.",
    )
    args = p.parse_args(argv)

    records = list(_read_jsonl(args.images_jsonl))
    rows: list[dict] = []
    for rec in records:
        if len(rows) >= args.limit:
            break
        image_path = _pick_image_path(rec, args.image_key)
        if not image_path:
            continue
        try:
            full = _resolve_image_path(args.image_root, image_path)
            image = Image.open(full)
            if image.mode != "RGB":
                image = image.convert("RGB")
            image = _cap_image_edge(image, args.max_image_edge)
            image.load()
            data_url = _pil_to_data_url(image)
        except Exception as e:  # noqa: BLE001
            logger.warning("debug_make_solver_parquet: skipping %s: %s", image_path, e)
            continue
        if args.solver_train_mode == "both":
            # Each image produces two rows (tool + direct); only add if there's
            # room for both so we don't overshoot the limit mid-image.
            if len(rows) + 2 <= args.limit:
                rows.extend(build_mixed_rows(
                    data_url, _SYNTHETIC_MCQ, _SYNTHETIC_GOLD, pass_rate=0.5,
                    family=args.family,
                ))
        else:
            rows.append(build_solver_row(
                data_url, _SYNTHETIC_MCQ, _SYNTHETIC_GOLD, pass_rate=0.5,
                mode=args.solver_train_mode, family=args.family,
            ))

    if not rows:
        raise SystemExit(
            "debug_make_solver_parquet: produced 0 rows. Check --images-jsonl / --image-root."
        )
    write_parquet(rows, args.output)
    print(f"[debug_make_solver_parquet] wrote {len(rows)} synthetic rows -> {args.output}")


if __name__ == "__main__":
    main()
