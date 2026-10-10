"""Rebuild a single-mode Solver-training parquet from a prior experiment's MCQs.

Decouples question *generation* from Solver *training*: instead of re-running the
Challenger, this reuses the MCQs an existing R-Zero run already generated (its
``$CKPT_ROOT/data/solver/round_*.parquet`` files) and re-derives a Solver-training
set in a *single* prompt regime (``tool`` or ``direct``).

Why this works without the Challenger: every ``data/solver`` row already stores
the mode-agnostic MCQ in ``metadata`` -- ``image_data_url``, ``mcq_text`` (the
cleaned stem+options), ``gold_label`` (+ ``solver_pass_rate`` and optional
``solver_uncertainty`` / ``solver_margin``). That is exactly the record
:func:`solver_data_prep.build_solver_row` consumes, so we read those fields and
rebuild rows in the target ``--mode``. The baked ``messages`` / ``mode`` of the
source rows are ignored, so a ``tool``-only, ``direct``-only, or ``both``
(co-training) source all work uniformly; dedup collapses the co-training
tool+direct duplication and any cross-round repeats.

No GPUs, no servers -- pure parquet -> parquet. The output has the identical
schema ``train_solver.sh`` loads (``--input-key messages --metadata-key metadata
--multimodal-keys '{"image": "images"}' --apply-chat-template``).

Usage (run as a module so the package imports resolve):

    PYTHONPATH=<repo_root> python -m examples.visual_rzero.exps.rzero.prep_solver_from_exp \
        --source-glob '<ckpt>/data/solver/round_*.parquet' \
        --mode tool --family qwen2_5_vl --output <out.parquet>
"""

from __future__ import annotations

import argparse
import glob
from collections import Counter

import pandas as pd

from examples.visual_rzero.exps.rzero.solver_data_prep import (
    build_solver_row,
    write_parquet,
)


def _get(md, key, default=None):
    """Read ``key`` from a parquet ``metadata`` cell (a dict after pandas load)."""
    if isinstance(md, dict):
        return md.get(key, default)
    # pyarrow may surface a struct scalar; fall back to attribute/mapping access.
    try:
        return md[key]
    except (KeyError, TypeError, IndexError):
        return default


def _extract_mcqs(paths):
    """Yield ``(image_data_url, mcq_text, gold_label, pass_rate, unc, margin)``
    tuples from the given solver parquets, skipping rows without a usable MCQ."""
    total = 0
    skipped = 0
    for path in paths:
        df = pd.read_parquet(path)
        for _, row in df.iterrows():
            total += 1
            md = row.get("metadata")
            mcq_text = _get(md, "mcq_text")
            image_data_url = _get(md, "image_data_url")
            # Fall back to the top-level images column if the URL isn't in metadata.
            if not image_data_url:
                imgs = row.get("images")
                if imgs is not None and len(imgs) > 0:
                    image_data_url = imgs[0]
            gold_label = _get(md, "gold_label")
            if not mcq_text or not image_data_url or gold_label in (None, ""):
                skipped += 1
                continue
            pass_rate = _get(md, "solver_pass_rate", 0.0)
            unc = _get(md, "solver_uncertainty")
            margin = _get(md, "solver_margin")
            yield (
                str(image_data_url),
                str(mcq_text),
                str(gold_label),
                float(pass_rate) if pass_rate is not None else 0.0,
                float(unc) if unc is not None else None,
                float(margin) if margin is not None else None,
            )
    if skipped:
        print(f"prep_solver_from_exp: skipped {skipped}/{total} rows missing mcq_text/image/gold_label")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-glob", required=True,
                    help="glob for a prior run's data/solver/round_*.parquet files")
    ap.add_argument("--mode", choices=["tool", "direct"], default="tool",
                    help="prompt regime to rebuild every MCQ in")
    ap.add_argument("--family", default="qwen2_5_vl",
                    help="Solver model family (selects the tool-mode system prompt)")
    ap.add_argument("--output", required=True, help="output parquet path")
    ap.add_argument("--max-mcqs", type=int, default=None,
                    help="cap on kept unique MCQs (deterministic head; default: all)")
    ap.add_argument("--dedup", choices=["mcq", "none"], default="mcq",
                    help="'mcq' de-duplicates on (mcq_text, image); 'none' keeps every row")
    args = ap.parse_args()

    paths = sorted(glob.glob(args.source_glob))
    if not paths:
        raise SystemExit(f"prep_solver_from_exp: no files match {args.source_glob!r}")
    print(f"prep_solver_from_exp: {len(paths)} source parquet(s):")
    for p in paths:
        print(f"  - {p}")

    seen = set()
    rows = []
    gold_dist = Counter()
    n_read = 0
    for image_data_url, mcq_text, gold_label, pass_rate, unc, margin in _extract_mcqs(paths):
        n_read += 1
        if args.dedup == "mcq":
            key = (mcq_text, image_data_url)
            if key in seen:
                continue
            seen.add(key)
        rows.append(build_solver_row(
            image_data_url, mcq_text, gold_label, pass_rate,
            uncertainty=unc, margin=margin, mode=args.mode, family=args.family,
        ))
        gold_dist[str(gold_label).strip().upper()] += 1
        if args.max_mcqs is not None and len(rows) >= args.max_mcqs:
            print(f"prep_solver_from_exp: reached --max-mcqs={args.max_mcqs}, stopping")
            break

    if not rows:
        raise SystemExit("prep_solver_from_exp: no usable MCQs found -- nothing written")

    write_parquet(rows, args.output)
    print(
        f"prep_solver_from_exp: wrote {len(rows)} rows (mode={args.mode}, family={args.family}) "
        f"from {n_read} read [dedup={args.dedup}] -> {args.output}"
    )
    print(f"prep_solver_from_exp: gold_labels={dict(sorted(gold_dist.items()))}")


if __name__ == "__main__":
    main()
