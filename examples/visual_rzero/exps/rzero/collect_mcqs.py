"""Collect + difficulty-filter MCQs for the R-Zero Solver phase.

Standalone async HTTP client (no Ray / no slime training engine). Run after the
Challenger phase has been trained and its checkpoint exported to HF and served:

    1. For each image in the pool: replicate ``data_prep.py``'s
       ``_cap_image_edge`` + ``_pil_to_data_url`` (so the data URL baked into the
       Solver parquet is the *same resolution* the Solver's rollout will crop
       from) and, for tool variants, ``_proposals_for_image``.
    2. Generate an MCQ by running the *Challenger's* own multi-turn
       ``image_zoom_in_tool`` loop over HTTP (``_challenge_tool``), then parse it
       with ``challenger.parse_response`` -> ``{text, label}``.
    3. Difficulty filter (the R-Zero curriculum): solve each MCQ ``--filter-k``
       times with the *current* Solver (``solver_client.SolverClient`` tool
       mode) and keep MCQs whose empirical accuracy is in
       ``[--difficulty-low, --difficulty-high]``.
    4. Write a Solver-training parquet via ``solver_data_prep``.

The Challenger server (``--challenger-api-url``, default port 30002) and the
Solver server (``--solver-api-url``, default port 30001) are expected to be up;
``scripts/collect_mcqs.sh`` boots both on disjoint GPU halves.

Example:

    python -m examples.visual_rzero.exps.rzero.collect_mcqs \\
        --images-jsonl /path/to/images.jsonl --image-root /path/to/images \\
        --challenger-type tool_zoom_in_sample \\
        --challenger-api-url http://127.0.0.1:30002/v1 \\
        --solver-api-url     http://127.0.0.1:30001/v1 \\
        --output /root/slime-rzero/checkpoints/rzero/data/solver/round_1.parquet
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
import statistics
from collections import Counter
from pathlib import Path

import httpx
from openai import AsyncOpenAI
from tqdm import tqdm

from examples.visual_rzero.exps import vlm_family as _vlm
from examples.visual_rzero.exps.challenger_explore.challenger import _ZOOM_IN_USER_REMINDER
from examples.visual_rzero.exps.challenger_explore.regional_propose import get_filter, get_proposer
from examples.visual_rzero.exps.challenger_rl.challenger import get_challenger
from examples.visual_rzero.exps.challenger_rl.data_prep import (
    _cap_image_edge,
    _pick_image_path,
    _pil_to_data_url,
    _read_jsonl,
    _resolve_image_path,
)
from examples.visual_rzero.exps.challenger_rl.solver_client import (
    END_TOKEN,
    START_TOKEN,
    SolverClient,
    _autodetect_model,
    _safe_parse_tool_call,
)
from examples.visual_rzero.exps.rzero.solver_data_prep import build_mixed_rows, build_solver_row, write_parquet

from PIL import Image

logger = logging.getLogger(__name__)

_IMAGE_PLACEHOLDER = "<image>"
_PROPOSAL_TYPES = ("tool_zoom_in", "tool_zoom_in_sample")


def _build_challenger_user_content(user_text: str, data_url: str) -> list[dict]:
    """Convert a ``build_messages`` user string (with a leading ``<image>``
    placeholder) into an OpenAI content list with the image as an image_url."""
    text = user_text.replace(_IMAGE_PLACEHOLDER, "", 1).lstrip("\n")
    return [
        {"type": "image_url", "image_url": {"url": data_url}},
        {"type": "text", "text": text},
    ]


async def _challenge_tool(
    client: AsyncOpenAI,
    model: str,
    data_url: str,
    pil_img: Image.Image,
    system_prompt: str,
    user_text: str,
    *,
    max_turns: int,
    temperature: float,
    max_tokens: int,
    repetition_penalty: float,
    family: _vlm.VLMFamily = _vlm.QWEN3_VL,
) -> str:
    """Run the Challenger's multi-turn image_zoom_in_tool loop over HTTP and
    return the final committing turn (the one without a ``<tool_call>``).

    ``family`` is the CHALLENGER's model family: its tool calls are parsed in
    that family's bbox convention and its crops resized with that family's
    parameters."""
    img_w, img_h = pil_img.size
    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": _build_challenger_user_content(user_text, data_url)},
    ]
    final_text = ""
    for turn_idx in range(max_turns + 1):
        resp = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stop=["<|im_end|>"],
            extra_body={"repetition_penalty": repetition_penalty},
        )
        final_text = resp.choices[0].message.content or ""

        if START_TOKEN in final_text:
            try:
                raw_call = final_text.split(START_TOKEN, 1)[1].split(END_TOKEN, 1)[0].strip()
                call = _safe_parse_tool_call(raw_call)
                bbox_abs = _vlm.tool_bbox_to_abs(
                    call["arguments"]["bbox_2d"], img_w, img_h, family
                )
                crop_b64 = await asyncio.to_thread(
                    _vlm.make_crop_b64, pil_img, bbox_abs, img_w, img_h, family
                )
            except Exception:
                # Malformed tool call: treat the current turn as final and let
                # parse_response decide whether it holds a usable MCQ.
                break
            # On the last allowed tool turn, families with a finalize nudge
            # (qwen2.5: never commits unprompted) get it in place of the
            # standard reminder; qwen3's nudge is None -> reminder unchanged.
            reminder = _ZOOM_IN_USER_REMINDER
            if family.challenger_finalize_nudge and turn_idx >= max_turns - 1:
                reminder = family.challenger_finalize_nudge
            messages.append({"role": "assistant", "content": final_text})
            messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": "<tool_response>"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{crop_b64}"}},
                    {"type": "text", "text": "</tool_response>"},
                    {"type": "text", "text": reminder},
                ],
            })
            continue

        # No tool call -> the model committed to its final MCQ.
        break
    return final_text


def _solve_stats(results, gold: str) -> dict:
    """Answer-distribution stats for one MCQ's ``filter_k`` Solver solves.

    All quantities are defined over the *committed* samples (``pred_letter`` is
    not ``None``):

      * ``pass_rate``    = correct / committed (the difficulty-filter signal).
      * ``uncertainty``  = ``1 - 2*|p_hat - 0.5|`` where ``p_hat`` is the share
        of committed letters that match the majority -- the same formula as
        ``challenger_explore.compute_metrics._uncertainty`` (peaks at 1.0 for a
        50/50 split, 0.0 for unanimous).
      * ``margin``       = (top1 - top2 vote count) / committed -- how decisive
        the Solver's plurality is (1.0 unanimous, 0.0 for a tie).

    An MCQ no sample committed on is treated as maximally hard / undefined:
    ``pass_rate``/``uncertainty``/``margin`` all 0.0.
    """
    committed = [r.pred_letter for r in results if r.pred_letter is not None]
    n_committed = len(committed)
    n_no_format = len(results) - n_committed
    if n_committed == 0:
        return {
            "n_committed": 0,
            "n_no_format": n_no_format,
            "pass_rate": 0.0,
            "uncertainty": 0.0,
            "margin": 0.0,
        }
    correct = sum(1 for l in committed if l == gold)
    counts = [c for _, c in Counter(committed).most_common()]
    top1 = counts[0]
    top2 = counts[1] if len(counts) > 1 else 0
    p_hat = top1 / n_committed
    return {
        "n_committed": n_committed,
        "n_no_format": n_no_format,
        "pass_rate": correct / n_committed,
        "uncertainty": 1.0 - 2.0 * abs(p_hat - 0.5),
        "margin": (top1 - top2) / n_committed,
    }


def _prep_image(rec, args, proposer, filt):
    """Load + cap + encode one image and run the (expensive) selective-search
    proposer + filter ONCE. Sync (CPU); call via ``asyncio.to_thread``. Returns
    ``(data_url, pil_img, px_bboxes_full)`` or ``None`` on failure.

    ``px_bboxes_full`` is the full *unsampled* filtered proposal list in pixel
    space; :func:`_sample_proposals_rel` subsamples it (cheap) per generated MCQ
    so multiple MCQs on the same image get diverse region hints without re-running
    selective search."""
    image_path = _pick_image_path(rec, args.image_key)
    if not image_path:
        return None
    try:
        full = _resolve_image_path(args.image_root, image_path)
        image = Image.open(full)
        if image.mode != "RGB":
            image = image.convert("RGB")
        image = _cap_image_edge(image, args.max_image_edge)
        image.load()
        data_url = _pil_to_data_url(image)
        px_bboxes_full = filt.filter(image, proposer.propose(image)) if proposer is not None else []
    except Exception as e:  # noqa: BLE001
        logger.warning("collect_mcqs: skipping %s: %s", image_path, e)
        return None
    return data_url, image, px_bboxes_full


def _sample_proposals_rel(px_bboxes_full, image_size, sample_k, rng, family) -> list[list[int]]:
    """Subsample the pre-computed filtered proposals and convert them into the
    challenger family's tool coordinate frame (qwen3_vl: 0-1000 grounding
    scale; qwen2_5_vl: absolute pixels). Cheap (no selective search); called
    once per generated MCQ so each MCQ on the same image gets a different
    region subset."""
    px_bboxes = px_bboxes_full
    if sample_k is not None and len(px_bboxes) > sample_k:
        px_bboxes = rng.sample(px_bboxes, sample_k)
    w, h = image_size
    return [list(b) for b in _vlm.format_proposals_for_prompt(px_bboxes, w, h, family)]


async def _process_one(
    rec,
    args,
    challenger,
    chal_client,
    chal_model,
    solver_client: SolverClient,
    proposer,
    filt,
    sample_k,
    rng,
    sem: asyncio.Semaphore,
    gen_k: int = 1,
) -> list[dict]:
    """Generate ``gen_k`` MCQs for ``rec`` and solve each ``filter_k`` times.

    Returns a list of structured results ``{image_path, data_url, mcq_text,
    gold_label, stats}`` (``stats`` from :func:`_solve_stats`) -- one per MCQ that
    generated, parsed and solved cleanly (so the list may be shorter than
    ``gen_k``, or empty on a hard image-load failure). The image is loaded and the
    selective-search proposals computed ONCE; the ``gen_k`` MCQs reuse them, each
    drawing a fresh proposal subset so the questions differ. The difficulty-band
    filter and parquet-row build live in the callers, so the same routine feeds
    both the main collection and the probe pass.
    """
    async with sem:
        prepped = await asyncio.to_thread(_prep_image, rec, args, proposer, filt)
        if prepped is None:
            return []
        data_url, pil_img, px_bboxes_full = prepped
        image_path = _pick_image_path(rec, args.image_key)

        async def _one_mcq() -> dict | None:
            proposals_rel = (
                _sample_proposals_rel(px_bboxes_full, pil_img.size, sample_k, rng, challenger.family)
                if proposer is not None else []
            )
            msgs = challenger.build_messages(proposals=proposals_rel or None)
            system_prompt = msgs[0]["content"]
            user_text = msgs[1]["content"]

            try:
                final_text = await _challenge_tool(
                    chal_client,
                    chal_model,
                    data_url,
                    pil_img,
                    system_prompt,
                    user_text,
                    max_turns=args.challenger_max_turns,
                    temperature=args.challenger_temperature,
                    max_tokens=args.challenger_max_tokens,
                    repetition_penalty=args.challenger_repetition_penalty,
                    family=challenger.family,
                )
            except Exception as e:  # noqa: BLE001
                logger.warning("collect_mcqs: challenger generation failed: %s", e)
                return None

            mcq = challenger.parse_response(final_text)
            if mcq is None:
                return None

            try:
                results = await solver_client.solve_many(data_url, mcq["text"])
            except Exception as e:  # noqa: BLE001
                logger.warning("collect_mcqs: solver difficulty-filter failed: %s", e)
                return None

            return {
                "image_path": image_path,
                "data_url": data_url,
                "mcq_text": mcq["text"],
                "gold_label": mcq["label"],
                "stats": _solve_stats(results, mcq["label"]),
            }

        out = await asyncio.gather(*[_one_mcq() for _ in range(gen_k)])
        return [r for r in out if r is not None]


def _aggregate_stats(stats: list[dict]) -> dict:
    """Summarize a population of per-MCQ stats (see :func:`_solve_stats`)."""
    if not stats:
        return {"n": 0}
    pr = [s["pass_rate"] for s in stats]
    bands = {"=0": 0, "(0,0.25)": 0, "[0.25,0.75]": 0, "(0.75,1)": 0, "=1": 0}
    for p in pr:
        if p <= 0.0:
            bands["=0"] += 1
        elif p < 0.25:
            bands["(0,0.25)"] += 1
        elif p <= 0.75:
            bands["[0.25,0.75]"] += 1
        elif p < 1.0:
            bands["(0.75,1)"] += 1
        else:
            bands["=1"] += 1
    n_no_commit = sum(1 for s in stats if s["n_committed"] == 0)
    return {
        "n": len(stats),
        "mean_pass_rate": statistics.mean(pr),
        "median_pass_rate": statistics.median(pr),
        "mean_uncertainty": statistics.mean(s["uncertainty"] for s in stats),
        "mean_margin": statistics.mean(s["margin"] for s in stats),
        "n_no_commit": n_no_commit,
        "no_commit_rate": n_no_commit / len(stats),
        "pass_rate_hist": bands,
    }


def _write_metrics(args, all_stats: list[dict], n_kept: int, output) -> None:
    """Write the per-round difficulty-metrics JSON + a one-line stdout summary."""
    kept_stats = [s for s in all_stats if s.get("kept")]
    payload = {
        "difficulty_band": [args.difficulty_low, args.difficulty_high],
        "filter_k": args.filter_k,
        "n_generated": len(all_stats),
        "n_kept": n_kept,
        "yield": (n_kept / len(all_stats)) if all_stats else 0.0,
        "all_generated": _aggregate_stats(all_stats),
        "kept": _aggregate_stats(kept_stats),
        "per_mcq": all_stats,
    }
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        json.dump(payload, f, indent=2)
    agg = payload["all_generated"]
    print(
        f"[collect_mcqs] metrics: n_generated={payload['n_generated']} "
        f"n_kept={payload['n_kept']} yield={payload['yield']:.3f} | all-generated "
        f"mean_pass_rate={agg.get('mean_pass_rate', 0):.3f} "
        f"mean_uncertainty={agg.get('mean_uncertainty', 0):.3f} "
        f"mean_margin={agg.get('mean_margin', 0):.3f} "
        f"no_commit_rate={agg.get('no_commit_rate', 0):.3f} -> {out}"
    )


async def _run_probe(
    args, challenger, chal_client, chal_model, solver_client, proposer, filt, sample_k, rng,
) -> None:
    """Fixed-image probe: run the same generate+solve over the first
    ``--probe-limit`` images with NO difficulty filter, recording each MCQ so a
    fixed image's question can be diffed across rounds."""
    probe_jsonl = args.probe_images_jsonl or args.images_jsonl
    records = list(_read_jsonl(probe_jsonl))
    if args.probe_limit is not None:
        records = records[: args.probe_limit]

    sem = asyncio.Semaphore(args.concurrency)
    # The probe tracks how a FIXED image's question evolves across rounds, so it
    # generates exactly one MCQ per image (gen_k=1) regardless of --mcqs-per-image.
    tasks = [
        _process_one(
            rec, args, challenger, chal_client, chal_model, solver_client,
            proposer, filt, sample_k, rng, sem, gen_k=1,
        )
        for rec in records
    ]
    out_rows: list[dict] = []
    for fut in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="probe"):
        for res in await fut:
            st = res["stats"]
            out_rows.append({
            "image_path": res["image_path"],
            "mcq_text": res["mcq_text"],
            "gold_label": res["gold_label"],
            "pass_rate": st["pass_rate"],
            "uncertainty": st["uncertainty"],
            "margin": st["margin"],
            "n_committed": st["n_committed"],
            "n_no_format": st["n_no_format"],
        })

    out = Path(args.probe_output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    print(f"[collect_mcqs] probe: wrote {len(out_rows)} MCQs (from {len(records)} images) -> {out}")


async def _main_async(args) -> None:
    challenger = get_challenger(args.challenger_type, family=args.challenger_family)

    proposer = filt = rng = None
    sample_k = None
    if args.challenger_type in _PROPOSAL_TYPES:
        proposer = get_proposer(
            "selective_search",
            mode=args.ss_mode,
            top_n=args.ss_top_n,
            thumbnail_max=args.ss_thumbnail_max,
        )
        filt = get_filter("info_intensity")
        rng = random.Random(args.sample_seed)
        sample_k = args.sample_k if args.challenger_type == "tool_zoom_in_sample" else None

    chal_model = args.challenger_model_name or _autodetect_model(args.challenger_api_url)
    chal_client = AsyncOpenAI(
        api_key=args.challenger_api_key,
        base_url=args.challenger_api_url,
        timeout=httpx.Timeout(args.request_timeout),
    )
    solver_client = SolverClient(
        api_url=args.solver_api_url,
        api_key=args.solver_api_key,
        model_name=args.solver_model_name,
        mode="tool",
        n_samples=args.filter_k,
        temperature=args.solver_temperature,
        repetition_penalty=args.solver_repetition_penalty,
        max_tokens=args.solver_max_tokens,
        max_tool_turns=args.solver_max_tool_turns,
        concurrency=args.solver_concurrency,
        family=args.solver_family,
    )

    records = list(_read_jsonl(args.images_jsonl))
    if args.limit is not None:
        records = records[: args.limit]
    if not args.keep_duplicates:
        seen: set[str] = set()
        deduped = []
        for rec in records:
            p = _pick_image_path(rec, args.image_key)
            if p and p in seen:
                continue
            if p:
                seen.add(p)
            deduped.append(rec)
        records = deduped

    sem = asyncio.Semaphore(args.concurrency)
    tasks = [
        _process_one(
            rec, args, challenger, chal_client, chal_model, solver_client,
            proposer, filt, sample_k, rng, sem, gen_k=args.mcqs_per_image,
        )
        for rec in records
    ]

    rows: list[dict] = []
    n_kept_mcqs = 0  # distinct MCQs (not rows — a cotrain MCQ produces 2 rows)
    all_stats: list[dict] = []  # one per solved MCQ (kept or dropped), for metrics
    for fut in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="collect_mcqs"):
        # Each image yields up to --mcqs-per-image MCQs (see _process_one).
        for res in await fut:
            st = res["stats"]
            kept = args.difficulty_low <= st["pass_rate"] <= args.difficulty_high
            if kept:
                n_kept_mcqs += 1
                if getattr(args, "solver_train_mode", "tool") == "both":
                    rows.extend(build_mixed_rows(
                        res["data_url"], res["mcq_text"], res["gold_label"],
                        st["pass_rate"], uncertainty=st["uncertainty"], margin=st["margin"],
                        direct_ratio=getattr(args, "solver_train_direct_ratio", 0.5),
                        family=args.solver_family,
                    ))
                else:
                    rows.append(build_solver_row(
                        res["data_url"], res["mcq_text"], res["gold_label"],
                        st["pass_rate"], uncertainty=st["uncertainty"], margin=st["margin"],
                        mode=getattr(args, "solver_train_mode", "tool"),
                        family=args.solver_family,
                    ))
            all_stats.append({"kept": kept, "gold_label": res["gold_label"], **st})
        if args.max_mcqs is not None and n_kept_mcqs >= args.max_mcqs:
            break

    # Write metrics + run the probe *before* the min-output check / parquet write,
    # so an empty/short collection still leaves the diagnostics that explain why.
    if args.metrics_output:
        _write_metrics(args, all_stats, len(rows), args.metrics_output)
    if args.probe_output:
        await _run_probe(
            args, challenger, chal_client, chal_model, solver_client,
            proposer, filt, sample_k, rng,
        )

    await chal_client.close()
    await solver_client.aclose()

    if len(rows) < args.min_output_rows:
        raise SystemExit(
            f"collect_mcqs: only {len(rows)} MCQs survived the difficulty filter "
            f"[{args.difficulty_low}, {args.difficulty_high}] (need >= "
            f"{args.min_output_rows}). Widen the band, lower --filter-k, or grow "
            f"the image pool. The Solver is likely too weak/strong early in "
            f"training; an empty parquet would crash slime's data loader."
        )

    write_parquet(rows, args.output)
    print(f"[collect_mcqs] wrote {len(rows)} MCQs (from {len(records)} images) -> {args.output}")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images-jsonl", required=True, type=Path, help="JSONL of {image_path, ...}.")
    p.add_argument("--image-root", type=Path, default=None, help="Prefix for relative image paths.")
    p.add_argument("--image-key", type=str, default=None, help="JSONL key for the image path (auto-detected).")
    p.add_argument("--output", required=True, type=Path, help="Output Solver-training parquet.")
    p.add_argument(
        "--challenger-type",
        choices=["naive", "tool_zoom_in", "tool_zoom_in_sample", "tool_zoom_in_free"],
        default="tool_zoom_in_sample",
    )

    # Model families (per side): the Challenger's family drives its prompts,
    # bbox convention, and crop math; the Solver's family drives the
    # difficulty-filter client and the training rows' system prompts.
    p.add_argument("--challenger-family", choices=sorted(_vlm.FAMILIES), default="qwen3_vl")
    p.add_argument("--solver-family", choices=sorted(_vlm.FAMILIES), default="qwen3_vl")

    # Servers
    p.add_argument("--challenger-api-url", type=str, default="http://127.0.0.1:30002/v1")
    p.add_argument("--challenger-api-key", type=str, default="EMPTY")
    p.add_argument("--challenger-model-name", type=str, default=None)
    p.add_argument("--solver-api-url", type=str, default="http://127.0.0.1:30001/v1")
    p.add_argument("--solver-api-key", type=str, default="EMPTY")
    p.add_argument("--solver-model-name", type=str, default=None)
    p.add_argument("--request-timeout", type=float, default=300.0)

    # Challenger generation sampling
    p.add_argument("--challenger-max-turns", type=int, default=6)
    p.add_argument("--challenger-temperature", type=float, default=1.0)
    p.add_argument("--challenger-max-tokens", type=int, default=4096)
    p.add_argument("--challenger-repetition-penalty", type=float, default=1.05)

    # Solver difficulty-filter sampling
    p.add_argument("--filter-k", type=int, default=8, help="Solver solves per MCQ for the difficulty estimate.")
    p.add_argument("--solver-temperature", type=float, default=1.0)
    p.add_argument("--solver-repetition-penalty", type=float, default=1.05)
    p.add_argument("--solver-max-tokens", type=int, default=10240)
    p.add_argument("--solver-max-tool-turns", type=int, default=5)
    p.add_argument("--solver-concurrency", type=int, default=32)

    # Difficulty band (R-Zero curriculum)
    p.add_argument("--difficulty-low", type=float, default=0.25)
    p.add_argument("--difficulty-high", type=float, default=0.75)

    # Image / proposer pipeline (mirror data_prep.py defaults)
    p.add_argument("--max-image-edge", type=int, default=1024)
    p.add_argument("--ss-mode", choices=["fast", "quality"], default="fast")
    p.add_argument("--ss-top-n", type=int, default=128)
    p.add_argument("--ss-thumbnail-max", type=int, default=500)
    p.add_argument("--sample-k", type=int, default=2)
    p.add_argument("--sample-seed", type=int, default=None)

    # Run control
    p.add_argument(
        "--mcqs-per-image", type=int, default=1,
        help="Generate this many MCQs per image (each draws a fresh proposal subset "
             "and is sampled independently), reusing one selective-search pass. Raise "
             "to grow the candidate pool fed to the difficulty filter without scanning "
             "more images.",
    )
    p.add_argument("--concurrency", type=int, default=8, help="Max images processed concurrently.")
    p.add_argument("--limit", type=int, default=None, help="Only process the first N images (smoke testing).")
    p.add_argument("--max-mcqs", type=int, default=None, help="Stop after this many kept MCQs.")
    p.add_argument("--min-output-rows", type=int, default=1, help="Fail if fewer than this many MCQs survive.")
    p.add_argument("--keep-duplicates", action="store_true", help="Keep multiple rows for the same image.")

    # Monitoring outputs (optional)
    p.add_argument(
        "--metrics-output", type=Path, default=None,
        help="Write per-round difficulty metrics JSON (pass-rate / uncertainty / "
             "margin over all generated + kept MCQs).",
    )
    p.add_argument(
        "--probe-output", type=Path, default=None,
        help="Write a probe JSONL: rerun generate+solve over a fixed image subset "
             "with NO band filter, to watch how the Challenger's questions evolve.",
    )
    p.add_argument(
        "--probe-images-jsonl", type=Path, default=None,
        help="Image pool for the probe pass (default: --images-jsonl).",
    )
    p.add_argument("--probe-limit", type=int, default=8, help="Probe the first N images of the probe pool.")

    # Solver training mode: controls what prompt regime(s) the output parquet rows use.
    p.add_argument(
        "--solver-train-mode",
        choices=["tool", "direct", "both"],
        default="tool",
        help="Prompt regime for Solver-training rows. 'tool' = image_zoom_in_tool "
        "multi-turn loop; 'direct' = single-turn answer (no tools); 'both' = "
        "emit both a tool-mode and a direct-mode row per MCQ so the Solver "
        "co-trains on both prompt regimes.  Default: tool (backward compatible).",
    )
    p.add_argument(
        "--solver-train-direct-ratio",
        type=float,
        default=0.5,
        help="When --solver-train-mode=both, controls which modes are emitted: "
        "0.0 = tool-only, 1.0 = direct-only, any value in (0,1) = both modes "
        "(one row each). Default 0.5 = both. Only meaningful with 'both'.",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    asyncio.run(_main_async(args))


if __name__ == "__main__":
    main()
