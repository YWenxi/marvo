"""V* bench runner for the experimental PyVision harness.

Runs the vstar questions through one or more episode modes
(``direct`` / ``pyvision`` / ``current``) against a served sglang model
(native ``/generate`` API) and reports per-mode accuracy.

Example:
    PYTHONPATH=/root/slime-rzero python3 -m examples.marvo.experimental.eval_vstar \
        --api-url http://124.16.111.234:30000 \
        --modes direct,pyvision --n 30 --concurrency 16

Outputs (under ``--out-dir``):
    traces_<mode>.jsonl   one line per question: id, label, pred, correct,
                          status, num_turns, num_code_execs, full trace
    summary.json          per-mode accuracy + status breakdown
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import time
from io import BytesIO
from pathlib import Path

import httpx
from PIL import Image

from examples.marvo.experimental.pyvision_harness import (
    EpisodeResult,
    image_to_data_uri,
    load_prompt_templates,
    run_current_episode,
    run_direct_episode,
    run_pyvision_episode,
)

logger = logging.getLogger(__name__)

DEFAULT_QUESTIONS = "/root/slime-rzero/datasets/vstar_bench/test_questions.jsonl"
DEFAULT_IMAGE_ROOT = "/root/slime-rzero/datasets/vstar_bench"
DEFAULT_OUT_DIR = str(Path(__file__).resolve().parent / "results")


def load_questions(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _mime_for(path: str) -> str:
    return "image/png" if path.lower().endswith(".png") else "image/jpeg"


async def run_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    args: argparse.Namespace,
    templates: dict[str, str],
    mode: str,
    q: dict,
) -> dict:
    image_path = str(Path(args.image_root) / q["image"])
    async with sem:
        try:
            raw = await asyncio.to_thread(Path(image_path).read_bytes)

            def _prepare() -> tuple[bytes, Image.Image, str]:
                img = Image.open(BytesIO(raw))
                img.load()
                if args.max_image_edge and max(img.size) > args.max_image_edge:
                    scale = args.max_image_edge / max(img.size)
                    img = img.resize(
                        (round(img.size[0] * scale), round(img.size[1] * scale)),
                        Image.LANCZOS,
                    )
                    buf = BytesIO()
                    img.convert("RGB").save(buf, format="JPEG", quality=95)
                    return buf.getvalue(), img, "image/jpeg"
                return raw, img, _mime_for(image_path)

            send_bytes, pil_img, mime = await asyncio.to_thread(_prepare)
            image_uri = image_to_data_uri(send_bytes, mime)

            async def one_sample() -> EpisodeResult:
                if mode == "direct":
                    return await run_direct_episode(
                        client, args.api_url, question=q["text"], image_uri=image_uri,
                        templates=templates, temperature=args.temperature,
                        max_new_tokens=args.max_new_tokens,
                    )
                if mode == "pyvision":
                    return await run_pyvision_episode(
                        client, args.api_url, question=q["text"], image_uri=image_uri,
                        pil_img=pil_img, templates=templates,
                        temperature=args.temperature,
                        max_new_tokens=args.max_new_tokens,
                        max_code_turns=args.max_code_turns,
                        repetition_penalty=args.repetition_penalty,
                        grounding_hint=args.grounding_hint,
                        first_impression=args.first_impression,
                    )
                if mode == "current":
                    return await run_current_episode(
                        client, args.api_url, question=q["text"], image_uri=image_uri,
                        pil_img=pil_img, temperature=args.temperature,
                        max_new_tokens=args.max_new_tokens,
                        max_tool_turns=args.max_tool_turns,
                        repetition_penalty=args.repetition_penalty,
                    )
                raise ValueError(f"unknown mode {mode!r}")

            samples = [await one_sample() for _ in range(max(1, args.n_samples))]
            # Majority vote over extracted letters; ties break toward the first
            # sample. A question is correct iff the voted letter is correct.
            votes = [s.pred_letter for s in samples if s.pred_letter]
            if votes:
                counts: dict[str, int] = {}
                for v in votes:
                    counts[v] = counts.get(v, 0) + 1
                top = max(counts.values())
                winners = [v for v, c in counts.items() if c == top]
                voted = votes[0] if len(winners) > 1 else winners[0]
                if len(winners) > 1 and votes[0] not in winners:
                    voted = winners[0]
            else:
                voted = None
            res = samples[0]
            res.pred_letter = voted
            res.num_turns = sum(s.num_turns for s in samples)
            res.num_code_execs = sum(s.num_code_execs for s in samples)
            res.status = "success" if voted else "no_format"
            if args.n_samples > 1:
                res.trace = res.trace + [
                    {"role": "harness", "text": f"majority vote: {votes} -> {voted}"}
                ]
        except Exception as e:  # noqa: BLE001
            logger.exception("question %s mode %s failed", q["question_id"], mode)
            res = EpisodeResult(pred_letter=None, final_text="", status="error", error=str(e))

    return {
        "question_id": q["question_id"],
        "category": q.get("category"),
        "label": q["label"],
        "pred": res.pred_letter,
        "correct": res.pred_letter == q["label"],
        "status": res.status,
        "error": res.error,
        "num_turns": res.num_turns,
        "num_code_execs": res.num_code_execs,
        "final_text": res.final_text,
        "trace": res.trace if args.save_traces else None,
    }


async def run_mode(
    client: httpx.AsyncClient,
    args: argparse.Namespace,
    templates: dict[str, str],
    mode: str,
    questions: list[dict],
) -> dict:
    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.time()
    tasks = [run_one(client, sem, args, templates, mode, q) for q in questions]
    results: list[dict] = []
    for fut in asyncio.as_completed(tasks):
        r = await fut
        results.append(r)
        n = len(results)
        if n % 10 == 0 or n == len(questions):
            acc = sum(x["correct"] for x in results) / n
            logger.info("[%s] %d/%d done, running acc=%.3f", mode, n, len(questions), acc)
    def _qid_key(x: dict):
        qid = str(x["question_id"])
        if qid.isdigit():
            return (0, int(qid), "")
        m = re.search(r"(\d+)$", qid)
        return (1, qid[: m.start()] if m else qid, m.group(1).zfill(10) if m else "")

    results.sort(key=_qid_key)

    n = len(results)
    acc = sum(x["correct"] for x in results) / n if n else 0.0
    by_cat: dict[str, list[bool]] = {}
    for x in results:
        by_cat.setdefault(x["category"] or "?", []).append(x["correct"])
    status_counts: dict[str, int] = {}
    for x in results:
        status_counts[x["status"]] = status_counts.get(x["status"], 0) + 1
    code_execs = [x["num_code_execs"] for x in results]
    summary = {
        "mode": mode,
        "num_questions": n,
        "accuracy": acc,
        "elapsed_s": round(time.time() - t0, 1),
        "status_counts": status_counts,
        "avg_code_execs": sum(code_execs) / n if n else 0.0,
        "per_category": {c: sum(v) / len(v) for c, v in sorted(by_cat.items())},
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"traces_{mode}.jsonl", "w") as f:
        for x in results:
            f.write(json.dumps(x) + "\n")
    return summary


async def amain(args: argparse.Namespace) -> None:
    questions = load_questions(args.questions)
    if args.qids:
        keep = {q.strip() for q in args.qids.split(",")}
        questions = [q for q in questions if q["question_id"] in keep]
    if args.offset:
        questions = questions[args.offset:]
    if args.n:
        questions = questions[: args.n]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    templates = load_prompt_templates()

    limits = httpx.Limits(max_connections=args.concurrency * 2, max_keepalive_connections=args.concurrency)
    async with httpx.AsyncClient(limits=limits) as client:
        summaries = []
        for mode in modes:
            summaries.append(await run_mode(client, args, templates, mode, questions))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summaries, f, indent=2)

    print("\n===== V* summary =====")
    print(f"questions: {len(questions)}  api: {args.api_url}  temp: {args.temperature}")
    for s in summaries:
        print(
            f"  {s['mode']:10s} acc={s['accuracy']:.4f}  "
            f"status={s['status_counts']}  avg_code_execs={s['avg_code_execs']:.2f}  "
            f"({s['elapsed_s']}s)"
        )
        for cat, a in s["per_category"].items():
            print(f"      {cat:20s} {a:.4f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--api-url", default="http://124.16.111.234:30000")
    p.add_argument("--modes", default="direct,pyvision")
    p.add_argument("--questions", default=DEFAULT_QUESTIONS)
    p.add_argument("--image-root", default=DEFAULT_IMAGE_ROOT)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--n", type=int, default=0, help="limit number of questions (0 = all)")
    p.add_argument("--n-samples", type=int, default=1,
                   help="samples per question; >1 enables majority vote")
    p.add_argument("--qids", default="", help="comma-separated question_ids to run")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--max-code-turns", type=int, default=8, help="pyvision mode cap")
    p.add_argument("--max-tool-turns", type=int, default=10, help="current mode cap")
    p.add_argument("--repetition-penalty", type=float, default=None)
    p.add_argument("--max-image-edge", type=int, default=0,
                   help="downscale input images to this max edge (0 = send raw bytes)")
    p.add_argument("--grounding-hint", action="store_true",
                   help="append the grid-display grounding scaffold to the pyvision prompt")
    p.add_argument("--first-impression", action="store_true",
                   help="capture a direct-answer prior per episode and use it at commit time")
    p.add_argument("--save-traces", action="store_true", default=True)
    p.add_argument("--no-save-traces", dest="save_traces", action="store_false")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(amain(args))


if __name__ == "__main__":
    main()
