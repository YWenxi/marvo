"""Driver: compose Proposer -> Filter -> Challenger over a list of images.

Reads a JSONL of images (each line ``{"image": "<rel path under image_root>"}``)
and emits a V*-schema MCQ JSONL ready for ``eval_solver.py``:

    {"image", "text", "label", "category", "question_id"}

Swap candidates by name on the CLI -- ``--proposer``, ``--filter``,
``--challenger`` -- and pass JSON kwargs via ``--*_kwargs``. Server connection
parameters (``--api_url``, ``--api_key``, ``--eval_model_name``) are auto-injected
into ``--challenger_kwargs`` if not already present, so the seed challenger can
be selected with no extra config.
"""

import argparse
import hashlib
import json
import multiprocessing
import os
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from challenger import get_challenger
from regional_propose import get_filter, get_proposer

multiprocessing.set_start_method("spawn", force=True)


parser = argparse.ArgumentParser()
parser.add_argument("--images_jsonl", type=str, required=True,
                    help='JSONL of {"image": "<rel path>"} entries (dedup by image).')
parser.add_argument("--image_root", type=str, required=True,
                    help='Directory used to resolve entry["image"] relative paths.')
parser.add_argument("--proposer", type=str, default="selective_search")
parser.add_argument("--proposer_kwargs", type=str, default="{}",
                    help="JSON dict of kwargs passed to the proposer constructor.")
parser.add_argument("--filter", type=str, default="passthrough")
parser.add_argument("--filter_kwargs", type=str, default="{}")
parser.add_argument("--challenger", type=str, default="naive_single_shot")
parser.add_argument("--challenger_kwargs", type=str, default="{}")
parser.add_argument("--api_url", type=str, default="http://127.0.0.1:30000/v1")
parser.add_argument("--api_key", type=str, default="EMPTY")
parser.add_argument("--eval_model_name", type=str, default=None,
                    help="Model id served by --api_url (autodetected if omitted).")
parser.add_argument("--save_path", type=str, required=True,
                    help="Output dir; writes mcq_questions.jsonl + run_meta.json.")
parser.add_argument("--num_workers", type=int, default=8)
parser.add_argument("--n_rolls", type=int, default=1,
                    help="Roll the challenger N times per image (independent samples).")
args = parser.parse_args()


# Per-worker singletons; built lazily on first call inside each spawned process.
_PROPOSER = None
_FILTER = None
_CHALLENGER = None


def _ensure_built() -> None:
    global _PROPOSER, _FILTER, _CHALLENGER
    if _PROPOSER is None:
        _PROPOSER = get_proposer(args.proposer, **json.loads(args.proposer_kwargs))
    if _FILTER is None:
        _FILTER = get_filter(args.filter, **json.loads(args.filter_kwargs))
    if _CHALLENGER is None:
        ch_kwargs = json.loads(args.challenger_kwargs)
        ch_kwargs.setdefault("api_url", args.api_url)
        ch_kwargs.setdefault("api_key", args.api_key)
        ch_kwargs.setdefault("eval_model_name", args.eval_model_name)
        _CHALLENGER = get_challenger(args.challenger, **ch_kwargs)


def _process_image(entry: dict) -> dict:
    """Returns ``{"records": [...], "trajectories": [...]}`` for one image.

    Runs the challenger ``--n_rolls`` times. The proposer/filter run once and
    their output is shared across rolls (deterministic for selective_search).
    Each trajectory has a ``question_ids`` list cross-linking back to its
    records (empty when the roll failed before emitting any).
    """
    _ensure_built()
    image_rel = entry["image"]
    image_path = os.path.join(args.image_root, image_rel)

    def _empty_traj(roll_idx: int, status: str, error: str,
                    proposals_for_traj: list | None = None) -> dict:
        return {
            "image": image_rel,
            "challenger": _CHALLENGER.name,
            "roll_idx": roll_idx,
            "question_ids": [],
            "status": status,
            "messages": [],
            "error": error,
            "proposals": [list(b) for b in (proposals_for_traj or [])],
        }

    try:
        image = Image.open(image_path)
        image.load()
    except Exception as e:
        print(f"[run_challenger] failed to open {image_path}: {e}")
        return {"records": [], "trajectories": [_empty_traj(0, "image_open_error", str(e))]}

    try:
        proposals = _PROPOSER.propose(image)
        proposals = _FILTER.filter(image, proposals)
    except Exception as e:
        print(f"[run_challenger] proposer/filter error for {image_rel}: {e}")
        return {"records": [], "trajectories": [_empty_traj(0, "proposer_error", str(e))]}

    out_records: list[dict] = []
    trajectories: list[dict] = []
    for roll_idx in range(args.n_rolls):
        try:
            records, trajectory = _CHALLENGER.generate(image, image_rel, proposals)
        except Exception as e:
            print(f"[run_challenger] challenger error for {image_rel} (roll {roll_idx}): {e}")
            trajectories.append(_empty_traj(roll_idx, "pipeline_error", str(e), proposals))
            continue

        qids: list[str] = []
        for rec_idx, rec in enumerate(records):
            rec = dict(rec)
            qid_seed = f"{image_rel}|{args.challenger}|roll{roll_idx}|rec{rec_idx}"
            rec.setdefault("question_id", hashlib.sha1(qid_seed.encode()).hexdigest()[:16])
            rec.setdefault("category", _CHALLENGER.name)
            rec.setdefault("proposals", [list(b) for b in proposals])
            rec.setdefault("roll_idx", roll_idx)
            qids.append(rec["question_id"])
            out_records.append(rec)

        traj_entry = {
            "image": image_rel,
            "challenger": _CHALLENGER.name,
            "roll_idx": roll_idx,
            "question_ids": qids,
            "proposals": [list(b) for b in proposals],
            **trajectory,
        }
        trajectories.append(traj_entry)

    return {"records": out_records, "trajectories": trajectories}


def _load_image_list(path: str) -> list[dict]:
    seen: set[str] = set()
    out: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            img = entry["image"]
            if img in seen:
                continue
            seen.add(img)
            out.append(entry)
    return out


def main() -> None:
    save_path = Path(args.save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    entries = _load_image_list(args.images_jsonl)
    print(f"[run_challenger] {len(entries)} images <- {args.images_jsonl}")

    meta = {
        "proposer": args.proposer,
        "proposer_kwargs": json.loads(args.proposer_kwargs),
        "filter": args.filter,
        "filter_kwargs": json.loads(args.filter_kwargs),
        "challenger": args.challenger,
        "challenger_kwargs": json.loads(args.challenger_kwargs),
        "n_rolls": args.n_rolls,
        "api_url": args.api_url,
        "eval_model_name": args.eval_model_name,
        "image_root": args.image_root,
        "images_jsonl": args.images_jsonl,
        "num_images": len(entries),
    }
    (save_path / "run_meta.json").write_text(json.dumps(meta, indent=2))

    out_path = save_path / "mcq_questions.jsonl"
    traj_path = save_path / "challenger_trajectories.jsonl"
    n_records = 0
    n_traj = 0
    n_failed = 0
    with multiprocessing.Pool(processes=args.num_workers) as pool, \
            open(out_path, "w") as f_mcq, \
            open(traj_path, "w") as f_traj, \
            tqdm(total=len(entries), desc=f"Challenger {args.challenger}") as pbar:
        for result in pool.imap_unordered(_process_image, entries):
            for rec in result["records"]:
                f_mcq.write(json.dumps(rec) + "\n")
                n_records += 1
            for traj in result["trajectories"]:
                f_traj.write(json.dumps(traj) + "\n")
                n_traj += 1
                if traj.get("status") != "success":
                    n_failed += 1
            f_mcq.flush()
            f_traj.flush()
            pbar.update(1)

    print(f"[run_challenger] wrote {n_records} MCQs -> {out_path}")
    print(f"[run_challenger] wrote {n_traj} trajectories ({n_failed} non-success) -> {traj_path}")


if __name__ == "__main__":
    main()
