"""Prepare a Challenger training parquet from a JSONL of image paths.

Ported from ``challenger_rl/data_prep.py``, with the per-variant behavior now
coming from the agent plugin (``needs_proposals`` / ``subsample_proposals`` /
``build_messages``) and the proposer/filter from the config, so a new agent
or proposal source plugs in without touching this module.

Output schema (matches slime's expectations with ``--input-key messages
--multimodal-keys '{"image": "images"}' --apply-chat-template
--metadata-key metadata``):

    - ``messages``: the agent's chat input (system + user with one ``<image>``
      placeholder), built per row by ``agent.build_messages``.
    - ``images``: exactly one ``data:image/png;base64,...`` URL.
    - ``metadata``: carries ``image_data_url`` (so the reward can hand the same
      URL to the served Solver), ``proposals_rel`` (in the model's tool
      coordinate frame), plus pass-through keys from the input jsonl.
    - ``category``: logging/filtering label.
"""

from __future__ import annotations

import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

from examples.marvo.data.images import (
    BaseFilter,
    BaseProposer,
    cap_image_edge,
    pick_image_path,
    pil_to_data_url,
    read_jsonl,
    resolve_image_path,
)
from examples.marvo.models import geometry


@dataclass
class PrepJob:
    """One parquet-build job; the orchestrator constructs this from the config."""

    input: str
    output: str
    # Plugin wiring (names or dotted paths; workers re-construct from these).
    model: str
    agent: str
    agent_params: dict
    image_root: str = ""
    image_key: str = ""
    max_image_edge: int = 1024
    proposer: BaseProposer | None = None
    filt: BaseFilter | None = None
    sample_k: int = 2
    sample_seed: int | None = None
    keep_duplicates: bool = False
    limit: int | None = None
    offset: int = 0
    cycle: bool = False
    shuffle_seed: int | None = None
    category: str = ""
    num_workers: int = 32


# --- Parallel per-image processing -------------------------------------------
# Selective-search proposals (OpenCV) dominate prep for the proposal-surfacing
# variants and run per image, so images fan out across a process pool. Each
# worker builds its own agent/proposer/filter once (via the initializer) and
# pins OpenCV to a single thread.
_WORKER: dict = {}


def _worker_init(model, agent, agent_params, needs_proposals, proposer_spec, filter_spec):
    try:
        import cv2
        cv2.setNumThreads(1)
    except Exception:
        pass
    from examples.marvo.agents import get_agent
    from examples.marvo.data.images import get_filter, get_proposer
    from examples.marvo.models import get_model

    _WORKER["agent"] = get_agent(agent, get_model(model), **agent_params)
    _WORKER["needs_proposals"] = needs_proposals
    if needs_proposals:
        pspec = dict(proposer_spec or {"name": "selective_search"})
        fspec = dict(filter_spec or {"name": "info_intensity"})
        _WORKER["proposer"] = get_proposer(pspec.pop("name"), **pspec)
        _WORKER["filt"] = get_filter(fspec.pop("name"), **fspec)
    else:
        _WORKER["proposer"] = _WORKER["filt"] = None


def _proposals_for_image(image, proposer, filt, sample_k, rng, model):
    """Propose -> filter -> optional subsample; return proposals in the model's
    tool coordinate frame (the format the prompt and the tool expect)."""
    px_bboxes = filt.filter(image, proposer.propose(image))
    if sample_k is not None and len(px_bboxes) > sample_k:
        px_bboxes = rng.sample(px_bboxes, sample_k)
    w, h = image.size
    return [list(b) for b in geometry.format_proposals_for_prompt(px_bboxes, w, h, model)]


def _process_record(task, *, image_root, image_key, max_image_edge, sample_k,
                    sample_seed, category):
    """Process one (index, record) -> ('ok', row) | ('skip', image_path, err)."""
    idx, rec = task
    image_path = pick_image_path(rec, image_key or None)
    try:
        full = resolve_image_path(image_root or None, image_path)
        image = Image.open(full)
        if image.mode != "RGB":
            image = image.convert("RGB")
        image = cap_image_edge(image, max_image_edge)
        data_url = pil_to_data_url(image)
        if _WORKER["needs_proposals"]:
            # Seed the subsample RNG per record (not a shared running RNG) so the
            # kept-region choice doesn't depend on worker/order.
            rng = random.Random() if sample_seed is None else random.Random(sample_seed * 1_000_003 + idx)
            proposals_rel = _proposals_for_image(
                image, _WORKER["proposer"], _WORKER["filt"], sample_k, rng,
                _WORKER["agent"].model,
            )
        else:
            proposals_rel = []
    except Exception as e:  # noqa: BLE001
        return ("skip", str(image_path), str(e))

    messages = _WORKER["agent"].build_messages(
        proposals=proposals_rel or None, image_size=image.size,
    )
    metadata = {k: v for k, v in rec.items() if k not in ("image_path", "image")}
    metadata["image_data_url"] = data_url
    metadata.setdefault("image_path", str(image_path))
    metadata["proposals_rel"] = proposals_rel
    cat = rec.get("category") or category or _WORKER["agent"].name
    return ("ok", {"messages": messages, "images": [data_url], "metadata": metadata, "category": cat})


def run_prep(job: PrepJob) -> int:
    """Build the parquet; returns the number of rows written."""
    from examples.marvo.agents import get_agent
    from examples.marvo.models import get_model

    agent = get_agent(job.agent, get_model(job.model), **job.agent_params)
    needs_proposals = agent.needs_proposals
    sample_k = job.sample_k if agent.subsample_proposals else None

    # Select which records to convert: dedup by image path (unless
    # keep_duplicates), optionally deterministically shuffle, then take the
    # [offset : offset+limit] slice (cyclically when asked). Per-round disjoint
    # slices (fixed shuffle_seed, stepped offset) let each round train on a
    # DIFFERENT subset of the pool.
    selected: list[dict] = []
    seen: set[str] = set()
    for rec in read_jsonl(job.input):
        image_path = pick_image_path(rec, job.image_key or None)
        if not image_path:
            continue
        if not job.keep_duplicates and image_path in seen:
            continue
        seen.add(image_path)
        selected.append(rec)
    if job.shuffle_seed is not None:
        random.Random(job.shuffle_seed).shuffle(selected)
    n_total = len(selected)
    if job.cycle and job.limit is not None and n_total > 0:
        start = job.offset % n_total
        selected = [selected[(start + i) % n_total] for i in range(job.limit)]
    else:
        if job.offset:
            selected = selected[job.offset:]
        if job.limit is not None:
            selected = selected[: job.limit]

    rows: list[dict] = []
    skipped = 0
    tasks = list(enumerate(selected))
    worker = partial(
        _process_record,
        image_root=job.image_root,
        image_key=job.image_key,
        max_image_edge=job.max_image_edge,
        sample_k=sample_k,
        sample_seed=job.sample_seed,
        category=job.category,
    )
    proposer_spec = filter_spec = None
    if needs_proposals:
        proposer_spec = _spec_of(job.proposer, "selective_search")
        filter_spec = _spec_of(job.filt, "info_intensity")
    init_args = (
        job.model, job.agent, job.agent_params, needs_proposals,
        proposer_spec, filter_spec,
    )

    def _consume(results):
        nonlocal skipped
        for res in tqdm(results, total=len(tasks), desc="challenger_prep"):
            if res[0] == "ok":
                rows.append(res[1])
            else:
                print(f"[challenger_prep] skipping {res[1]}: {res[2]}")
                skipped += 1

    n_workers = max(1, job.num_workers)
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
        raise RuntimeError(
            f"challenger_prep: no usable rows from {job.input} (skipped={skipped})"
        )

    out = Path(job.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out, index=False)
    print(f"[challenger_prep] wrote {len(rows)} rows ({skipped} skipped) -> {out}")
    return len(rows)


def _spec_of(instance, default_name: str) -> dict:
    """Serialize a proposer/filter instance back to a name+params spec for workers."""
    if instance is None:
        return {"name": default_name}
    spec = {"name": instance.name}
    for k, v in vars(instance).items():
        spec[k] = v
    return spec


__all__ = ["PrepJob", "run_prep"]
