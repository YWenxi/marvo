#!/usr/bin/env python3
"""Build and serve an interactive token-level viewer for rollout debug dumps.

The viewer consumes a rollout debug dump `.pt` file (produced by
`save_debug_rollout_data`), decodes every token with the model tokenizer, and
writes a compact JSON cache plus a self-contained HTML viewer next to the
source file.  The viewer lines up, per response token, the ``token_id``, the
decoded ``text``, the rollout ``log prob`` (and derived probability), and the
``loss_mask`` so generated results can be inspected token by token.

Alignment model (matches slime's Sample dump):
    tokens            = prompt_tokens + response_tokens   (full sequence)
    response_length   = number of response tokens (the tail of `tokens`)
    rollout_log_probs = one log prob per response token   (len == response_length)
    loss_mask         = optional 0/1 per response token    (len == response_length)
"""

from __future__ import annotations

import argparse
import base64
import functools
import io
import json
import math
import pickle
import socketserver
import sys
import time
import types
from dataclasses import dataclass
from http.server import SimpleHTTPRequestHandler
from pathlib import Path
from typing import Any

import torch


CACHE_VERSION = 2

# Default longest-edge (pixels) for image thumbnails embedded in the JSON cache.
DEFAULT_IMAGE_MAX_EDGE = 512


# --------------------------------------------------------------------------- #
# Robust unpickling (mirrors trace_timeline_viewer.py): substitute any missing
# pickle globals with dummy classes so dumps from arbitrary code still load.
# --------------------------------------------------------------------------- #
class _MissingPickleObject:
    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)
            return
        self.__dict__["_raw_state"] = state


_MISSING_PICKLE_GLOBALS: set[tuple[str, str]] = set()


def _ensure_dummy_module(module_name: str) -> types.ModuleType:
    module = sys.modules.get(module_name)
    if isinstance(module, types.ModuleType):
        return module
    module = types.ModuleType(module_name)
    sys.modules[module_name] = module
    if "." in module_name:
        parent_name, child_name = module_name.rsplit(".", 1)
        parent = _ensure_dummy_module(parent_name)
        setattr(parent, child_name, module)
    return module


def _make_dummy_pickle_global(module_name: str, name: str) -> type[_MissingPickleObject]:
    module = _ensure_dummy_module(module_name)
    existing = getattr(module, name, None)
    if isinstance(existing, type):
        return existing
    dummy_type = type(name, (_MissingPickleObject,), {"__module__": module_name})
    setattr(module, name, dummy_type)
    _MISSING_PICKLE_GLOBALS.add((module_name, name))
    return dummy_type


class _DummyFallbackUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        try:
            return super().find_class(module, name)
        except (AttributeError, ImportError, ModuleNotFoundError):
            return _make_dummy_pickle_global(module, name)


_DUMMY_FALLBACK_PICKLE_MODULE = types.SimpleNamespace(
    __name__="pickle",
    Unpickler=_DummyFallbackUnpickler,
    load=pickle.load,
    loads=pickle.loads,
)


@dataclass
class ViewerPaths:
    pt_path: Path
    cache_path: Path
    html_path: Path


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, torch.Tensor):
        return _json_safe(value.tolist())
    return str(value)


def _compact_text(value: Any, max_len: int = 4000) -> Any:
    value = _json_safe(value)
    if not isinstance(value, str):
        return value
    if len(value) <= max_len:
        return value
    return f"{value[:max_len]}...<truncated:{len(value)}>"


def _to_list(value: Any) -> list[Any] | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return None


def _to_sample_dict(sample: Any) -> dict[str, Any]:
    if hasattr(sample, "to_dict"):
        try:
            sample = sample.to_dict()
        except Exception:
            pass
    if isinstance(sample, dict):
        return sample
    result: dict[str, Any] = {}
    for key in (
        "group_index",
        "index",
        "prompt",
        "response",
        "tokens",
        "response_length",
        "reward",
        "loss_mask",
        "rollout_log_probs",
        "status",
        "label",
        "metadata",
        "weight_versions",
        "spec_info",
        "prefix_cache_info",
    ):
        if hasattr(sample, key):
            result[key] = getattr(sample, key)
    return result


# --------------------------------------------------------------------------- #
# Image recovery (multimodal rollouts)
#
# A rollout sample carries the raw images the model actually saw under
# ``multimodal_inputs["images"]`` (PIL images, incl. any multi-turn crops).  We
# fall back to ``metadata["image_data_url"]`` (base64 data URL of the original)
# and ``metadata["image_path"]`` (a file on disk).  Each image shows up in the
# token stream as a run of ``<|image_pad|>`` ids bracketed by vision markers, so
# we can line recovered images up against those runs to confirm the rollout is
# wired correctly.
# --------------------------------------------------------------------------- #
def _coerce_to_pil(obj: Any, base_dir: Path | None):
    """Best-effort conversion of an arbitrary image reference into a PIL image."""
    from PIL import Image

    # Already a PIL image (duck-typed so we don't care about the exact class).
    if hasattr(obj, "save") and hasattr(obj, "size") and hasattr(obj, "mode"):
        return obj
    if isinstance(obj, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(obj)))
    if isinstance(obj, dict):
        for key in ("image", "image_url", "url", "bytes", "data", "path"):
            if key in obj and obj[key] is not None:
                return _coerce_to_pil(obj[key], base_dir)
        return None
    if isinstance(obj, str):
        s = obj
        if s.startswith("data:"):
            try:
                s = s.split(",", 1)[1]
            except IndexError:
                return None
            return Image.open(io.BytesIO(base64.b64decode(s)))
        if s.startswith("file://"):
            s = s[len("file://") :]
        candidates = [Path(s)]
        if base_dir is not None and not Path(s).is_absolute():
            candidates.append(base_dir / s)
        for cand in candidates:
            try:
                if cand.exists():
                    return Image.open(cand)
            except OSError:
                pass
        # Last resort: maybe it is raw (non-prefixed) base64.
        try:
            return Image.open(io.BytesIO(base64.b64decode(s, validate=True)))
        except Exception:
            return None
    return None


def _encode_thumb(image, max_edge: int) -> dict[str, Any]:
    """Resize to a bounded thumbnail and encode as a JPEG data URL.

    Returns the embeddable ``data_url`` plus the original (pre-resize) pixel
    dimensions so the viewer can report the true image size.
    """
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    orig_w, orig_h = image.size
    longest = max(orig_w, orig_h) or 1
    if max_edge and longest > max_edge:
        scale = max_edge / longest
        image = image.resize((max(1, round(orig_w * scale)), max(1, round(orig_h * scale))))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=80)
    data_url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"data_url": data_url, "width": orig_w, "height": orig_h}


def _extract_sample_images(sample: dict[str, Any], base_dir: Path | None, max_edge: int) -> list[dict[str, Any]]:
    """Recover every image referenced by a sample, in token order where possible."""
    raw: list[Any] = []
    mm = sample.get("multimodal_inputs")
    if isinstance(mm, dict):
        images = mm.get("images")
        if isinstance(images, (list, tuple)):
            raw.extend(images)
        elif images is not None:
            raw.append(images)
    if not raw:
        metadata = sample.get("metadata") or {}
        if isinstance(metadata, dict):
            if metadata.get("image_data_url"):
                raw.append(metadata["image_data_url"])
            elif metadata.get("image_path"):
                raw.append(metadata["image_path"])

    out: list[dict[str, Any]] = []
    for obj in raw:
        try:
            pil = _coerce_to_pil(obj, base_dir)
        except Exception:
            pil = None
        if pil is None:
            continue
        try:
            out.append(_encode_thumb(pil, max_edge))
        except Exception:
            continue
    return out


def _image_token_ids(tokenizer) -> dict[str, int]:
    """Resolve the vision/image placeholder token ids (Qwen-VL family)."""
    unk = getattr(tokenizer, "unk_token_id", None)
    ids: dict[str, int] = {}
    for name in ("<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"):
        try:
            tid = tokenizer.convert_tokens_to_ids(name)
        except Exception:
            tid = None
        if tid is None or tid < 0 or tid == unk:
            continue
        ids[name] = int(tid)
    return ids


def _find_image_blocks(tokens: list[int], pad_ids: set[int]) -> list[dict[str, int]]:
    """Locate contiguous runs of image/video pad tokens (one run per image)."""
    blocks: list[dict[str, int]] = []
    if not pad_ids:
        return blocks
    i, n = 0, len(tokens)
    while i < n:
        if tokens[i] in pad_ids:
            j = i
            while j < n and tokens[j] in pad_ids:
                j += 1
            blocks.append({"start": i, "end": j - 1, "pad_count": j - i})
            i = j
        else:
            i += 1
    return blocks


# --------------------------------------------------------------------------- #
# Tokenizer discovery / loading
# --------------------------------------------------------------------------- #
def _looks_like_tokenizer_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    return any((path / name).exists() for name in ("tokenizer_config.json", "tokenizer.json", "vocab.json"))


def _discover_tokenizer(pt_path: Path, explicit: str | None) -> str:
    if explicit:
        return explicit
    # Walk up from both the dump location and this file looking for a
    # pretrained_models/ directory with a single (or VL) tokenizer.
    search_roots: list[Path] = []
    for base in (pt_path.parent, Path(__file__).resolve().parent):
        cur = base
        for _ in range(6):
            search_roots.append(cur)
            if cur.parent == cur:
                break
            cur = cur.parent
    seen: set[Path] = set()
    candidates: list[Path] = []
    for root in search_roots:
        models_dir = root / "pretrained_models"
        if models_dir in seen or not models_dir.is_dir():
            continue
        seen.add(models_dir)
        for child in sorted(models_dir.iterdir()):
            if _looks_like_tokenizer_dir(child):
                candidates.append(child)
    if not candidates:
        raise SystemExit(
            "Could not auto-detect a tokenizer. Pass --tokenizer <path-or-hf-id> "
            "(e.g. pretrained_models/Qwen3-VL-4B-Instruct)."
        )
    # Prefer a VL/Instruct checkpoint when several are present.
    for pref in ("qwen3-vl", "vl-instruct", "instruct", "vl"):
        for cand in candidates:
            if pref in cand.name.lower():
                return str(cand)
    return str(candidates[0])


def _load_tokenizer(tokenizer_id: str):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(f"transformers is required to decode tokens: {exc}")
    return AutoTokenizer.from_pretrained(tokenizer_id, trust_remote_code=True)


def _build_id_text_map(tokenizer, token_ids: set[int]) -> dict[str, str]:
    """Decode each unique id once into a readable display string."""
    id_text: dict[str, str] = {}
    special = set(getattr(tokenizer, "all_special_ids", []) or [])
    for tid in token_ids:
        try:
            text = tokenizer.decode([tid], skip_special_tokens=False)
        except Exception:
            text = ""
        if (not text or "�" in text) and tid not in special:
            # Byte-level token that is not standalone-decodable: fall back to
            # the raw token piece so the cell is never empty.
            try:
                piece = tokenizer.convert_ids_to_tokens(tid)
            except Exception:
                piece = None
            if piece:
                text = str(piece)
        id_text[str(tid)] = text
    return id_text


# --------------------------------------------------------------------------- #
# Cache construction
# --------------------------------------------------------------------------- #
def _build_sample_row(sample: dict[str, Any], sample_idx: int) -> dict[str, Any] | None:
    tokens = _to_list(sample.get("tokens"))
    if not tokens:
        return None
    tokens = [int(t) for t in tokens]
    total_len = len(tokens)

    response_length = sample.get("response_length")
    log_probs = _to_list(sample.get("rollout_log_probs")) or []
    if response_length is None:
        response_length = len(log_probs)
    response_length = int(response_length or 0)
    response_length = max(0, min(response_length, total_len))
    prompt_len = total_len - response_length

    loss_mask = _to_list(sample.get("loss_mask"))
    if loss_mask is not None:
        loss_mask = [int(m) for m in loss_mask]

    # Align logprobs / mask to the response tail.
    log_probs = [None if v is None else float(v) for v in log_probs]
    if len(log_probs) < response_length:
        log_probs = log_probs + [None] * (response_length - len(log_probs))
    elif len(log_probs) > response_length:
        log_probs = log_probs[-response_length:] if response_length else []
    if loss_mask is not None:
        if len(loss_mask) < response_length:
            loss_mask = loss_mask + [None] * (response_length - len(loss_mask))
        elif len(loss_mask) > response_length:
            loss_mask = loss_mask[-response_length:] if response_length else []

    metadata = sample.get("metadata") or {}
    if not isinstance(metadata, dict):
        metadata = {}

    reward = sample.get("reward")
    if isinstance(reward, (dict, list)):
        reward = _json_safe(reward)

    # Response-level stats over unmasked tokens (fall back to all if no mask).
    valid_lp = [
        lp
        for i, lp in enumerate(log_probs)
        if lp is not None and (loss_mask is None or loss_mask[i] in (None, 1))
    ]
    mean_lp = sum(valid_lp) / len(valid_lp) if valid_lp else None
    ppl = math.exp(-mean_lp) if mean_lp is not None else None

    return {
        "row_id": sample_idx,
        "index": sample.get("index", sample_idx),
        "group_index": sample.get("group_index"),
        "status": _compact_text(sample.get("status"), 64),
        "label": _compact_text(sample.get("label"), 256),
        "reward": reward,
        "response_length": response_length,
        "prompt_len": prompt_len,
        "total_len": total_len,
        "prompt": _compact_text(sample.get("prompt"), 6000),
        "response": _compact_text(sample.get("response"), 6000),
        "metadata": {
            "question": _compact_text(metadata.get("question"), 1000),
            "text": _compact_text(metadata.get("text"), 1500),
            "label": _compact_text(metadata.get("label"), 256),
            "category": _compact_text(metadata.get("category"), 256),
            "question_id": _compact_text(metadata.get("question_id"), 256),
            "image_path": _compact_text(metadata.get("image_path"), 512),
        },
        "weight_versions": _json_safe(sample.get("weight_versions")),
        "spec_info": _json_safe(sample.get("spec_info")),
        "prefix_cache_info": _json_safe(sample.get("prefix_cache_info")),
        "has_loss_mask": loss_mask is not None,
        "mean_logprob": None if mean_lp is None else round(mean_lp, 6),
        "perplexity": None if ppl is None else round(ppl, 4),
        # Token-aligned arrays (compact: ids are ints, text resolved client-side).
        "ids": tokens,
        "logprobs": [None if v is None else round(v, 6) for v in log_probs],
        "loss_mask": loss_mask,
    }


def _build_cache_data(
    pt_path: Path,
    tokenizer_id: str,
    image_max_edge: int = DEFAULT_IMAGE_MAX_EDGE,
    include_images: bool = True,
) -> dict[str, Any]:
    before_missing = len(_MISSING_PICKLE_GLOBALS)
    data = torch.load(
        pt_path,
        map_location="cpu",
        weights_only=False,
        pickle_module=_DUMMY_FALLBACK_PICKLE_MODULE,
    )
    if len(_MISSING_PICKLE_GLOBALS) > before_missing:
        missing_names = ", ".join(f"{m}.{n}" for m, n in sorted(_MISSING_PICKLE_GLOBALS))
        print(
            f"[rollout_token_viewer] substituted missing pickle globals with dummy classes: {missing_names}",
            file=sys.stderr,
        )

    rollout_id = data.get("rollout_id") if isinstance(data, dict) else None
    samples = data["samples"] if isinstance(data, dict) and "samples" in data else data

    base_dir = pt_path.parent
    rows: list[dict[str, Any]] = []
    all_ids: set[int] = set()
    image_count = 0
    for sample_idx, raw_sample in enumerate(samples):
        sample = _to_sample_dict(raw_sample)
        row = _build_sample_row(sample, sample_idx)
        if row is None:
            continue
        row["images"] = _extract_sample_images(sample, base_dir, image_max_edge) if include_images else []
        image_count += len(row["images"])
        rows.append(row)
        all_ids.update(row["ids"])

    print(f"[rollout_token_viewer] loading tokenizer: {tokenizer_id}", file=sys.stderr)
    tokenizer = _load_tokenizer(tokenizer_id)
    id_text = _build_id_text_map(tokenizer, all_ids)

    # Locate image-pad token runs and pair each with a recovered image (in order).
    image_token_ids = _image_token_ids(tokenizer)
    pad_ids = {tid for name, tid in image_token_ids.items() if "pad" in name}
    total_blocks = 0
    for row in rows:
        blocks = _find_image_blocks(row["ids"], pad_ids)
        n_images = len(row.get("images") or [])
        for block_idx, block in enumerate(blocks):
            block["image_index"] = block_idx if block_idx < n_images else None
        row["image_blocks"] = blocks
        total_blocks += len(blocks)
    if image_count or total_blocks:
        print(
            f"[rollout_token_viewer] recovered {image_count} image(s) across "
            f"{total_blocks} image-token block(s)",
            file=sys.stderr,
        )

    return {
        "cache_version": CACHE_VERSION,
        "pt_path": str(pt_path),
        "tokenizer": tokenizer_id,
        "rollout_id": rollout_id,
        "generated_at": time.time(),
        "sample_count": len(rows),
        "image_max_edge": image_max_edge,
        "image_token_ids": image_token_ids,
        "id_text": id_text,
        "rows": rows,
    }


def _viewer_paths(pt_path: Path) -> ViewerPaths:
    stem = pt_path.stem
    directory = pt_path.parent
    return ViewerPaths(
        pt_path=pt_path,
        cache_path=directory / f"{stem}.token_viewer_cache.json",
        html_path=directory / f"{stem}.token_viewer.html",
    )


def ensure_cache(
    paths: ViewerPaths,
    tokenizer_id: str,
    rebuild: bool = False,
    image_max_edge: int = DEFAULT_IMAGE_MAX_EDGE,
    include_images: bool = True,
) -> dict[str, Any]:
    if not rebuild and paths.cache_path.exists() and paths.cache_path.stat().st_mtime >= paths.pt_path.stat().st_mtime:
        with paths.cache_path.open("r", encoding="utf-8") as handle:
            cached = json.load(handle)
        if cached.get("cache_version") == CACHE_VERSION and cached.get("image_max_edge") == image_max_edge:
            return cached

    cache_data = _build_cache_data(
        paths.pt_path, tokenizer_id, image_max_edge=image_max_edge, include_images=include_images
    )
    with paths.cache_path.open("w", encoding="utf-8") as handle:
        json.dump(cache_data, handle, ensure_ascii=True, separators=(",", ":"))
    return cache_data


# --------------------------------------------------------------------------- #
# HTML viewer
# --------------------------------------------------------------------------- #
HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>__TITLE__</title>
  <style>
    :root {
      --bg: #f4f1ea;
      --panel: #fffaf2;
      --ink: #22201c;
      --muted: #6f675d;
      --line: #d8cebf;
      --accent: #b5502a;
      --prompt: #8a8170;
      --resp: #2f6d9b;
      --mask: #a12626;
    }
    * { box-sizing: border-box; }
    html, body { height: 100%; margin: 0; overflow: hidden; }
    body {
      font-family: "IBM Plex Sans", system-ui, sans-serif;
      color: var(--ink);
      background: radial-gradient(circle at top left, #fffdf8 0, #f6efe2 34%, #f1e8da 100%);
    }
    .app {
      height: 100vh;
      display: grid;
      grid-template-columns: 320px minmax(0, 1fr);
      gap: 12px;
      padding: 14px;
    }
    .panel {
      background: rgba(255, 250, 242, 0.94);
      border: 1px solid var(--line);
      border-radius: 12px;
      box-shadow: 0 8px 30px rgba(73, 52, 23, 0.07);
      min-height: 0;
    }
    /* Sidebar */
    .sidebar { display: flex; flex-direction: column; overflow: hidden; }
    .sidebar h1 { font-size: 14px; margin: 0; padding: 12px 12px 4px; }
    .sidebar .sub { color: var(--muted); font-size: 11px; padding: 0 12px 8px; }
    .sidebar .search { padding: 0 12px 8px; }
    .sidebar input {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 6px 8px;
      font: inherit;
      background: white;
    }
    .sample-list { overflow: auto; flex: 1 1 auto; padding: 0 8px 8px; }
    .sample-item {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 7px 9px;
      margin: 4px 0;
      cursor: pointer;
      background: rgba(255, 255, 255, 0.6);
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 2px 8px;
      align-items: center;
    }
    .sample-item:hover { background: rgba(255, 255, 255, 0.95); }
    .sample-item.active { border-color: var(--accent); background: #fff4ec; }
    .sample-item .sid { font-weight: 700; font-size: 13px; }
    .sample-item .meta { color: var(--muted); font-size: 11px; }
    .badge {
      font-size: 11px;
      font-weight: 700;
      border-radius: 6px;
      padding: 2px 7px;
      justify-self: end;
    }
    .reward-pos { background: #d8efd2; color: #2c6b2c; }
    .reward-zero { background: #efe6d4; color: #7a6f59; }
    .reward-neg { background: #f3d4cf; color: #9a2c1f; }
    /* Main */
    .main { display: flex; flex-direction: column; overflow: hidden; }
    .header { padding: 12px 14px; border-bottom: 1px solid var(--line); }
    .header .title { font-size: 15px; font-weight: 700; }
    .chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
    .chip {
      font-size: 11px;
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 2px 9px;
      background: rgba(255,255,255,0.7);
      color: var(--muted);
    }
    .chip b { color: var(--ink); font-weight: 700; }
    details.qbox { margin-top: 8px; }
    details.qbox summary { cursor: pointer; font-size: 12px; color: var(--accent); }
    details.qbox pre {
      white-space: pre-wrap;
      word-break: break-word;
      font-size: 12px;
      background: rgba(255,255,255,0.6);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 8px;
      margin: 6px 0 0;
      max-height: 200px;
      overflow: auto;
    }
    /* Recovered-image gallery */
    .image-strip {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 10px;
      align-items: flex-end;
    }
    .img-card {
      margin: 0;
      cursor: pointer;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 4px;
      background: rgba(255,255,255,0.7);
      transition: border-color 0.12s, box-shadow 0.12s;
    }
    .img-card:hover { border-color: var(--accent); box-shadow: 0 4px 14px rgba(73,52,23,0.14); }
    .img-thumb { display: block; }
    .img-thumb img {
      display: block;
      max-height: 150px;
      max-width: 240px;
      border-radius: 5px;
    }
    .img-missing {
      display: flex; align-items: center; justify-content: center; text-align: center;
      width: 120px; height: 90px;
      color: var(--muted); font-size: 11px;
      background: repeating-linear-gradient(45deg, #f3ece0, #f3ece0 6px, #ece2d2 6px, #ece2d2 12px);
      border-radius: 5px;
    }
    .img-card figcaption { font-size: 10.5px; color: var(--muted); margin-top: 4px; text-align: center; }
    .img-warn {
      align-self: center;
      font-size: 11px; font-weight: 700;
      color: var(--mask);
      background: #f7e0da; border: 1px solid #e3b9af; border-radius: 8px;
      padding: 6px 10px;
    }
    .trow.is-image { background: rgba(47, 109, 155, 0.13); }
    .controls {
      display: flex;
      flex-wrap: wrap;
      gap: 12px 16px;
      align-items: center;
      padding: 10px 14px;
      border-bottom: 1px solid var(--line);
      font-size: 12px;
      color: var(--muted);
    }
    .controls label { display: inline-flex; gap: 5px; align-items: center; cursor: pointer; }
    .controls select, .controls input[type=text] {
      border: 1px solid var(--line);
      border-radius: 7px;
      padding: 4px 7px;
      font: inherit;
      background: white;
    }
    /* Token table */
    .table-head, .trow {
      display: grid;
      grid-template-columns: 70px 56px 92px minmax(160px, 1fr) 96px 70px 130px;
      gap: 0;
      font-family: "IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
      font-size: 12.5px;
      align-items: stretch;
    }
    .table-head {
      position: sticky;
      top: 0;
      z-index: 2;
      background: #fbf5ea;
      border-bottom: 1px solid var(--line);
      color: var(--muted);
      font-weight: 700;
      font-size: 11px;
    }
    .table-head > div, .trow > div {
      padding: 3px 8px;
      border-right: 1px solid rgba(216, 206, 191, 0.55);
      overflow: hidden;
      white-space: nowrap;
      text-overflow: ellipsis;
    }
    .table-head > div:last-child, .trow > div:last-child { border-right: none; }
    .table-wrap { overflow: auto; flex: 1 1 auto; min-height: 0; position: relative; }
    .virtual-pad { position: relative; width: 100%; }
    .trow {
      position: absolute;
      left: 0;
      right: 0;
      border-bottom: 1px solid rgba(216, 206, 191, 0.4);
      cursor: default;
    }
    .trow:hover { outline: 1px solid var(--accent); outline-offset: -1px; }
    .trow.is-prompt { color: #8a8170; background: rgba(243, 239, 230, 0.5); }
    .trow.is-masked { opacity: 0.55; }
    .col-pos { color: var(--muted); text-align: right; }
    .col-seg { text-align: center; font-weight: 700; }
    .seg-P { color: var(--prompt); }
    .seg-R { color: var(--resp); }
    .col-id { color: var(--muted); text-align: right; }
    .col-text { white-space: pre !important; }
    .ws { color: #c9402a; opacity: 0.65; }
    .col-lp, .col-prob { text-align: right; font-variant-numeric: tabular-nums; }
    .col-bar { padding: 0 8px; display: flex; align-items: center; }
    .bar-track {
      width: 100%; height: 11px; border-radius: 3px;
      background: rgba(0,0,0,0.06); overflow: hidden;
    }
    .bar-fill { height: 100%; border-radius: 3px; }
    .footer { padding: 6px 14px; font-size: 11px; color: var(--muted); border-top: 1px solid var(--line); }
    .empty { padding: 40px; text-align: center; color: var(--muted); }
    mark.hit { background: #ffe08a; color: inherit; border-radius: 2px; }
    /* Reading view: tokens flow inline like words, each its own little block. */
    .reading {
      display: none;            /* toggled on by layout switch */
      flex: 1 1 auto;
      min-height: 0;
      overflow: auto;
      padding: 14px 16px 28px;
      line-height: 2.2;
    }
    .reading.active { display: block; }
    .tok {
      display: inline-flex;
      flex-direction: column;
      align-items: stretch;
      vertical-align: bottom;
      margin: 1px 1px;
      border: 1px solid rgba(216, 206, 191, 0.7);
      border-radius: 5px;
      overflow: hidden;
      cursor: default;
      font-family: "IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
      transition: outline-color 0.1s;
      outline: 1px solid transparent;
    }
    .tok:hover { outline-color: var(--accent); }
    .tok .tk-text {
      padding: 0 4px;
      font-size: 13px;
      white-space: pre;
      color: var(--ink);
    }
    .tok .tk-lp {
      font-size: 9px;
      line-height: 1.25;
      text-align: center;
      color: var(--muted);
      border-top: 1px solid rgba(216, 206, 191, 0.6);
      background: rgba(255, 255, 255, 0.45);
      font-variant-numeric: tabular-nums;
      padding: 0 2px;
    }
    .reading.compact .tok .tk-lp { display: none; }
    .tok.is-prompt { opacity: 0.85; border-style: dashed; }
    .tok.is-prompt .tk-text { color: var(--prompt); }
    .tok.is-masked { opacity: 0.4; }
    .seg-divider {
      display: block;
      margin: 12px 0 8px;
      font-family: "IBM Plex Sans", system-ui, sans-serif;
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.05em;
      color: var(--resp);
      border-top: 1px dashed var(--line);
      padding-top: 8px;
    }
    .read-img {
      display: inline-block;
      vertical-align: middle;
      margin: 2px 4px;
      border: 2px solid var(--resp);
      border-radius: 6px;
      padding: 2px;
      background: rgba(47, 109, 155, 0.08);
      cursor: pointer;
    }
    .read-img img { display: block; max-height: 160px; max-width: 260px; border-radius: 4px; }
    .read-img .cap { font-size: 9.5px; color: var(--muted); text-align: center; margin-top: 2px; }
    .read-img.missing {
      width: 120px; height: 84px;
      display: inline-flex; align-items: center; justify-content: center; text-align: center;
      font-size: 11px; color: var(--muted);
      font-family: "IBM Plex Sans", system-ui, sans-serif;
    }
    .read-tooltip {
      position: fixed;
      z-index: 50;
      display: none;
      pointer-events: none;
      max-width: 280px;
      background: #2b2620;
      color: #f6efe2;
      border-radius: 7px;
      padding: 6px 9px;
      font-size: 11px;
      font-family: "IBM Plex Mono", ui-monospace, monospace;
      line-height: 1.5;
      box-shadow: 0 6px 22px rgba(0,0,0,0.35);
    }
    .read-tooltip b { color: #ffd9a8; }
  </style>
</head>
<body>
  <div class="app">
    <div class="panel sidebar">
      <h1 id="ptName">Rollout Tokens</h1>
      <div class="sub" id="ptSub"></div>
      <div class="search"><input id="sampleFilter" type="text" placeholder="filter: index / reward / status / text"></div>
      <div class="sample-list" id="sampleList"></div>
    </div>
    <div class="panel main">
      <div class="header">
        <div class="title" id="sampleTitle">Select a sample</div>
        <div class="chips" id="sampleChips"></div>
        <div class="image-strip" id="imageStrip" style="display:none"></div>
        <details class="qbox"><summary>question / prompt text &amp; full response</summary>
          <pre id="qText"></pre>
        </details>
      </div>
      <div class="controls">
        <label>layout
          <select id="layoutMode">
            <option value="reading">reading (blocks)</option>
            <option value="table">table</option>
          </select>
        </label>
        <label><input type="checkbox" id="showPrompt"> show prompt tokens</label>
        <label><input type="checkbox" id="showWs"> whitespace markers</label>
        <label id="lpLabelCtl"><input type="checkbox" id="showLpLabel" checked> logprob labels</label>
        <label>color
          <select id="colorMode">
            <option value="logprob">by log prob</option>
            <option value="prob">by prob</option>
            <option value="none">none</option>
          </select>
        </label>
        <label id="maskCtl" style="display:none">mask
          <select id="maskMode">
            <option value="all">all</option>
            <option value="kept">kept only</option>
            <option value="masked">masked only</option>
          </select>
        </label>
        <label>find <input type="text" id="tokenFind" placeholder="token text" size="14"></label>
        <span id="statBar" style="margin-left:auto;color:var(--accent)"></span>
      </div>
      <div class="table-head" id="tableHead">
        <div class="col-pos">pos</div>
        <div class="col-seg">seg</div>
        <div class="col-id">token_id</div>
        <div class="col-text">text</div>
        <div class="col-lp">log prob</div>
        <div class="col-prob">prob</div>
        <div class="col-bar">prob bar</div>
      </div>
      <div class="table-wrap" id="tableWrap">
        <div class="virtual-pad" id="virtualPad"></div>
        <div class="empty" id="emptyMsg">No sample selected.</div>
      </div>
      <div class="reading" id="readingView"></div>
      <div class="footer" id="footer"></div>
    </div>
  </div>
  <div class="read-tooltip" id="readTooltip"></div>

  <script>
    const CACHE_FILE = "__CACHE_FILE__";
    const ROW_H = 22;
    const state = {
      idText: {},
      rows: [],
      filtered: [],
      selected: null,   // row object
      visible: [],      // [{pos, id, seg, lp, prob, mask}]
      padIds: new Set(), // image/video pad token ids
    };
    const el = id => document.getElementById(id);

    function escapeHtml(v) {
      return `${v ?? ''}`
        .replaceAll('&', '&amp;').replaceAll('<', '&lt;')
        .replaceAll('>', '&gt;').replaceAll('"', '&quot;');
    }

    function tokenText(id) {
      const t = state.idText[id];
      return t === undefined ? `⟨${id}⟩` : t;
    }

    // Render a token string with optional visible whitespace markers.
    function renderTokenText(text, find) {
      const showWs = el('showWs').checked;
      let out = '';
      for (const ch of text) {
        if (ch === '\n') { out += showWs ? '<span class="ws">⏎</span>' : '⏎'; }
        else if (ch === '\t') { out += showWs ? '<span class="ws">⇥</span>' : '  '; }
        else if (ch === ' ') { out += showWs ? '<span class="ws">·</span>' : ' '; }
        else if (ch === '\r') { out += showWs ? '<span class="ws">␍</span>' : ''; }
        else { out += escapeHtml(ch); }
      }
      if (find) {
        const low = text.toLowerCase();
        if (low.includes(find)) {
          // wrap whole cell as a hit (simpler than offset mapping with markers)
          out = `<mark class="hit">${out}</mark>`;
        }
      }
      return out;
    }

    function rewardClass(r) {
      const n = typeof r === 'number' ? r : Number(r);
      if (!isFinite(n)) return 'reward-zero';
      if (n > 0) return 'reward-pos';
      if (n < 0) return 'reward-neg';
      return 'reward-zero';
    }
    function fmtReward(r) {
      if (typeof r === 'number') return r.toFixed(3);
      if (r == null) return 'n/a';
      return `${r}`.slice(0, 12);
    }

    // ---- color scale for log prob -> probability (0..1) ----
    function lpToProb(lp) { return lp == null ? null : Math.exp(lp); }
    function heatColor(prob) {
      if (prob == null) return 'transparent';
      // low prob (uncertain/surprising) -> warm red; high prob -> calm green
      const p = Math.max(0, Math.min(1, prob));
      const hue = p * 130;            // 0=red, 130=green
      const light = 92 - p * 16;      // keep readable
      return `hsl(${hue} 65% ${light}%)`;
    }
    function barColor(prob) {
      const p = Math.max(0, Math.min(1, prob ?? 0));
      const hue = p * 130;
      return `hsl(${hue} 60% 45%)`;
    }

    function buildVisible() {
      const row = state.selected;
      if (!row) { state.visible = []; return; }
      const showPrompt = el('showPrompt').checked;
      const maskMode = el('maskMode').value;
      const promptLen = row.prompt_len;
      const respLen = row.response_length;
      const out = [];
      const start = showPrompt ? 0 : promptLen;
      for (let i = start; i < row.ids.length; i++) {
        const isResp = i >= promptLen;
        const ri = i - promptLen;  // response index
        const lp = isResp ? row.logprobs[ri] : null;
        const mask = (isResp && row.loss_mask) ? row.loss_mask[ri] : null;
        if (isResp && row.has_loss_mask) {
          if (maskMode === 'kept' && !(mask === 1 || mask === null)) continue;
          if (maskMode === 'masked' && mask === 1) continue;
        }
        out.push({
          pos: i,
          id: row.ids[i],
          seg: isResp ? 'R' : 'P',
          lp: lp,
          prob: lpToProb(lp),
          mask: mask,
        });
      }
      state.visible = out;
    }

    function updateStatBar() {
      const row = state.selected;
      if (!row) { el('statBar').textContent = ''; return; }
      const resp = state.visible.filter(t => t.seg === 'R' && t.lp != null);
      let txt = `${row.response_length} resp tok`;
      if (row.mean_logprob != null) {
        txt += ` | mean logp ${row.mean_logprob.toFixed(3)} | ppl ${row.perplexity?.toFixed(2)}`;
      }
      if (resp.length) {
        let minP = Infinity, minTok = null;
        for (const t of resp) { if (t.prob < minP) { minP = t.prob; minTok = t; } }
        if (minTok) txt += ` | min prob ${(minP*100).toFixed(1)}% → "${tokenText(minTok.id).replace(/\n/g,'⏎')}"`;
      }
      if (row.has_loss_mask) {
        const masked = (row.loss_mask || []).filter(m => m === 0).length;
        txt += ` | ${masked} masked`;
      }
      el('statBar').textContent = txt;
    }

    // ---- virtualized render ----
    const wrap = el('tableWrap');
    const pad = el('virtualPad');
    function renderRows() {
      const total = state.visible.length;
      el('emptyMsg').style.display = total ? 'none' : 'block';
      pad.style.height = `${total * ROW_H}px`;
      const scrollTop = wrap.scrollTop;
      const viewH = wrap.clientHeight;
      const first = Math.max(0, Math.floor(scrollTop / ROW_H) - 6);
      const last = Math.min(total, Math.ceil((scrollTop + viewH) / ROW_H) + 6);
      const colorMode = el('colorMode').value;
      const find = el('tokenFind').value.trim().toLowerCase();
      let html = '';
      for (let i = first; i < last; i++) {
        const t = state.visible[i];
        const text = tokenText(t.id);
        let bg = 'transparent';
        if (colorMode !== 'none' && t.prob != null) {
          bg = colorMode === 'prob' ? heatColor(t.prob) : heatColor(t.prob);
        }
        const cls = ['trow'];
        if (t.seg === 'P') cls.push('is-prompt');
        if (t.mask === 0) cls.push('is-masked');
        if (state.padIds.has(t.id)) cls.push('is-image');
        const lpStr = t.lp == null ? '' : t.lp.toFixed(4);
        const probStr = t.prob == null ? '' : (t.prob * 100).toFixed(2) + '%';
        const barW = t.prob == null ? 0 : Math.max(2, t.prob * 100);
        const bar = t.prob == null ? '' :
          `<div class="bar-track"><div class="bar-fill" style="width:${barW}%;background:${barColor(t.prob)}"></div></div>`;
        const rowStyle = `top:${i * ROW_H}px;height:${ROW_H}px;` + (bg !== 'transparent' ? `background:${bg};` : '');
        html += `<div class="${cls.join(' ')}" style="${rowStyle}" title="pos ${t.pos} · id ${t.id}· mask ${t.mask ?? 'n/a'}">`
          + `<div class="col-pos">${t.pos}</div>`
          + `<div class="col-seg seg-${t.seg}">${t.seg}</div>`
          + `<div class="col-id">${t.id}</div>`
          + `<div class="col-text">${renderTokenText(text, find)}</div>`
          + `<div class="col-lp">${lpStr}</div>`
          + `<div class="col-prob">${probStr}</div>`
          + `<div class="col-bar">${bar}</div>`
          + `</div>`;
      }
      // Keep pad as the sized spacer; rows are absolutely positioned siblings.
      pad.innerHTML = html;
    }

    // ---- reading view: tokens flow inline like words, each its own block ----
    // Image-pad runs are collapsed into the recovered image so the sequence
    // reads in natural order: [image] ▶ response token token token ...
    function renderReading() {
      const host = el('readingView');
      const row = state.selected;
      if (!row) { host.innerHTML = '<div class="empty">No sample selected.</div>'; return; }
      const showPrompt = el('showPrompt').checked;
      const maskMode = el('maskMode').value;
      const colorMode = el('colorMode').value;
      const find = el('tokenFind').value.trim().toLowerCase();
      const promptLen = row.prompt_len;
      const blockStart = new Map();
      for (const b of (row.image_blocks || [])) blockStart.set(b.start, b);
      const imgs = row.images || [];

      let html = '';
      let dividerDone = false;
      let i = 0;
      const n = row.ids.length;
      while (i < n) {
        const isResp = i >= promptLen;
        if (isResp && !dividerDone) {
          html += `<span class="seg-divider">▶ response · ${row.response_length} tokens</span>`;
          dividerDone = true;
        }
        // Collapse an image-token run into the recovered image (shown regardless
        // of the prompt toggle, since it anchors the reading order).
        const blk = blockStart.get(i);
        if (blk) {
          const im = blk.image_index != null ? imgs[blk.image_index] : null;
          if (im) {
            html += `<span class="read-img" data-jump="${blk.start}" title="image tokens pos ${blk.start}–${blk.end}">`
              + `<img src="${im.data_url}" loading="lazy">`
              + `<span class="cap">🖼 ${im.width}×${im.height} · ${blk.pad_count} tok</span></span>`;
          } else {
            html += `<span class="read-img missing" data-jump="${blk.start}" title="image tokens pos ${blk.start}–${blk.end}">`
              + `🖼 ${blk.pad_count} pad tok<br>(image not recovered)</span>`;
          }
          i = blk.end + 1;
          continue;
        }
        const ri = i - promptLen;
        const lp = isResp ? row.logprobs[ri] : null;
        const mask = (isResp && row.loss_mask) ? row.loss_mask[ri] : null;
        if (!isResp && !showPrompt) { i++; continue; }
        if (isResp && row.has_loss_mask) {
          if (maskMode === 'kept' && !(mask === 1 || mask === null)) { i++; continue; }
          if (maskMode === 'masked' && mask === 1) { i++; continue; }
        }
        const id = row.ids[i];
        const prob = lpToProb(lp);
        const bg = (colorMode !== 'none' && prob != null) ? heatColor(prob) : '';
        const cls = ['tok'];
        if (!isResp) cls.push('is-prompt');
        if (mask === 0) cls.push('is-masked');
        const lpStr = lp == null ? '·' : lp.toFixed(2);
        html += `<span class="${cls.join(' ')}"${bg ? ` style="background:${bg}"` : ''}`
          + ` data-pos="${i}" data-id="${id}" data-lp="${lp == null ? '' : lp}"`
          + ` data-prob="${prob == null ? '' : prob}" data-mask="${mask == null ? '' : mask}">`
          + `<span class="tk-text">${renderTokenText(tokenText(id), find)}</span>`
          + `<span class="tk-lp">${lpStr}</span>`
          + `</span>`;
        i++;
      }
      host.innerHTML = html || '<div class="empty">No tokens to show.</div>';
      host.classList.toggle('compact', !el('showLpLabel').checked);
    }

    function currentLayout() { return el('layoutMode').value; }

    function renderActive() {
      if (currentLayout() === 'reading') renderReading();
      else renderRows();
    }

    // Toggle table vs reading view and the controls that only apply to one mode.
    function applyLayout() {
      const reading = currentLayout() === 'reading';
      el('readingView').classList.toggle('active', reading);
      el('tableHead').style.display = reading ? 'none' : '';
      el('tableWrap').style.display = reading ? 'none' : '';
      el('lpLabelCtl').style.display = reading ? 'inline-flex' : 'none';
      rebuildAndRender();
    }

    // Floating tooltip with full per-token detail in the reading view.
    function setupReadingTooltip() {
      const tip = el('readTooltip');
      const host = el('readingView');
      host.addEventListener('mousemove', (e) => {
        const tok = e.target.closest('.tok');
        if (!tok) { tip.style.display = 'none'; return; }
        const { pos, id, lp, prob, mask } = tok.dataset;
        const probStr = prob === '' ? 'n/a' : (Number(prob) * 100).toFixed(2) + '%';
        const lpStr = lp === '' ? 'n/a' : Number(lp).toFixed(4);
        tip.innerHTML = `pos <b>${pos}</b> · id <b>${id}</b><br>`
          + `logprob <b>${lpStr}</b> · prob <b>${probStr}</b><br>`
          + `mask <b>${mask === '' ? 'n/a' : mask}</b>`;
        tip.style.display = 'block';
        const pad = 14, r = tip.getBoundingClientRect();
        let x = e.clientX + pad, y = e.clientY + pad;
        if (x + r.width > window.innerWidth) x = e.clientX - r.width - pad;
        if (y + r.height > window.innerHeight) y = e.clientY - r.height - pad;
        tip.style.left = `${x}px`;
        tip.style.top = `${y}px`;
      });
      host.addEventListener('mouseleave', () => { tip.style.display = 'none'; });
    }

    function rebuildAndRender() {
      buildVisible();
      updateStatBar();
      wrap.scrollTop = 0;
      renderActive();
    }

    // Scroll the active view so a given absolute token position is in view.
    function scrollToPos(pos) {
      if (!el('showPrompt').checked) { el('showPrompt').checked = true; rebuildAndRender(); }
      if (currentLayout() === 'reading') {
        const host = el('readingView');
        const node = host.querySelector(`[data-pos="${pos}"]`) || host.querySelector(`[data-jump="${pos}"]`);
        if (node) {
          node.scrollIntoView({ block: 'center' });
          node.style.outline = '2px solid var(--accent)';
          setTimeout(() => { node.style.outline = ''; }, 1200);
        }
        return;
      }
      const idx = state.visible.findIndex(t => t.pos === pos);
      if (idx >= 0) { wrap.scrollTop = Math.max(0, idx * ROW_H - 40); renderRows(); }
    }

    // Render recovered images aligned to the image-token blocks in this sample.
    function renderImageStrip(row) {
      const host = el('imageStrip');
      const imgs = row.images || [];
      const blocks = row.image_blocks || [];
      if (!imgs.length && !blocks.length) {
        host.style.display = 'none';
        host.innerHTML = '';
        return;
      }
      host.style.display = 'flex';
      const n = Math.max(imgs.length, blocks.length);
      let html = '';
      for (let k = 0; k < n; k++) {
        const im = imgs[k];
        const b = blocks[k];
        const caption = [];
        if (im) caption.push(`${im.width}×${im.height}`);
        if (b) caption.push(`${b.pad_count} pad tok`);
        if (b) caption.push(`pos ${b.start}–${b.end}`);
        const body = im
          ? `<img src="${im.data_url}" alt="image ${k}" loading="lazy">`
          : `<div class="img-missing">image data<br>not recovered</div>`;
        const jump = b ? ` data-jump="${b.start}"` : '';
        html += `<figure class="img-card"${jump} title="${b ? 'click to jump to image tokens' : 'no matching image-token block'}">`
          + `<div class="img-thumb">${body}</div>`
          + `<figcaption>#${k}${caption.length ? ' · ' + caption.join(' · ') : ''}</figcaption>`
          + `</figure>`;
      }
      if (imgs.length !== blocks.length) {
        html += `<div class="img-warn">⚠ ${imgs.length} image(s) recovered vs ${blocks.length} image-token block(s)</div>`;
      }
      host.innerHTML = html;
      for (const card of host.querySelectorAll('[data-jump]')) {
        card.addEventListener('click', () => scrollToPos(Number(card.dataset.jump)));
      }
    }

    function selectSample(row) {
      state.selected = row;
      for (const node of document.querySelectorAll('.sample-item')) {
        node.classList.toggle('active', Number(node.dataset.rowId) === row.row_id);
      }
      el('sampleTitle').textContent =
        `#${row.index}` + (row.group_index != null ? `  (group ${row.group_index})` : '');
      const m = row.metadata || {};
      const chips = [
        ['reward', fmtReward(row.reward)],
        ['status', row.status ?? 'n/a'],
        ['resp len', row.response_length],
        ['prompt len', row.prompt_len],
        ['total', row.total_len],
        ['category', m.category ?? 'n/a'],
        ['gt answer', m.label ?? 'n/a'],
        ['weights', (row.weight_versions || []).join(',') || 'n/a'],
      ];
      if (row.prefix_cache_info && row.prefix_cache_info.cached_tokens != null) {
        chips.push(['cached', row.prefix_cache_info.cached_tokens]);
      }
      el('sampleChips').innerHTML = chips
        .map(([k, v]) => `<span class="chip">${k} <b>${escapeHtml(v)}</b></span>`).join('');
      const parts = [];
      if (m.question) parts.push('QUESTION:\n' + m.question);
      if (m.text && m.text !== m.question) parts.push('METADATA TEXT:\n' + m.text);
      if (row.response) parts.push('RESPONSE (decoded):\n' + row.response);
      el('qText').textContent = parts.join('\n\n----------\n\n') || '(no extra text)';
      el('maskCtl').style.display = row.has_loss_mask ? 'inline-flex' : 'none';
      renderImageStrip(row);
      rebuildAndRender();
    }

    function passesFilter(row, q) {
      if (!q) return true;
      const hay = [
        row.index, row.group_index, row.status, fmtReward(row.reward),
        row.metadata?.category, row.metadata?.question, row.metadata?.text,
      ].map(v => `${v ?? ''}`.toLowerCase()).join(' ');
      return hay.includes(q);
    }

    function renderSampleList() {
      const q = el('sampleFilter').value.trim().toLowerCase();
      state.filtered = state.rows.filter(r => passesFilter(r, q));
      const list = el('sampleList');
      list.innerHTML = state.filtered.map(row => {
        const rc = rewardClass(row.reward);
        return `<div class="sample-item${state.selected && state.selected.row_id === row.row_id ? ' active' : ''}" data-row-id="${row.row_id}">`
          + `<div class="sid">#${row.index}</div>`
          + `<div class="badge ${rc}">${fmtReward(row.reward)}</div>`
          + `<div class="meta">${escapeHtml(row.status ?? '')} · ${row.response_length} tok`
          + (row.group_index != null ? ` · g${row.group_index}` : '') + `</div>`
          + `</div>`;
      }).join('');
      for (const node of list.querySelectorAll('.sample-item')) {
        node.addEventListener('click', () => {
          const row = state.rows.find(r => r.row_id === Number(node.dataset.rowId));
          if (row) selectSample(row);
        });
      }
    }

    function attachEvents() {
      el('sampleFilter').addEventListener('input', renderSampleList);
      el('layoutMode').addEventListener('change', applyLayout);
      el('showPrompt').addEventListener('change', rebuildAndRender);
      el('maskMode').addEventListener('change', rebuildAndRender);
      el('showWs').addEventListener('change', renderActive);
      el('colorMode').addEventListener('change', renderActive);
      el('showLpLabel').addEventListener('change', () => {
        el('readingView').classList.toggle('compact', !el('showLpLabel').checked);
      });
      el('tokenFind').addEventListener('input', renderActive);
      wrap.addEventListener('scroll', renderRows, { passive: true });
      window.addEventListener('resize', renderActive);
      setupReadingTooltip();
    }

    async function boot() {
      const resp = await fetch(CACHE_FILE);
      const data = await resp.json();
      state.idText = data.id_text || {};
      state.rows = data.rows || [];
      const imageTokenIds = data.image_token_ids || {};
      state.padIds = new Set(
        Object.entries(imageTokenIds)
          .filter(([name]) => name.includes('pad'))
          .map(([, id]) => id)
      );
      const name = data.pt_path.split('/').pop();
      el('ptName').textContent = name;
      el('ptSub').textContent =
        `${data.sample_count} samples · rollout ${data.rollout_id ?? '?'} · tok: ${(data.tokenizer||'').split('/').pop()}`;
      el('footer').textContent =
        `${data.sample_count} samples · tokenizer ${data.tokenizer} · cache ${CACHE_FILE}`;
      attachEvents();
      renderSampleList();
      if (state.rows.length) selectSample(state.rows[0]);
      applyLayout();
    }

    boot().catch(err => {
      document.body.innerHTML = `<pre style="padding:16px">${String(err)}</pre>`;
      console.error(err);
    });
  </script>
</body>
</html>
"""


def ensure_html(paths: ViewerPaths) -> None:
    title = f"{paths.pt_path.name} token viewer"
    html = HTML_TEMPLATE.replace("__CACHE_FILE__", paths.cache_path.name).replace("__TITLE__", title)
    with paths.html_path.open("w", encoding="utf-8") as handle:
        handle.write(html)


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return


def serve_directory(directory: Path, html_name: str, port: int) -> None:
    handler = functools.partial(QuietHandler, directory=str(directory))
    with socketserver.TCPServer(("0.0.0.0", port), handler) as httpd:
        print(f"Serving http://127.0.0.1:{port}/{html_name}")
        print("Press Ctrl+C to stop.")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pt_path", help="Path to rollout debug dump .pt file")
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Tokenizer path or HF id. Auto-detected from a pretrained_models/ dir if omitted.",
    )
    parser.add_argument("--rebuild", action="store_true", help="Rebuild cache even if it already exists")
    parser.add_argument(
        "--image-max-edge",
        type=int,
        default=DEFAULT_IMAGE_MAX_EDGE,
        help="Longest edge (px) for recovered image thumbnails embedded in the cache.",
    )
    parser.add_argument(
        "--images",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Recover and embed rollout images (use --no-images to skip).",
    )
    parser.add_argument(
        "--serve",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Start a local static file server for the generated HTML",
    )
    parser.add_argument("--port", type=int, default=9998, help="Port for --serve")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pt_path = Path(args.pt_path).expanduser().resolve()
    if not pt_path.exists():
        raise SystemExit(f"pt file not found: {pt_path}")

    tokenizer_id = _discover_tokenizer(pt_path, args.tokenizer)
    paths = _viewer_paths(pt_path)
    cache_data = ensure_cache(
        paths,
        tokenizer_id,
        rebuild=args.rebuild,
        image_max_edge=args.image_max_edge,
        include_images=args.images,
    )
    ensure_html(paths)

    print(f"pt: {paths.pt_path}")
    print(f"tokenizer: {cache_data.get('tokenizer')}")
    print(f"cache: {paths.cache_path}")
    print(f"html: {paths.html_path}")
    print(f"samples: {cache_data['sample_count']}")

    if args.serve:
        serve_directory(paths.html_path.parent, paths.html_path.name, args.port)


if __name__ == "__main__":
    main()
