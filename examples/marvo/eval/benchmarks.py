"""Dataset adapters: each public benchmark -> a list of EvalQuestion.

All datasets live under ``datasets/dataset_for_eval`` (HF downloads, see
``datasets.txt``); V* additionally under ``datasets/vstar_bench`` in the
internal jsonl format the training pipeline already uses.

Prompt conventions follow each benchmark's official repo (``references/``):

  * mathvista   — the shipped ``query`` field (hint + question + choices);
                  MC gold mapped from choice CONTENT to the letter.
  * mathverse   — the shipped ``query_cot`` field (CoT prompt; ``query_wo``
                  selectable); ``versions`` filters ``problem_version``.
  * mathvision  — question + rendered options block (references/MATH-V);
                  ``split`` selects testmini (304q) or the full test (3040q).
  * hrbench     — question + A-D option lines; gold is the letter.
  * chartqa     — the raw ``query``; gold is the human answer list.
  * realworldqa — question with inline options; gold is the letter.
  * vstar       — internal jsonl (``text``/``label``/``image``).
  * tirbench    — full TIR-Bench.json (1215q: MCQ + open, per-task judges);
                  ``tirbench_24pc`` is the training run's 196q MCQ slice.
  * mmmu_val    — MMMU validation (900q) from the per-subject HF parquets
                  under datasets/MMMU; ``<image N>`` markers stripped, the
                  43 multi-image questions composed left-to-right into one.
  * wemath      — We-Math testmini (1740q MCQ, ";"-separated "A. ..." option
                  string; images embedded in the HF parquet).

Every loader accepts ``limit`` (first-N after optional ``shuffle_seed``) for
smoke runs.
"""

from __future__ import annotations

import base64
import json
import random
import re
import string
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from examples.marvo.data.images import read_jsonl
from examples.marvo.eval.questions import EvalQuestion

DATASETS_ROOT = Path("/root/slime-rzero/datasets/dataset_for_eval")
VSTAR_ROOT = Path("/root/slime-rzero/datasets/vstar_bench")
TIR_ROOT = Path("/root/slime-rzero/datasets/TIR-Bench")


@dataclass
class Benchmark:
    name: str
    questions: list[EvalQuestion]
    # Paper reference score (PyVision-Image-SFT, percent) for the report table.
    reference: float | None = None
    note: str = ""


def _maybe_shuffle_take(rows: list, limit: int | None, shuffle_seed: int | None) -> list:
    if shuffle_seed is not None:
        rows = list(rows)
        random.Random(shuffle_seed).shuffle(rows)
    return rows[:limit] if limit else rows


def _bytes_from_hf_image(value) -> bytes:
    """HF parquet image cells: {'bytes': ...} dicts or raw bytes."""
    if isinstance(value, dict):
        return value["bytes"]
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    raise TypeError(f"unexpected image cell type: {type(value)}")


# --- MCQ prompt helpers ---------------------------------------------------------
def _letter(i: int) -> str:
    return string.ascii_uppercase[i]


def render_options(question: str, options: list[str]) -> str:
    lines = "\n".join(f"{_letter(i)}. {opt}" for i, opt in enumerate(options))
    return f"{question}\n{lines}"


def content_to_letter(answer: str, choices: list[str]) -> str:
    """MathVista MC golds are the choice CONTENT, not the letter."""
    norm = lambda s: str(s).strip().lower()
    for i, c in enumerate(choices):
        if norm(c) == norm(answer):
            return _letter(i)
    raise ValueError(f"answer {answer!r} not found in choices {choices!r}")


def _apply_llm_judge(questions: list[EvalQuestion], bench_name: str, enabled: bool) -> None:
    """Re-route non-MCQ rows to the official LLM-judge scorer (in place).

    Keeps the benchmark's rule scorer in ``meta["rule_scorer"]`` as the
    fallback when no judge backend is configured, and stamps the official
    ICE few-shot set (``meta["ice_set"]``) for the judge prompt.
    """
    if not enabled:
        return
    from examples.marvo.eval.judge import BENCHMARK_ICE_SET

    for q in questions:
        if q.kind == "mcq":
            continue
        q.meta = {
            **q.meta,
            "rule_scorer": q.scorer,
            "ice_set": BENCHMARK_ICE_SET.get(bench_name, "math"),
        }
        q.scorer = "llm_judge"


# --- adapters ---------------------------------------------------------------------
def load_vstar(*, limit=None, shuffle_seed=None, **_) -> Benchmark:
    questions = [
        EvalQuestion(
            qid=str(rec.get("question_id", i)),
            prompt=str(rec["text"]),
            gold=str(rec.get("label", "")).strip().upper(),
            kind="mcq",
            scorer="mcq",
            image_path=str(VSTAR_ROOT / rec["image"]),
            meta={"category": str(rec.get("category", ""))},
        )
        for i, rec in enumerate(read_jsonl(VSTAR_ROOT / "test_questions.jsonl"))
    ]
    return Benchmark("vstar", _maybe_shuffle_take(questions, limit, shuffle_seed),
                     reference=75.98)


def _load_tir_jsonl(path: Path, name: str, note: str, *, limit, shuffle_seed) -> Benchmark:
    questions = [
        EvalQuestion(
            qid=str(rec.get("question_id", i)),
            prompt=str(rec["text"]),
            gold=str(rec.get("label", "")).strip().upper(),
            kind="mcq",
            scorer="mcq",
            image_path=str(TIR_ROOT / rec["image"]),
            meta={"category": str(rec.get("category", ""))},
        )
        for i, rec in enumerate(read_jsonl(path))
    ]
    return Benchmark(name, _maybe_shuffle_take(questions, limit, shuffle_seed), note=note)


def load_tirbench_24pc(*, limit=None, shuffle_seed=None, **_) -> Benchmark:
    """The training run's quick-validation slice (196q MCQ, all-MCQ subset)."""
    return _load_tir_jsonl(TIR_ROOT / "eval_questions_24pc.jsonl",
                           "tirbench_24pc", "24% eval slice, 196q MCQ",
                           limit=limit, shuffle_seed=shuffle_seed)


def _side_by_side(path_a: Path, path_b: Path) -> bytes:
    """Compose two images horizontally (TIR spot_difference pairs) -> PNG bytes."""
    import io

    from PIL import Image

    im_a, im_b = Image.open(path_a), Image.open(path_b)
    canvas = Image.new("RGB", (im_a.width + im_b.width, max(im_a.height, im_b.height)),
                       (255, 255, 255))
    canvas.paste(im_a.convert("RGB"), (0, 0))
    canvas.paste(im_b.convert("RGB"), (im_a.width, 0))
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def load_tirbench(*, limit=None, shuffle_seed=None, **_) -> Benchmark:
    """FULL TIR-Bench (TIR-Bench.json, 1215q): 665 MCQ + 550 open-ended across
    13 tasks. Open rows score by the official per-task rules (``tirbench``
    scorer; spot_difference/jigsaw give partial credit).

    Deviations from the official pipeline (references/TIR-Bench):
      * LLM answer-extraction stage -> rule-based extract_free_answer.
      * math_verify fallback in judge_int/float -> extract_last_number.
      * 40 two-image spot_difference rows: the harness is single-image, so
        the pair is composed side-by-side into one PNG (meta two_image=True).
    """
    import re

    data = json.loads((TIR_ROOT / "TIR-Bench.json").read_text())
    questions = []
    for r in data:
        answer = str(r["answer"]).strip()
        is_mcq = bool(re.fullmatch(r"[A-G]", answer))
        meta = {
            "category": str(r["task"]),
            "image_1": str(r.get("image_1", "")),
            **(r.get("meta_data") or {}),
        }
        kw: dict = {"image_path": str(TIR_ROOT / r["image_1"])}
        if r.get("image_2"):
            kw = {"image_bytes": _side_by_side(TIR_ROOT / r["image_1"],
                                               TIR_ROOT / r["image_2"])}
            meta["two_image"] = True
        questions.append(EvalQuestion(
            qid=f"tir_{r['id']}",
            prompt=str(r["prompt"]),
            gold=answer.upper() if is_mcq else answer,
            kind="mcq" if is_mcq else "open",
            scorer="mcq" if is_mcq else "tirbench",
            meta=meta,
            **kw,
        ))
    return Benchmark("tirbench", _maybe_shuffle_take(questions, limit, shuffle_seed),
                     reference=None, note="full 1215q: 665 MCQ + 550 open")


def load_realworldqa(*, llm_judge=False, limit=None, shuffle_seed=None, **_) -> Benchmark:
    root = DATASETS_ROOT / "RealworldQA" / "data"
    # ignore_index: each parquet's index restarts at 0; without a reindex the
    # two files' qids collide and aggregation merges different questions.
    df = pd.concat(
        [pd.read_parquet(p) for p in sorted(root.glob("test-*.parquet"))],
        ignore_index=True,
    )
    questions = []
    for i, r in df.iterrows():
        gold = str(r["answer"]).strip()
        question = str(r["question"])
        # Mixed benchmark: MC rows carry inline "A. ..." options and a letter
        # gold; the rest are short-answer (YES/NO, counts, colors) scored by
        # the MathVista free_form rules with an inferred answer_type.
        if len(gold) == 1 and gold.upper() in "ABCDE" and "\nA." in question:
            kind, scorer, meta = "mcq", "mcq", {}
        else:
            kind, scorer = "open", "mathvista_free"
            meta = {"answer_type": "integer" if gold.lstrip("-").isdigit() else "text",
                    "precision": ""}
        questions.append(EvalQuestion(
            qid=str(i), prompt=question, gold=gold.upper() if kind == "mcq" else gold,
            kind=kind, scorer=scorer,
            image_bytes=_bytes_from_hf_image(r["image"]), meta=meta,
        ))
    _apply_llm_judge(questions, "realworldqa", llm_judge)
    return Benchmark("realworldqa", _maybe_shuffle_take(questions, limit, shuffle_seed))


def load_hrbench(split: str, *, limit=None, shuffle_seed=None, **_) -> Benchmark:
    df = pd.read_parquet(DATASETS_ROOT / "HR-Bench" / f"hr_bench_{split}.parquet")
    questions = []
    for _, r in df.iterrows():
        options = [str(r[c]) for c in "ABCD"]
        questions.append(EvalQuestion(
            qid=str(r["index"]),
            prompt=render_options(str(r["question"]), options),
            gold=str(r["answer"]).strip().upper(),
            kind="mcq",
            scorer="mcq",
            # the parquet's image column is a base64 STRING, not bytes
            image_bytes=base64.b64decode(r["image"]),
            meta={"category": str(r["category"]),
                  "cycle_category": str(r["cycle_category"])},
        ))
    return Benchmark(
        f"hrbench_{split}", _maybe_shuffle_take(questions, limit, shuffle_seed),
        reference={"4k": 73.25, "8k": 66.75}[split],
    )


def load_mathvista(*, question_types=None, official_prompt=False, llm_judge=False,
                   limit=None, shuffle_seed=None, **_) -> Benchmark:
    """MathVista testmini (1000q): 540 multi_choice + 460 free_form.

    ``official_prompt=True`` matches the released PyVision-RL-Eval prep
    (data_preparation/mathvista.py): the raw ``question`` field (the shipped
    ``query``'s ``Hint:`` line is DROPPED) and ``A. choice``-style options.
    ``llm_judge=True`` routes free_form rows to the official LLM judge.
    """
    df = pd.read_parquet(
        DATASETS_ROOT / "AI4Math_MathVista" / "data"
        / "testmini-00000-of-00001-725687bf7a18d64b.parquet"
    )
    img_root = DATASETS_ROOT / "extracted" / "AI4Math_MathVista"
    questions = []
    for _, r in df.iterrows():
        qtype = str(r["question_type"])
        meta = dict(r["metadata"]) if isinstance(r["metadata"], dict) else {}
        flat_meta = {
            "category": str(meta.get("category", "")),
            "context": str(meta.get("context", "")),
            "answer_type": str(r["answer_type"]),
            "question_type": qtype,
        }
        if qtype == "multi_choice":
            choices = [str(c) for c in r["choices"]]
            gold = content_to_letter(str(r["answer"]), choices)
            if official_prompt:
                # Official prep: raw question + "A. choice" lines, no Hint.
                prompt = str(r["question"]) + "\n" + "\n".join(
                    f"{_letter(i)}. {c}" for i, c in enumerate(choices)
                )
            else:
                prompt = str(r["query"])
            questions.append(EvalQuestion(
                qid=str(r["pid"]), prompt=prompt, gold=gold,
                kind="mcq", scorer="mcq",
                image_path=str(img_root / str(r["image"])), meta=flat_meta,
            ))
        else:
            precision = r["precision"]
            flat_meta["precision"] = "" if pd.isna(precision) else str(int(precision))
            prompt = str(r["question"]) if official_prompt else str(r["query"])
            questions.append(EvalQuestion(
                qid=str(r["pid"]), prompt=prompt, gold=str(r["answer"]),
                kind="open", scorer="mathvista_free",
                image_path=str(img_root / str(r["image"])), meta=flat_meta,
            ))
    if question_types:
        questions = [q for q in questions if q.meta["question_type"] in question_types]
    _apply_llm_judge(questions, "mathvista", llm_judge)
    return Benchmark("mathvista", _maybe_shuffle_take(questions, limit, shuffle_seed),
                     reference=None, note="testmini; paper did not report MathVista")


def load_mathverse(*, versions=None, question_types=None, prompt_style="cot",
                   llm_judge=False, limit=None, shuffle_seed=None, **_) -> Benchmark:
    """MathVerse testmini (3940q = 788 problems x 5 versions)."""
    rows = json.loads(
        (DATASETS_ROOT / "AI4Math_MathVerse" / "testmini.json").read_text()
    )
    img_root = DATASETS_ROOT / "extracted" / "AI4Math_MathVerse" / "images"
    prompt_key = {"cot": "query_cot", "wo": "query_wo"}[prompt_style]
    questions = []
    for x in rows:
        if versions and x["problem_version"] not in versions:
            continue
        if question_types and x["question_type"] not in question_types:
            continue
        meta = {
            "version": str(x["problem_version"]),
            "question_type": str(x["question_type"]),
            "subject": str(x["metadata"].get("subject", "")),
            "subfield": str(x["metadata"].get("subfield", "")),
        }
        if x["question_type"] == "multi-choice":
            kind, scorer, gold = "mcq", "mcq", str(x["answer"]).strip().upper()
        else:
            kind, scorer, gold = "math", "math", str(x["answer"])
        questions.append(EvalQuestion(
            qid=f"{x['sample_index']}", prompt=str(x[prompt_key]), gold=gold,
            kind=kind, scorer=scorer,
            image_path=str(img_root / str(x["image"])), meta=meta,
        ))
    _apply_llm_judge(questions, "mathverse", llm_judge)
    return Benchmark("mathverse", _maybe_shuffle_take(questions, limit, shuffle_seed),
                     reference=47.23, note="testmini, query_cot prompts")


def load_mathvision(*, split="testmini", llm_judge=False, limit=None,
                    shuffle_seed=None, **_) -> Benchmark:
    """MathVision: testmini (304q) or the full test split (3040q).

    190/2570 optioned rows (gold letter) + the rest open-ended."""
    parquet = sorted(
        (DATASETS_ROOT / "MathLLMs_MathVision" / "data").glob(f"{split}-*.parquet")
    )
    if not parquet:
        raise FileNotFoundError(f"no MathVision parquet for split {split!r}")
    df = pd.read_parquet(parquet[0])
    img_root = DATASETS_ROOT / "extracted" / "MathLLMs_MathVision"
    questions = []
    for _, r in df.iterrows():
        options = [str(o) for o in r["options"]]
        meta = {"level": str(r["level"]), "subject": str(r["subject"])}
        question = str(r["question"]).replace("<image1>", "").strip()
        if options:
            prompt = render_options(question, options)
            kind, scorer, gold = "mcq", "mcq", str(r["answer"]).strip().upper()
        else:
            prompt = question
            kind, scorer, gold = "math", "math", str(r["answer"])
        questions.append(EvalQuestion(
            qid=str(r["id"]), prompt=prompt, gold=gold, kind=kind, scorer=scorer,
            image_path=str(img_root / str(r["image"])), meta=meta,
        ))
    _apply_llm_judge(questions, "mathvision", llm_judge)
    return Benchmark("mathvision" if split == "testmini" else f"mathvision_{split}",
                     _maybe_shuffle_take(questions, limit, shuffle_seed),
                     reference=25.07 if split == "testmini" else None,
                     note=split)


MMMU_ROOT = Path("/root/slime-rzero/datasets/MMMU")
WEMATH_ROOT = Path("/root/slime-rzero/datasets/We-Math/We-Math")


def _compose_images_horizontally(images: list[bytes]) -> bytes:
    """Stack decoded images left-to-right on white, heights matched."""
    import io

    from PIL import Image

    pils = [Image.open(io.BytesIO(b)).convert("RGB") for b in images]
    h = max(p.height for p in pils)
    pils = [p.resize((round(p.width * h / p.height), h)) if p.height != h else p
            for p in pils]
    gap = 8
    total = sum(p.width for p in pils) + gap * (len(pils) - 1)
    canvas = Image.new("RGB", (total, h), "white")
    x = 0
    for p in pils:
        canvas.paste(p, (x, 0))
        x += p.width + gap
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def load_mmmu_val(*, llm_judge=False, limit=None, shuffle_seed=None, **_) -> Benchmark:
    """MMMU validation (900q, 30 subjects): 847 MCQ (gold letter) + 53 open.

    Multi-image questions (43) are composed left-to-right into a single image
    and their ``<image N>`` markers stripped — the harness is single-image.
    """
    import ast

    frames = sorted(MMMU_ROOT.glob("*/validation-00000-of-00001.parquet"))
    if not frames:
        raise FileNotFoundError(f"no MMMU validation parquets under {MMMU_ROOT}")
    df = pd.concat((pd.read_parquet(p) for p in frames), ignore_index=True)
    questions = []
    for _, r in df.iterrows():
        qid = str(r["id"])
        imgs = [_bytes_from_hf_image(v) for i in range(1, 8)
                if (v := r.get(f"image_{i}")) is not None]
        if not imgs:
            continue
        image_bytes = imgs[0] if len(imgs) == 1 else _compose_images_horizontally(imgs)
        text = re.sub(r"<image\s*\d+>", "", str(r["question"])).strip()
        if str(r["question_type"]) == "multiple-choice":
            options = [str(o) for o in ast.literal_eval(str(r["options"]))]
            prompt = render_options(text, options)
            kind, scorer, gold = "mcq", "mcq", str(r["answer"]).strip().upper()
        else:
            prompt = text
            kind, scorer, gold = "math", "math", str(r["answer"])
        questions.append(EvalQuestion(
            qid=qid, prompt=prompt, gold=gold, kind=kind, scorer=scorer,
            image_bytes=image_bytes,
            meta={"subject": qid.split("_")[1] if "_" in qid else "",
                  "difficulty": str(r["topic_difficulty"]),
                  "subfield": str(r["subfield"])},
        ))
    _apply_llm_judge(questions, "mmmu_val", llm_judge)
    return Benchmark("mmmu_val", _maybe_shuffle_take(questions, limit, shuffle_seed),
                     reference=None, note="validation; multi-image composed")


def load_wemath(*, llm_judge=False, limit=None, shuffle_seed=None, **_) -> Benchmark:
    """We-Math testmini (1740q MCQ; option string "A. x; B. y; ..." -> letters).

    Images ship embedded in the HF parquet's ``image_path`` column."""
    parquet = sorted((WEMATH_ROOT / "data").glob("testmini-*.parquet"))
    if not parquet:
        raise FileNotFoundError(f"no We-Math parquet under {WEMATH_ROOT / 'data'}")
    df = pd.read_parquet(parquet[0])
    questions = []
    for _, r in df.iterrows():
        options = []
        for part in str(r["option"]).split(";"):
            m = re.match(r"^\s*[A-Z]\.\s*(.*)$", part.strip())
            options.append(m.group(1) if m else part.strip())
        questions.append(EvalQuestion(
            # ``key`` has 7 distinct values (one per step-bucket); the unique
            # column is ``question number``.
            qid=f"{r['key']}_{r['question number']}",
            prompt=render_options(str(r["question"]), options),
            gold=str(r["answer"]).strip().upper(),
            kind="mcq", scorer="mcq",
            image_bytes=_bytes_from_hf_image(r["image_path"]),
            meta={"concept": str(r["knowledge concept"]),
                  "steps": str(r["ID"]).rsplit("_", 1)[0]},
        ))
    _apply_llm_judge(questions, "wemath", llm_judge)
    return Benchmark("wemath", _maybe_shuffle_take(questions, limit, shuffle_seed),
                     reference=None, note="testmini")


def load_chartqa(*, llm_judge=False, limit=None, shuffle_seed=None, **_) -> Benchmark:
    """ChartQA test (2500q); relaxed accuracy against the human answer list."""
    df = pd.read_parquet(
        DATASETS_ROOT / "HuggingFaceM4_ChartQA" / "data"
        / "test-00000-of-00001-e2cd0b7a0f9eb20d.parquet"
    )
    questions = [
        EvalQuestion(
            qid=str(i),
            prompt=str(r["query"]),
            gold=[str(a) for a in r["label"]],
            kind="open",
            scorer="chartqa_relaxed",
            image_bytes=_bytes_from_hf_image(r["image"]),
            meta={"human_or_machine": str(r["human_or_machine"])},
        )
        for i, r in df.iterrows()
    ]
    _apply_llm_judge(questions, "chartqa", llm_judge)
    return Benchmark("chartqa", _maybe_shuffle_take(questions, limit, shuffle_seed),
                     reference=None, note="test split; relaxed accuracy")


LOADERS = {
    "vstar": load_vstar,
    "tirbench": load_tirbench,
    "tirbench_24pc": load_tirbench_24pc,
    "realworldqa": load_realworldqa,
    "hrbench_4k": lambda **kw: load_hrbench("4k", **kw),
    "hrbench_8k": lambda **kw: load_hrbench("8k", **kw),
    "mathvista": load_mathvista,
    "mathverse": load_mathverse,
    "mathvision": load_mathvision,
    "mathvision_full": lambda **kw: load_mathvision(split="test", **kw),
    "mmmu_val": load_mmmu_val,
    "wemath": load_wemath,
    "chartqa": load_chartqa,
}


def load_benchmark(name: str, **kwargs) -> Benchmark:
    if name not in LOADERS:
        raise KeyError(f"unknown benchmark {name!r}; known: {sorted(LOADERS)}")
    return LOADERS[name](**kwargs)


__all__ = ["Benchmark", "load_benchmark", "LOADERS", "DATASETS_ROOT"]
