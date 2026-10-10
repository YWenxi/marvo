"""Adapter smoke tests on the real datasets + eval-run config validation.

Dataset tests skip when ``datasets/dataset_for_eval`` (or the extracted image
trees) are absent, so the suite stays green on machines without the data.
"""

from __future__ import annotations

import pytest

from examples.marvo.eval.benchmarks import (
    DATASETS_ROOT,
    TIR_ROOT,
    VSTAR_ROOT,
    content_to_letter,
    load_benchmark,
    render_options,
)
from examples.marvo.eval.config import load_eval_config
from examples.marvo.eval.questions import question_data_url

pytestmark = pytest.mark.skipif(
    not DATASETS_ROOT.is_dir(), reason="dataset_for_eval not downloaded"
)


def test_content_to_letter():
    assert content_to_letter("145°", ["135°", "140°", "145°", "150°"]) == "C"
    with pytest.raises(ValueError):
        content_to_letter("nope", ["a", "b"])


def test_render_options():
    assert render_options("q?", ["x", "y"]) == "q?\nA. x\nB. y"


def _check(questions, n):
    assert len(questions) == n
    for q in questions:
        assert q.prompt.strip(), q.qid
        assert q.gold, q.qid
        assert q.kind in ("mcq", "open", "math")
        assert q.scorer in ("mcq", "math", "mathvista_free", "chartqa_relaxed", "tirbench")
        assert question_data_url(q).startswith("data:image/jpeg;base64,")


def test_vstar_adapter():
    if not VSTAR_ROOT.is_dir():
        pytest.skip("vstar_bench not present")
    _check(load_benchmark("vstar", limit=3).questions, 3)


def test_aggregate_pass_and_maj():
    from examples.marvo.eval.scoring import aggregate

    scored = [
        # q1: 2/3 samples right, majority A (2 of 3 extracted), gold A
        {"question_id": "1", "sample_idx": 0, "kind": "mcq", "gold": "A", "meta": {},
         "extracted": "A", "correct": 1.0, "status": "success"},
        {"question_id": "1", "sample_idx": 1, "kind": "mcq", "gold": "A", "meta": {},
         "extracted": "B", "correct": 0.0, "status": "success"},
        {"question_id": "1", "sample_idx": 2, "kind": "mcq", "gold": "A", "meta": {},
         "extracted": "A", "correct": 1.0, "status": "success"},
        # q2: all wrong
        {"question_id": "2", "sample_idx": 0, "kind": "mcq", "gold": "C", "meta": {},
         "extracted": "A", "correct": 0.0, "status": "success"},
        {"question_id": "2", "sample_idx": 1, "kind": "mcq", "gold": "C", "meta": {},
         "extracted": "A", "correct": 0.0, "status": "success"},
    ]
    agg = aggregate(scored)["overall"]
    assert agg["num_questions"] == 2
    assert abs(agg["accuracy"] - (2 / 3 + 0) / 2) < 1e-9      # avg@n
    assert abs(agg["pass_at_n"] - (1.0 + 0.0) / 2) < 1e-9     # q1 passes, q2 not
    assert abs(agg["maj_at_n"] - (1.0 + 0.0) / 2) < 1e-9      # q1 majority A == gold


def test_tirbench_adapter():
    if not TIR_ROOT.is_dir():
        pytest.skip("TIR-Bench not present")
    bench = load_benchmark("tirbench")
    assert len(bench.questions) == 1215
    _check(bench.questions[:3] + bench.questions[-3:], 6)
    kinds = {q.kind for q in bench.questions}
    assert kinds == {"mcq", "open"}
    mcq = [q for q in bench.questions if q.kind == "mcq"]
    assert len(mcq) == 665
    assert all(q.gold in "ABCDEFG" for q in mcq)
    two = [q for q in bench.questions if q.meta.get("two_image")]
    assert len(two) == 40
    assert all(q.image_bytes for q in two)
    cats = {q.meta["category"] for q in bench.questions}
    assert len(cats) == 13


def test_tirbench_24pc_adapter():
    if not TIR_ROOT.is_dir():
        pytest.skip("TIR-Bench not present")
    bench = load_benchmark("tirbench_24pc")
    assert len(bench.questions) == 196
    assert all(q.kind == "mcq" and q.gold in "ABCDEFG" for q in bench.questions)


def test_tirbench_scorer():
    from examples.marvo.eval.extract import tirbench_correct

    # int judges (instrument/math/symbolic/contrast/visual_search open rows)
    assert tirbench_correct("instrument", "The answer is \\boxed{72}.", "", "72", {})[1] == 1.0
    assert tirbench_correct("instrument", "\\boxed{71}", "", "72", {})[1] == 0.0
    # ocr: containment in the raw response + the 60.jpg special case
    assert tirbench_correct("ocr", "...", "it reads PEAEC clearly", "PEAEC", {})[1] == 1.0
    assert tirbench_correct("ocr", "...", "it reads mobi", "IGNORED", {"image_1": "data/ocr/60.jpg"})[1] == 1.0
    # word_search: int or (a, b) pair
    assert tirbench_correct("word_search", "\\boxed{5}", "", "5", {})[1] == 1.0
    assert tirbench_correct("word_search", "\\boxed{40, 23}", "", "[40, 23]", {})[1] == 1.0
    assert tirbench_correct("word_search", "\\boxed{23, 40}", "", "[40, 23]", {})[1] == 0.0
    # spot_difference: list IoU partial credit
    s = tirbench_correct("spot_difference", "\\boxed{7, 11, 12}", "", "7, 11, 12, 13", {})[1]
    assert 0.0 < s < 1.0
    assert tirbench_correct("spot_difference", "\\boxed{7, 11, 12, 13}", "", "7, 11, 12, 13", {})[1] == 1.0
    # jigsaw: positional fraction, n from meta difficulty
    gold9 = "[4, 1, 8, 9, 3, 6, 2, 7, 5]"
    assert tirbench_correct("jigsaw", gold9, "", gold9, {"difficulty": 3})[1] == 1.0
    s = tirbench_correct("jigsaw", "[9, 9, 9, 9, 3, 6, 2, 7, 5]", "", gold9, {"difficulty": 3})[1]
    assert abs(s - 6 / 9) < 1e-9
    assert tirbench_correct("jigsaw", "no numbers here", "", gold9, {"difficulty": 3})[1] == 0.0


def test_realworldqa_adapter():
    bench = load_benchmark("realworldqa")
    assert len(bench.questions) == 765
    # multi-parquet concat must reindex — collided qids merge different
    # questions at aggregation (2026-09-06 bug: n read 383 instead of 765)
    qids = [q.qid for q in bench.questions]
    assert len(set(qids)) == len(qids)
    _check(bench.questions[:3] + bench.questions[-3:], 6)
    kinds = {q.kind for q in bench.questions}
    assert kinds == {"mcq", "open"}  # letters for MC rows, short-answer rest
    assert all(len(q.gold) == 1 for q in bench.questions if q.kind == "mcq")


def test_hrbench_adapters():
    for name in ("hrbench_4k", "hrbench_8k"):
        qs = load_benchmark(name, limit=3).questions
        _check(qs, 3)
        assert all(q.gold in "ABCD" for q in qs)
        assert "\nA. " in qs[0].prompt and "\nD. " in qs[0].prompt


def test_mathvista_adapter():
    bench = load_benchmark("mathvista", limit=20, shuffle_seed=0)
    _check(bench.questions, 20)
    mcq = [q for q in bench.questions if q.kind == "mcq"]
    if mcq:
        assert all(q.gold in "ABCDEFGH" for q in mcq)
        assert all(q.prompt.startswith("Hint:") for q in mcq)


def test_mathvista_official_prompt():
    bench = load_benchmark("mathvista", official_prompt=True, llm_judge=True,
                           limit=40, shuffle_seed=0)
    mcq = [q for q in bench.questions if q.kind == "mcq"]
    free = [q for q in bench.questions if q.kind != "mcq"]
    assert mcq and free
    # official prep: no Hint line, "A. choice"-style options
    assert all(not q.prompt.startswith("Hint:") for q in bench.questions)
    assert all("\nA. " in q.prompt for q in mcq)
    # llm_judge reroutes non-MCQ rows, keeping the rule fallback + ICE set
    assert all(q.scorer == "llm_judge" for q in free)
    assert all(q.meta["rule_scorer"] == "mathvista_free" for q in free)
    assert all(q.meta["ice_set"] == "math" for q in free)
    assert all(q.scorer == "mcq" for q in mcq)


def test_mathverse_adapter():
    qs = load_benchmark("mathverse", limit=10, shuffle_seed=0).questions
    _check(qs, 10)
    assert all(q.prompt.startswith("Please first conduct reasoning") for q in qs)
    # version filter
    one = load_benchmark("mathverse", versions=["Vision Only"], limit=None).questions
    assert len(one) == 788
    assert all(q.meta["version"] == "Vision Only" for q in one)


def test_mathvision_adapter():
    bench = load_benchmark("mathvision")
    assert len(bench.questions) == 304
    _check(bench.questions[:5] + bench.questions[-5:], 10)
    kinds = {q.kind for q in bench.questions}
    assert kinds == {"mcq", "math"}


def test_chartqa_adapter():
    qs = load_benchmark("chartqa", limit=3).questions
    _check(qs, 3)
    assert all(isinstance(q.gold, list) for q in qs)


def test_eval_config_load(tmp_path):
    cfg_path = tmp_path / "eval.yaml"
    cfg_path.write_text(
        """
model:
  path: /nonexistent/model
sampling:
  modes: [pyvision, direct]
  temperature: 0.0
  max_workers: 32
benchmarks:
  - name: mathvision
    limit: 40
  - name: mathverse
    loader: {versions: ["Vision Dominant"]}
    sampling: {max_workers: 16}
out_dir: /tmp/bench_out
tag: smoke
"""
    )
    cfg = load_eval_config(cfg_path)
    assert cfg.sampling.modes == ["pyvision", "direct"]
    assert cfg.benchmarks[1].loader["versions"] == ["Vision Dominant"]
    merged = cfg.sampling.merged(cfg.benchmarks[1].sampling)
    assert merged.max_workers == 16 and cfg.sampling.max_workers == 32
    with pytest.raises(ValueError, match="unknown"):
        cfg.sampling.merged({"bogus": 1})


def test_eval_config_rejects_unknown(tmp_path):
    cfg_path = tmp_path / "bad.yaml"
    cfg_path.write_text("model: {path: /x}\nbenchmarks: [{name: vstar}]\nnope: 1\n")
    with pytest.raises(ValueError, match="unknown top-level"):
        load_eval_config(cfg_path)


def test_example_config_loads():
    cfg = load_eval_config(
        "examples/marvo/configs/eval/pyvision_image_7b_sft.yaml"
    )
    assert cfg.model.fleet == "auto"
    assert {b.name for b in cfg.benchmarks} >= {
        "vstar", "hrbench_4k", "mathvision", "mathverse",
    }
