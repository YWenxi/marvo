"""Tests for the margin difficulty filter (filter_kind: margin).

The margin filter keeps an MCQ iff the tool (primary) mode beats the direct
mode by >= margin_delta AND the primary mode solves it at least
margin_min_tool_pass of the time — with NO upper bound on primary pass_rate,
so acc_margin-optimal questions (tool aces, direct fails) survive.
"""

from __future__ import annotations

import pytest

from examples.marvo.client import SolveResult
from examples.marvo.config import load_config
from examples.marvo.data.collect import CollectJob, keep_mcq, solve_stats


def _job(**kw) -> CollectJob:
    base = dict(
        images_jsonl="x.jsonl",
        output="out.parquet",
        challenger_model="qwen3_vl",
        solver_model="qwen3_vl",
    )
    base.update(kw)
    return CollectJob(**base)


def _res(letter: str | None) -> SolveResult:
    return SolveResult(
        pred_letter=letter,
        raw_answer=letter or "",
        status="success" if letter else "no_format",
    )


def _stats(tool_correct: int, direct_correct: int, k: int = 8) -> dict:
    """Stats dict as process_one builds it for margin runs (label = 'A')."""
    tool = [_res("A")] * tool_correct + [_res("B")] * (k - tool_correct)
    direct = [_res("A")] * direct_correct + [_res("B")] * (k - direct_correct)
    st = solve_stats(tool, "A")
    dp = solve_stats(direct, "A")["pass_rate"]
    st["direct_pass_rate"] = dp
    st["tool_direct_margin"] = st["pass_rate"] - dp
    return st


# --- keep_mcq: pass_band (unchanged behavior) --------------------------------------
def test_pass_band_keep_inside():
    job = _job()
    assert keep_mcq(job, {"pass_rate": 0.5})
    assert keep_mcq(job, {"pass_rate": 0.25})
    assert keep_mcq(job, {"pass_rate": 0.75})


def test_pass_band_drop_outside():
    job = _job()
    assert not keep_mcq(job, {"pass_rate": 0.0})
    assert not keep_mcq(job, {"pass_rate": 1.0})


# --- keep_mcq: margin ---------------------------------------------------------------
def test_margin_keeps_tool_dependent_easy():
    # The acc_margin-optimal population the pass_band discards: tool aces it
    # (pass 1.0), direct fails (0.125) -> margin 0.875 >= 0.25. Kept.
    job = _job(filter_kind="margin")
    assert keep_mcq(job, _stats(tool_correct=8, direct_correct=1))


def test_margin_drops_tool_independent_easy():
    # Both modes ace it -> margin 0: no tool signal, dropped.
    job = _job(filter_kind="margin")
    assert not keep_mcq(job, _stats(tool_correct=8, direct_correct=8))


def test_margin_drops_hopeless_in_both_modes():
    # Direct fails but the tool can't solve it either (0.125 < min_tool_pass):
    # noise-floor junk, dropped even though margin is nominally >= delta at
    # higher deltas. With tool=2/8, direct=0/8: margin 0.25 >= delta but
    # tool pass 0.25 == min_tool_pass -> kept (boundary inclusive).
    job = _job(filter_kind="margin")
    assert keep_mcq(job, _stats(tool_correct=2, direct_correct=0))
    assert not keep_mcq(job, _stats(tool_correct=1, direct_correct=0))


def test_margin_respects_delta():
    job = _job(filter_kind="margin", margin_delta=0.5)
    # margin 0.375 < 0.5 -> dropped
    assert not keep_mcq(job, _stats(tool_correct=6, direct_correct=3))
    # margin 0.625 >= 0.5 -> kept
    assert keep_mcq(job, _stats(tool_correct=7, direct_correct=2))


def test_margin_no_upper_bound_on_tool_pass():
    # pass_band would drop pass=1.0; margin keeps it when direct is weak.
    band_job = _job()
    margin_job = _job(filter_kind="margin")
    st = _stats(tool_correct=8, direct_correct=2)
    assert not keep_mcq(band_job, st)
    assert keep_mcq(margin_job, st)


# --- config -------------------------------------------------------------------------
def test_config_defaults():
    cfg = load_config("examples/marvo/configs/base/rzero_qwen2_5_3b.yaml")
    assert cfg.collection.filter_kind == "pass_band"
    assert cfg.collection.margin_delta == pytest.approx(0.25)
    assert cfg.collection.margin_min_tool_pass == pytest.approx(0.25)


def test_config_margin_loads(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(
        "run: {ckpt_root: /tmp/x}\n"
        "collection: {filter_kind: margin, margin_delta: 0.5, margin_min_tool_pass: 0.0}\n"
    )
    cfg = load_config(p)
    assert cfg.collection.filter_kind == "margin"
    assert cfg.collection.margin_delta == pytest.approx(0.5)
    assert cfg.collection.margin_min_tool_pass == pytest.approx(0.0)


def test_config_bad_filter_kind_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(
        "run: {ckpt_root: /tmp/x}\n"
        "collection: {filter_kind: magic}\n"
    )
    with pytest.raises(ValueError, match="filter_kind"):
        load_config(p)


def test_config_margin_with_direct_primary_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(
        "run: {ckpt_root: /tmp/x}\n"
        "challenger: {reward_solver_primary_mode: direct}\n"
        "collection: {filter_kind: margin}\n"
    )
    with pytest.raises(ValueError, match="non-direct primary"):
        load_config(p)


def test_config_margin_range_validated(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(
        "run: {ckpt_root: /tmp/x}\n"
        "collection: {filter_kind: margin, margin_delta: 1.5}\n"
    )
    with pytest.raises(ValueError, match="margin_delta"):
        load_config(p)
