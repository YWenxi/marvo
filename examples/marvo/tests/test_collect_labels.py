"""Tests for the collection label source (challenger gold vs solver vote)."""

from __future__ import annotations

import pytest

from examples.marvo.client import SolveResult
from examples.marvo.config import load_config
from examples.marvo.data.collect import effective_gold_label, solve_stats


def _res(letter: str | None) -> SolveResult:
    return SolveResult(
        pred_letter=letter,
        raw_answer=letter or "",
        status="success" if letter else "no_format",
    )


# --- effective_gold_label ---------------------------------------------------------
def test_challenger_source_ignores_votes():
    results = [_res("A"), _res("A"), _res("B")]
    assert effective_gold_label(results, "C", "challenger") == "C"


def test_solver_vote_picks_majority():
    results = [_res("A"), _res("B"), _res("B"), _res(None), _res("A"), _res("B")]
    assert effective_gold_label(results, "C", "solver_vote") == "B"


def test_solver_vote_drops_uncommitted_mcq():
    results = [_res(None), _res(None)]
    assert effective_gold_label(results, "C", "solver_vote") is None


def test_unknown_source_raises():
    with pytest.raises(ValueError, match="label_source"):
        effective_gold_label([_res("A")], "A", "magic")


def test_solver_vote_pass_rate_is_majority_share():
    # With the vote as the label, solve_stats' pass_rate = majority share, so
    # the difficulty band filters self-consistency: 5/8 = 0.625 is in-band,
    # 8/8 = 1.0 and a 3-way split (3/8 = 0.375 stays, 2/8 drops) behave like
    # the gold-correctness analogs.
    results = [_res("B")] * 5 + [_res("A")] * 2 + [_res("C")]
    label = effective_gold_label(results, "D", "solver_vote")
    assert label == "B"
    assert solve_stats(results, label)["pass_rate"] == pytest.approx(5 / 8)


# --- config -----------------------------------------------------------------------
def test_config_default_label_source():
    cfg = load_config("examples/marvo/configs/base/rzero_qwen2_5_3b.yaml")
    assert cfg.collection.label_source == "challenger"


def test_config_solver_vote_loads(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(
        "run: {ckpt_root: /tmp/x}\n"
        "collection: {label_source: solver_vote}\n"
    )
    assert load_config(p).collection.label_source == "solver_vote"


def test_config_bad_label_source_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(
        "run: {ckpt_root: /tmp/x}\n"
        "collection: {label_source: magic}\n"
    )
    with pytest.raises(ValueError, match="label_source"):
        load_config(p)
