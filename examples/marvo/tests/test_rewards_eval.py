"""Pin the reward formulas and eval metrics against the v1 implementations."""

from __future__ import annotations

import pytest

from examples.visual_rzero.exps.challenger_explore import compute_metrics as v1_cm
from examples.visual_rzero.exps.challenger_rl import reward as v1_reward

from examples.marvo.pipeline import eval_phase as v2_eval
from examples.marvo.rewards.solver_scored import reward_from_summaries as v2_formula

# Types whose formulas must match v1 exactly. log_acc_margin is excluded on
# purpose: v1 sets p_tool/p_direct but never returns (latent fall-through bug
# that raises ValueError); v2 returns the intended log ratio (fixed, noted in
# rewards/solver_scored.py).
_SHARED_TYPES = [
    "acc", "uncertainty", "acc_margin", "uncertainty_margin",
    "sigmoid_acc_margin", "log_acc_margin_plus_0125",
    "acc_sq_margin", "acc_sqrt_margin",
]

SUMMARIES = {
    "tool": {"acc": 0.75, "unc": 0.5, "unc_gold": 0.6},
    "direct": {"acc": 0.25, "unc": 0.8, "unc_gold": 0.3},
}


@pytest.mark.parametrize("reward_type", _SHARED_TYPES)
def test_reward_formula_parity(reward_type):
    for primary in ("tool", "direct"):
        assert v2_formula(reward_type, SUMMARIES, primary) == pytest.approx(
            v1_reward._reward_from_summaries(reward_type, SUMMARIES, primary)
        )


def test_log_acc_margin_fixed():
    # v1 raises for this type (fall-through); v2 returns log((a_t+1)/(a_d+1)).
    import math

    assert v2_formula("log_acc_margin", SUMMARIES, "tool") == pytest.approx(
        math.log(1.75 / 1.25)
    )
    with pytest.raises(ValueError):
        v1_reward._reward_from_summaries("log_acc_margin", SUMMARIES, "tool")


# --- gold_answer tool_bonus (process shaping for tool usage) ---------------------
def _gold_sample(final_raw, *, calls=None, gold="B"):
    from slime.utils.types import Sample

    s = Sample()
    s.metadata = {"gold_label": gold, "final_answer_raw": final_raw}
    if calls is not None:
        s.metadata["solver_num_tool_calls"] = calls
    s.response = ""
    return s


def _run_reward(reward, sample):
    import asyncio

    return asyncio.run(reward(None, sample))


def test_tool_bonus_paid_for_tool_use_regardless_of_outcome():
    from examples.marvo.rewards.gold_answer import GoldAnswerReward

    r = GoldAnswerReward(tool_bonus=0.2)
    # Correct with inspection: 1.0 + 0.2.
    assert _run_reward(r, _gold_sample("<answer>(B)</answer>", calls=3)) == pytest.approx(1.2)
    # Wrong with inspection: 0.0 + 0.2 (prices the process, not the outcome).
    assert _run_reward(r, _gold_sample("<answer>(A)</answer>", calls=3)) == pytest.approx(0.2)
    # Correct quick guess, no tool call: just 1.0.
    assert _run_reward(r, _gold_sample("<answer>(B)</answer>", calls=0)) == pytest.approx(1.0)
    # Direct-mode row (no metrics key at all): just 1.0.
    assert _run_reward(r, _gold_sample("<answer>(B)</answer>")) == pytest.approx(1.0)


def test_tool_bonus_min_calls_and_requires_correct():
    from examples.marvo.rewards.gold_answer import GoldAnswerReward

    r = GoldAnswerReward(tool_bonus=0.2, tool_bonus_min_calls=2)
    assert _run_reward(r, _gold_sample("<answer>(B)</answer>", calls=1)) == pytest.approx(1.0)
    assert _run_reward(r, _gold_sample("<answer>(B)</answer>", calls=2)) == pytest.approx(1.2)

    rc = GoldAnswerReward(tool_bonus=0.2, tool_bonus_requires_correct=True)
    assert _run_reward(rc, _gold_sample("<answer>(A)</answer>", calls=3)) == pytest.approx(0.0)
    assert _run_reward(rc, _gold_sample("<answer>(B)</answer>", calls=3)) == pytest.approx(1.2)


def test_tool_bonus_never_paid_without_commit():
    from examples.marvo.rewards.gold_answer import GoldAnswerReward

    r = GoldAnswerReward(tool_bonus=0.2)
    # Derailed episode (tool calls but no <answer> commit): format penalty only.
    assert _run_reward(r, _gold_sample("still thinking...", calls=5)) == pytest.approx(-0.5)


def test_tool_bonus_default_zero_is_v1_parity():
    from examples.marvo.rewards.gold_answer import GoldAnswerReward

    r = GoldAnswerReward()  # tool_bonus defaults to 0.0
    assert _run_reward(r, _gold_sample("<answer>(B)</answer>", calls=3)) == pytest.approx(1.0)
    assert _run_reward(r, _gold_sample("<answer>(A)</answer>", calls=3)) == pytest.approx(0.0)
    assert _run_reward(r, _gold_sample("no commit", calls=3)) == pytest.approx(-0.5)


def test_eval_letter_extraction_parity():
    cases = [
        "The answer is B.",
        "(C) A white neon sign",
        "A is correct",
        "final answer: D",
        "I think the answer is A or maybe B",
        "nothing here",
        "",
    ]
    for text in cases:
        assert v2_eval.extract_mc_letter(text) == v1_cm.extract_mc_letter(text), text


def test_eval_uncertainty_parity():
    letters_cases = [
        ["A", "A", "B", None],
        ["A", "A", "A", "A"],
        [None, None],
        ["A", "B", "C", "D"],
    ]
    for letters in letters_cases:
        assert v2_eval._uncertainty(letters) == v1_cm._uncertainty(letters)
        assert v2_eval._uncertainty(letters, pseudo="A") == v1_cm._uncertainty(letters, pseudo="A")


def _rec(qid, idx, label, pred, cat="cat1"):
    return {"question_id": qid, "sample_idx": idx, "label": label,
            "category": cat, "pred_ans": pred, "status": "success"}


def test_eval_per_question_and_aggregate_parity():
    tool = [
        _rec("q1", 0, "A", "The answer is A"),
        _rec("q1", 1, "A", "The answer is B"),
        _rec("q2", 0, "C", "(C)"),
        _rec("q2", 1, "C", "(C)"),
    ]
    direct = [
        _rec("q1", 0, "A", "The answer is A"),
        _rec("q1", 1, "A", "The answer is A"),
        _rec("q2", 0, "C", "(D)"),
        _rec("q2", 1, "C", "(A)"),
    ]
    assert v2_eval._per_question_metrics("q1", tool[:2], direct[:2]) == \
           v1_cm._per_question_metrics("q1", tool[:2], direct[:2])
    pq = [
        v1_cm._per_question_metrics("q1", tool[:2], direct[:2]),
        v1_cm._per_question_metrics("q2", tool[2:], direct[2:]),
    ]
    assert v2_eval._aggregate(pq) == v1_cm._aggregate(pq)


def test_extract_letter_scored_handles_content_boxed():
    """Score-time extraction must handle models that box option CONTENT
    (\\boxed{'A) white'}, \\boxed{'right'}) — the strict extractor scores all
    of those None (measured: PyVision-Video-7B-SFT strict V* read 0.136 vs
    0.712 tolerant, 2026-08-31). Rows carry mcq_text for exactly this."""
    qtext = "What color is the glove?\nA. white\nB. black\nC. red\nD. blue"
    rec = {"pred_ans": "\\boxed{'A) white'}", "mcq_text": qtext}
    assert v2_eval._extract_letter_scored(rec) == "A"
    # legacy rows without mcq_text fall back to the strict extractor
    assert v2_eval._extract_letter_scored({"pred_ans": "\\boxed{B}"}) == "B"
    # ... which cannot map pure-content answers (the failure mode this fixes)
    assert v2_eval._extract_letter_scored({"pred_ans": "\\boxed{'white'}"}) is None
    assert v2_eval._extract_letter_scored(
        {"pred_ans": "\\boxed{'white'}", "mcq_text": qtext}) == "A"


def test_per_question_metrics_uses_mcq_text():
    tool = [{"sample_idx": 0, "pred_ans": "\\boxed{'right'}", "label": "A",
             "category": "relative_position",
             "mcq_text": "Where is X?\nA. right\nB. left\nC. up\nD. down"}]
    direct = [{"sample_idx": 0, "pred_ans": "\\boxed{B}", "label": "A",
               "category": "relative_position",
               "mcq_text": "Where is X?\nA. right\nB. left\nC. up\nD. down"}]
    m = v2_eval._per_question_metrics("q1", tool, direct)
    assert m["acc_tool_at_n"] == 1.0 and m["acc_direct_at_n"] == 0.0
