"""Unit tests for the eval answer extraction + scoring ports.

The math cases pin parity with references/MATH-V/evaluation (official
MathVision scoring): find_math_answer extraction shapes and is_equal
equivalence, incl. the quirks we intentionally kept (see eval/extract.py).
"""

from __future__ import annotations

from examples.marvo.eval.extract import (
    chartqa_relaxed_correct,
    extract_free_answer,
    extract_last_number,
    find_math_answer,
    is_equal,
    mathvista_free_correct,
)
from examples.marvo.eval.scoring import score_mcq, score_math


def test_find_math_answer_boxed():
    assert find_math_answer(r"the answer is \boxed{42}") == "42"
    assert find_math_answer(r"\boxed{\frac{1}{2}}") == "\\frac{1}{2}"
    # multiple boxed: the official regex is GREEDY (`oxed{(.*)}` over the
    # whole string), so the span runs from the first \boxed{ to the last }
    # and the unbalanced-} cut then keeps the FIRST content. Verbatim port.
    assert find_math_answer(r"\boxed{3} wait \boxed{4}") == "3"
    # unbalanced closing brace: cut at it
    assert find_math_answer(r"\boxed{42} extra") == "42"


def test_find_math_answer_strips_units_and_degrees():
    assert find_math_answer(r"\boxed{40^{\circ}}") == "40"
    assert find_math_answer(r"\boxed{5 \text{ km}}") == "5"
    assert find_math_answer(r"\boxed{50\%}") == "50"


def test_find_math_answer_equals_and_approx():
    assert find_math_answer(r"\boxed{x = 7}") == "7"
    assert find_math_answer(r"\boxed{d \approx 11.8}") == "11.8"


def test_is_equal_basic():
    assert is_equal("42", "42")
    assert is_equal("42.0", "42")
    assert is_equal("", "42") is False
    assert is_equal("41", "42") is False


def test_is_equal_latex_numeric():
    assert is_equal(r"\frac{1}{2}", "0.5")
    assert is_equal(r"\sqrt{4}", "2")
    assert is_equal(r"2^3", "8")
    assert is_equal(r"\frac{3}{2}", "1.5")
    assert is_equal(r"\frac{1}{2}", "0.6") is False


def test_is_equal_tuples():
    assert is_equal("(1,2)", "(1,2)")
    assert is_equal("(1,2)", "(1,3)") is False


def test_score_math_uses_both_sides_normalized():
    # the runner scores the extracted <answer> SPAN (tags already stripped)
    pred, ok = score_math(r"\boxed{\frac{11.8}{1}}", "11.8")
    assert ok and pred
    pred, ok = score_math("The final answer is \\boxed{2191.7}", "2191.7 metres")
    assert ok


def test_extract_free_answer_priority():
    assert extract_free_answer("blah\nThe answer is 17.") == "17."
    assert extract_free_answer(r"<answer>\boxed{3.5}</answer>") == "3.5"
    assert extract_free_answer("line one\nlast line") == "last line"
    assert extract_free_answer("") == ""


def test_extract_last_number():
    assert extract_last_number("about 1,234 units") == 1234.0
    assert extract_last_number("no numbers") is None
    assert extract_last_number("-3.5 degrees") == -3.5


def test_mathvista_free_integer():
    assert mathvista_free_correct(r"<answer>\boxed{5}</answer>", "5", "integer", "")
    assert mathvista_free_correct(r"the answer is 5.0", "5", "integer", "")
    assert not mathvista_free_correct(r"\boxed{6}", "5", "integer", "")


def test_mathvista_free_float_precision():
    assert mathvista_free_correct(r"\boxed{1.21}", "1.2", "float", "1")
    assert not mathvista_free_correct(r"\boxed{1.21}", "1.2", "float", "2")


def test_mathvista_free_text():
    assert mathvista_free_correct("The answer is Yes.", "yes", "text", "")
    assert not mathvista_free_correct("The answer is No.", "yes", "text", "")


def test_chartqa_relaxed():
    assert chartqa_relaxed_correct(r"\boxed{14}", ["14"])
    assert chartqa_relaxed_correct(r"\boxed{14.5}", ["14"])          # within 5%
    assert not chartqa_relaxed_correct(r"\boxed{15.5}", ["14"])      # outside 5%
    assert chartqa_relaxed_correct("The answer is France", ["france"])
    assert chartqa_relaxed_correct(r"\boxed{3}", ["5", "3"])         # max over refs
    assert not chartqa_relaxed_correct("no answer here", ["14"])


def test_score_mcq_letter_and_content():
    letter, ok = score_mcq(r"<answer>\boxed{B}</answer>", "B", "q?\nA. x\nB. y")
    assert ok and letter == "B"
    # content-boxed: \boxed{right} matches option C's text
    letter, ok = score_mcq(
        r"<answer>\boxed{right}</answer>", "C", "q?\nA. left\nB. up\nC. right"
    )
    assert ok and letter == "C"
    # HRBench regression: option CONTENT ending in a capital letter
    # ("A. 27B") breaks the inline option parser; the line-anchored
    # eval fallback must still map \boxed{'27B'} -> A
    letter, ok = score_mcq(
        r"\boxed{'27B'}", "A",
        "What number is displayed?\nA. 27B\nB. 37B\nC. 27D\nD. 27E",
    )
    assert ok and letter == "A"
    letter, ok = score_mcq("I cannot tell", "A", "q?\nA. x\nB. y")
    assert not ok
