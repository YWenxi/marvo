"""Answer extraction + equivalence for open-ended and math questions.

The math path is a faithful port of ``references/MATH-V/evaluation/utils.py``
(``find_math_answer`` / ``is_equal`` / the ``_strip_string`` fixups) — the
official MathVision scoring — with ONE substitution: ``latex2sympy2`` is not
installable in this environment, so the LaTeX->sympy step goes through
``_latex_eval`` (latex2sympy2 if present, else a small built-in converter
covering the answer shapes these benchmarks actually contain: numbers,
``\\frac``, ``\\sqrt``, powers, ``\\pi``, ``\\infty``). Quirks of the original
(e.g. ``_fix_fracs`` only applied when 'sqrt' is present) are KEPT so scores
stay comparable with the official pipeline.

Also here: MathVista's free_form precision rules (its evaluation/
extract_answer.py quick-extract contract) and ChartQA's relaxed accuracy
(5% relative tolerance on numerics, exact normalized text otherwise, max over
the human answer list).
"""

from __future__ import annotations

import re

# --- MATH-V ports (references/MATH-V/evaluation/utils.py) -----------------------


def is_number(s) -> bool:
    try:
        float(s)
        return True
    except (ValueError, TypeError):
        return False


def _latex_eval(s: str):
    """LaTeX string -> sympy value, or raise. latex2sympy2 when available."""
    try:
        from latex2sympy2 import latex2sympy  # type: ignore
        return latex2sympy(s)
    except ImportError:
        pass
    import sympy

    expr = s
    expr = expr.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    # \frac{a}{b} -> ((a)/(b)), innermost first
    frac_re = re.compile(r"\\frac\{([^{}]*)\}\{([^{}]*)\}")
    while "\\frac" in expr:
        new = frac_re.sub(r"((\1)/(\2))", expr)
        if new == expr:
            break
        expr = new
    expr = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", expr)
    expr = re.sub(r"\\sqrt\s*(\w)", r"sqrt(\1)", expr)
    expr = expr.replace("\\pi", " pi ").replace("\\infty", "oo")
    expr = expr.replace("\\log", "log").replace("\\ln", "log")
    expr = expr.replace("\\cdot", "*").replace("\\times", "*")
    expr = re.sub(r"\\[a-zA-Z]+", " ", expr)  # drop remaining macros
    expr = expr.replace("{", "(").replace("}", ")")
    expr = expr.replace("^", "**").replace("%", "/100")
    return sympy.sympify(expr, evaluate=True)


def eval_tuple(s: str) -> str:
    """Evaluate the expressions inside a '(a,b,...)'/'[...]' string (port)."""
    sl = s[1:-1].split(",")
    try:
        if s[0] == "(" and s[-1] == ")" and len(sl) > 1:
            s = ",".join(
                str(round(eval(str(_latex_eval(sub))), 2))
                if "infty" not in sub and sub not in ["a", "-a"] else sub
                for sub in sl
            )
            return f"({s})"
        elif s[0] == "[" and s[-1] == "]" and len(sl) > 1:
            s = ",".join(
                str(round(eval(str(_latex_eval(sub))), 2))
                if "infty" not in sub and sub not in ["a", "-a"] else sub
                for sub in sl
            )
            return f"[{s}]"
    except Exception:
        return s
    return s


def is_equal(asw: str, gt_asw: str) -> bool:
    """MathVision's official equivalence (references/MATH-V evaluate.py)."""
    asw = asw.lower()
    gt_asw = gt_asw.lower()
    if asw.replace(" ", "") == "" or gt_asw.replace(" ", "") == "":
        return False
    if gt_asw.strip() == asw.strip():
        return True
    asw = eval_tuple(asw)
    gt_asw = eval_tuple(gt_asw)
    if gt_asw == asw:
        return True
    try:
        return round(eval(str(_latex_eval(gt_asw))), 2) == round(
            eval(str(_latex_eval(asw))), 2
        )
    except Exception:
        return False


def delete_extra_zero(n):
    try:
        n = float(n)
    except ValueError:
        return n
    if isinstance(n, int):
        return str(n)
    if isinstance(n, float):
        n = str(n).rstrip("0")
        n = int(n.rstrip(".")) if n.endswith(".") else float(n)
        return str(n)


def _fix_fracs(string):
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        substrs = substrs[1:]
        for substr in substrs:
            new_str += "\\frac"
            if len(substr) > 0 and substr[0] == "{":
                new_str += substr
            else:
                try:
                    assert len(substr) >= 2
                except Exception:
                    return string
                a = substr[0]
                b = substr[1]
                if b != "{":
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}{" + b + "}" + post_substr
                    else:
                        new_str += "{" + a + "}{" + b + "}"
                else:
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}" + b + post_substr
                    else:
                        new_str += "{" + a + "}" + b
    string = new_str
    return string


def _fix_a_slash_b(string):
    if len(string.split("/")) != 2:
        return string
    a, b = string.split("/")
    try:
        a = int(a)
        b = int(b)
        assert string == "{}/{}".format(a, b)
        new_string = "\\frac{" + str(a) + "}{" + str(b) + "}"
        return new_string
    except Exception:
        return string


def _remove_right_units(string):
    splits = string.split("\\text{ ")
    return splits[0]


def _fix_sqrt(string):
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if len(split) > 0 and split[0] != "{":
            a = split[0]
            new_substr = "\\sqrt{" + a + "}" + split[1:]
        else:
            new_substr = "\\sqrt" + split
        new_string += new_substr
    return new_string


def _strip_string(string):
    string = string.replace("\n", "")
    string = string.replace("\\!", "")
    string = string.replace("\\\\", "\\")
    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")
    string = string.replace("\\left", "")
    string = string.replace("\\right", "")
    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")
    string = string.replace("\\$", "")
    string = string.replace("$", "")
    string = _remove_right_units(string)
    string = string.replace("\\%", "")
    string = string.replace("\%", "")
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string
    if len(string.split("=")) == 2:
        string = string.split("=")[-1]
    if len(string.split("\\approx")) == 2:
        string = string.split("\\approx")[-1]
    if "sqrt" in string:
        string = _fix_sqrt(string)
    string = string.replace(" ", "")
    # NOTE: the original guards this on 'sqrt' (almost certainly a bug for
    # 'frac'); kept verbatim for comparability with official MathVision scores.
    if "sqrt" in string:
        string = _fix_fracs(string)
    if string == "0.5":
        string = "\\frac{1}{2}"
    string = _fix_a_slash_b(string)
    return string


def find_math_answer(s: str) -> str:
    """Pull the final answer out of a free-form response (MATH-V port)."""
    s = s.lower()
    if "{}" in s:
        s = s.replace("{}", "")
    try:
        pattern = re.compile("oxed{(.*)}", flags=re.S)
        ans = pattern.findall(s)[-1]
    except Exception:
        ans = s
    if ans.find("}") != -1 and (ans.find("{") == -1 or ans.find("}") < ans.find("{")):
        ans = ans.split("}")[0]
    ans = ans.split("=")[-1]
    ans = ans.split("\\approx")[-1]
    ans = ans.replace(" ", "").replace("\\,", "").replace("∞", "\\infty")
    ans = ans.replace(r"+\infty", r"\infty").replace("\\\\", "\\").replace("\n", "")
    ans = ans.replace("\\text", "").replace("\\mbox", "").replace("bmatrix", "pmatrix")
    ans = ans.replace("\\left", "").replace("\\right", "").replace("^{\\circ}", "")
    ans = ans.replace("^\\circ", "").replace("{m}^3", "").replace("m^3", "")
    ans = ans.replace("{units}", "").replace("units", "").replace("{km}", "").replace("km", "")
    return _strip_string(ans)


# --- numeric helpers for MathVista / ChartQA --------------------------------------
_NUM_RE = re.compile(r"[+-]? *(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


def extract_last_number(s: str) -> float | None:
    """The last number in the string (comma-grouping tolerant)."""
    nums = _NUM_RE.findall(s.replace(",", ""))
    for tok in reversed(nums):
        try:
            return float(tok)
        except ValueError:
            continue
    return None


def extract_free_answer(response: str) -> str:
    """The final-answer substring of a free-form response.

    Prefers the last ``\\boxed{...}`` (the pyvision contract); falls back to
    the text after "the answer is"-style markers, else the last line.
    """
    boxed = re.findall(r"oxed\{(.*)\}", response, flags=re.S)
    if boxed:
        ans = boxed[-1]
        if ans.find("}") != -1 and (ans.find("{") == -1 or ans.find("}") < ans.find("{")):
            ans = ans.split("}")[0]
        return ans.strip()
    low = response.lower()
    for marker in ("the final answer is", "the answer is", "answer:"):
        if marker in low:
            return response[low.rfind(marker) + len(marker):].strip().split("\n")[0]
    lines = [l.strip() for l in response.strip().splitlines() if l.strip()]
    return lines[-1] if lines else ""


# --- MathVista free_form (its evaluation/extract_answer.py quick rules) -----------
def mathvista_free_correct(pred_span: str, gold: str, answer_type: str, precision: str) -> bool:
    """Rule-based MathVista free_form scoring (no GPT judge).

    integer: numeric match after rounding; float: match at the annotation's
    ``precision`` decimals (default 2); text/list: normalized exact match.
    """
    gold = str(gold).strip()
    ans = extract_free_answer(pred_span)
    if answer_type in ("integer", "float"):
        pred_num = extract_last_number(ans)
        if pred_num is None:
            pred_num = extract_last_number(pred_span)
        try:
            gold_num = float(str(gold).replace(",", ""))
        except ValueError:
            return False
        if pred_num is None:
            return False
        if answer_type == "integer":
            return int(round(pred_num)) == int(round(gold_num))
        nd = int(precision) if str(precision).strip() else 2
        return round(pred_num, nd) == round(gold_num, nd)
    # text / list
    norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()
    if norm(ans) == norm(gold):
        return True
    return norm(find_math_answer(pred_span)) == norm(gold)


# --- ChartQA relaxed accuracy -------------------------------------------------------
def chartqa_relaxed_correct(pred_span: str, golds: list[str]) -> bool:
    """ChartQA: numeric within 5% relative tolerance, else normalized exact.

    Scores against the human answer LIST and takes the best (official:
    max over references).
    """
    ans = extract_free_answer(pred_span)
    pred_num = extract_last_number(ans)
    if pred_num is None:
        pred_num = extract_last_number(pred_span)
    norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9.% ]", "", s.lower())).strip()
    for gold in golds:
        gold = str(gold)
        try:
            gold_num = float(gold.replace(",", "").replace("%", ""))
        except ValueError:
            gold_num = None
        if pred_num is not None and gold_num is not None:
            if gold_num == 0:
                if pred_num == 0:
                    return True
            elif abs(pred_num - gold_num) / abs(gold_num) <= 0.05:
                return True
        if norm(ans) and norm(ans) == norm(gold):
            return True
    return False


# --- TIR-Bench per-task judges (references/TIR-Bench/{calculate_score,tools}.py ports) ---
# The official pipeline's LLM extraction stage is replaced by the harness's
# rule-based extract_free_answer (boxed -> "the answer is" -> last line), and
# math_verify's parse/verify fallback (not installable here) by
# extract_last_number equality. Task rules are verbatim: ocr containment,
# word_search int-or-pair, spot_difference int-or-list-IoU (partial credit),
# jigsaw positional fraction (partial credit), else int/float judges.


def _tir_classify(s: str) -> int:
    """Official classify_string: 1 alpha, 2 int, 3 float, 4 other."""
    s = str(s).strip()
    if s.isalpha():
        return 1
    try:
        int(s)
        return 2
    except ValueError:
        pass
    try:
        float(s)
        return 3
    except ValueError:
        pass
    return 4


def _tir_judge_int(extracted: str, answer: str) -> float:
    ex = re.sub(r"[A-Za-z*:\s]+", "", str(extracted).replace("Extracted answer:", "")).strip()
    try:
        return 1.0 if int(ex) == int(str(answer).strip()) else 0.0
    except (ValueError, TypeError):
        pass
    pn, gn = extract_last_number(str(extracted)), extract_last_number(str(answer))
    return 1.0 if pn is not None and gn is not None and pn == gn else 0.0


def _tir_judge_float(extracted: str, answer: str) -> float:
    ex = re.sub(r"[A-Za-z*:\s]+", "", str(extracted).replace("Extracted answer:", "")).strip()
    try:
        return 1.0 if float(ex) == float(str(answer).strip()) else 0.0
    except (ValueError, TypeError):
        pass
    pn, gn = extract_last_number(str(extracted)), extract_last_number(str(answer))
    return 1.0 if pn is not None and gn is not None and pn == gn else 0.0


def _tir_extract_consecutive_integers(s: str) -> list[int]:
    return [int(n) for n in re.findall(r"\d+(?=[,\s]*|\b)", str(s))]


def _tir_extract_two_numbers(text: str) -> tuple[int, int] | None:
    m = re.search(r"\b(\d+)\s*,\s*(\d+)\b", str(text))
    return (int(m.group(1)), int(m.group(2))) if m else None


def _tir_list_iou(l_response: list[int], l_answer: list[int]) -> float:
    union = set(l_response) | set(l_answer)
    if not union:
        return 1.0
    return len(set(l_response) & set(l_answer)) / len(union)


def _tir_extract_n_squared(s: str, n: int) -> list[int]:
    """First run of exactly n^2 numbers in the string (official jigsaw rule)."""
    total = n * n
    for seq in re.findall(r"[\d\s,，]+", str(s)):
        nums = re.findall(r"\d+", seq)
        if len(nums) == total:
            return [int(x) for x in nums]
    raise ValueError(f"no consecutive {total}-number subsequence")


def _tir_compare(l1: list[int], l2: list[int]) -> float:
    """Positional fraction equal (official jigsaw partial credit)."""
    return sum(1 for a, b in zip(l1, l2) if a == b) / len(l1)


def tirbench_correct(task: str, span: str, response: str, gold: str, meta: dict) -> tuple[str, float]:
    """Score one TIR-Bench prediction. Returns (extracted, score) where score
    is fractional for spot_difference (IoU) and jigsaw (positional)."""
    gold = str(gold).strip()
    extracted = extract_free_answer(span) or span.strip()[:80]
    cls = _tir_classify(gold)
    if task == "ocr":
        ans = gold
        img = str(meta.get("image_1", ""))
        if "60.jpg" in img:  # official special cases
            ans = "mobi"
        if "62.jpg" in img:
            ans = "aires"
        return extracted, 1.0 if ans in (response or span) else 0.0
    if task == "word_search":
        if cls == 2:
            return extracted, _tir_judge_int(extracted, gold)
        pair_a, pair_r = _tir_extract_two_numbers(gold), _tir_extract_two_numbers(extracted)
        return extracted, 1.0 if (pair_a is not None and pair_a == pair_r) else 0.0
    if task == "spot_difference":
        if cls == 2:
            return extracted, _tir_judge_int(extracted, gold)
        return extracted, _tir_list_iou(
            _tir_extract_consecutive_integers(extracted),
            _tir_extract_consecutive_integers(gold),
        )
    if task == "jigsaw":
        n = int(meta.get("difficulty", 3))
        try:
            return extracted, _tir_compare(
                _tir_extract_n_squared(gold, n), _tir_extract_n_squared(extracted, n)
            )
        except ValueError:
            return extracted, 0.0
    # instrument / math / symbolic / contrast / visual_search open rows
    if cls == 2:
        return extracted, _tir_judge_int(extracted, gold)
    if cls == 3:
        return extracted, _tir_judge_float(extracted, gold)
    if cls == 1:  # alpha open gold — normalized exact (judge_choice's MC path
        # never applies: single-letter golds are scored by the mcq scorer)
        return extracted, 1.0 if extracted.strip().lower() == gold.lower() else 0.0
    return extracted, 0.0


__all__ = [
    "is_number",
    "is_equal",
    "eval_tuple",
    "find_math_answer",
    "extract_last_number",
    "extract_free_answer",
    "mathvista_free_correct",
    "chartqa_relaxed_correct",
    "tirbench_correct",
]
