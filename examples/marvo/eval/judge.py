"""The official PyVision-RL-Eval LLM judge (pluggable, rules-fallback default).

Port of ``references/PyVision-RL-Eval/cal_score/answer_verify.py``:

  * the judge prompt = ``get_chat_template()`` + a per-benchmark ICE few-shot
    set (visual_search / math / chart — the official ``data_source`` mapping:
    mathvista was judged with ``wemath-pro`` i.e. the MATH set per
    ``cal_score/run_data.sh``) + the [Question]/[Standard Answer]/
    [Model_answer]/Judgement: test block;
  * the judge input is the EXTRACTED answer (balanced-brace last ``\\boxed{}``
    of the response — port of ``evaluation/eval_gpt_pl.py:extract_answer``);
    a response with no boxed content scores 0 without a judge call
    (official: the scoring worker throws, item scored 0);
  * anti-hack: extracted answers containing ``<interpreter>``/``<answer>``/
    ``\\boxed`` or >= 1000 chars score 0 (official compute_score);
  * verdict parse: last "Judgement:" segment containing 1/0 (temp 0.6, random
    seed — seed not reproduced, we send none).

Backend is any OpenAI-compatible endpoint via env:
``OFFICIAL_JUDGE_BASE_URL`` / ``OFFICIAL_JUDGE_MODEL`` /
``OFFICIAL_JUDGE_API_KEY`` (default "EMPTY"). With no env configured,
:func:`get_judge` returns None and callers fall back to the benchmark's
rule-based scorer (stamped ``judge: rules-fallback`` in the metrics).
"""

from __future__ import annotations

import logging
import os
import re

logger = logging.getLogger(__name__)


# --- official prompt text (answer_verify.py, verbatim) ---------------------------

_CHAT_TEMPLATE = """
Below are two answers to a question. Question is [Question], [Standard Answer] is the standard answer to the question, and [Model_answer] is the answer extracted from a model's output to this question.  Determine whether these two answers are consistent.
Note that [Model Answer] is consistent with [Standard Answer] whenever they are essentially the same. If the meaning is expressed in the same way, it is considered consistent, for example, 'pink' and 'it is pink'.
If they are consistent, Judement is 1; if they are different, Judement is 0. Just output Judement and don't output anything else.\n\n
"""

_ICE_VISUAL_SEARCH = [
    "\n[Question]: Is the countertop tan or blue?\n[Standard Answer]: The countertop is tan.\n[Model_answer] : tan\nJudgement: 1\n",
    "\n[Question]: On which side of the picture is the barrier?\n[Standard Answer]: The barrier is on the left side of the picture.\n[Model_answer] : left\nJudgement: 1\n",
    "\n[Question]: Is the kite brown and large?\n[Standard Answer]: Yes, the kite is brown and large.\n[Model_answer] : Yes\nJudgement: 1\n",
    "\n[Question]: Are the spots on a giraffe?\n[Standard Answer]: No, the spots are on a banana.\n[Model_answer] : no\nJudgement: 1\n",
    "\n[Question]: Who is wearing pants?\n[Standard Answer]: The boy is wearing pants.\n[Model_answer] : The person in the picture is wearing pants.\nJudgement: 1\n",
    "\n[Question]: Is the man phone both blue and closed?\n[Standard Answer]: Yes, the man phone is both blue and closed.\n[Model_answer] : No.\nJudgement: 0\n",
    "\n[Question]: What color is the towel in the center of the picture?\n[Standard Answer]: The towel in the center of the picture is blue.\n[Model_answer] : The towel in the center of the picture is pink.\nJudgement: 0\n",
]

_ICE_MATH = [
    "\n[Question]: The histogram below shows the distribution of Mike's 8 shots. What is Mike's average score ( )?\n[Standard Answer]: 8\n[Model_answer]: 8\nJudgement: 1\n",
    "\n[Question]: A factory produces products. A product is randomly selected, and the random variable X is defined as follows: X=1 indicates the product is qualified, X=0 indicates the product is unqualified. The probability that a product is qualified is 0.7. What is the probability that both of two randomly selected products are qualified?\n[Standard Answer]: 0.49\n[Model_answer]: 0.7 × 0.7 = 0.49\nJudgement: 1\n",
    "\n[Question]: From a box containing 10 balls, 3 red and 7 blue, balls are drawn with replacement. Let S₄ be the total number of red balls drawn in 4 draws. Find P(S₄ ≥ 2).\n[Standard Answer]: 0.348\n[Model_answer]: 0.348\nJudgement: 1\n",
    "\n[Question]: The lifetime X (in hours) of a component follows an exponential distribution with parameter λ=0.3. Find P(X>10).\n[Standard Answer]: 0.05\n[Model_answer]: 0.394\nJudgement: 0\n",
    "\n[Question]: The random variable X has a probability density function as shown in the figure. What should the coefficient k be?\n[Standard Answer]: 3/8\n[Model_answer]: 0.375\nJudgement: 1\n",
    "\n[Question]: As shown in the figure, the curve is the probability density function of a normal distribution. Calculate the variance.\n[Standard Answer]: 100\n[Model_answer]: 50\nJudgement: 0\n",
    "\n[Question]: As shown in the figure, the bar chart represents the probability distribution of a discrete random variable X. Calculate the standard deviation.\n[Standard Answer]: 1.4\n[Model_answer]: 1.4\nJudgement: 1\n",
    "\n[Question]: Given that X ~ N(80, 4²), what is P(X < 76)?\n[Standard Answer]: 0.1587\n[Model_answer]: 0.84\nJudgement: 0\n",
    "\n[Question]: The lifetime X of a component follows an exponential distribution with parameter λ=0.1. Calculate the probability that the lifetime exceeds 10 hours, P(X>10).\n[Standard Answer]: 0.394\n[Model_answer]: 0.394\nJudgement: 1\n",
    "\n[Question]: The bar chart shows the distribution of scores from Mike’s 8 attempts. What is the mean score?\n[Standard Answer]: 8.125\n[Model_answer]: 8.12\nJudgement: 1\n",
]

_ICE_CHART = [
    "\n[Question]: What is the title of the chart?\n[Standard Answer]: The title of the chart is 'Comparison of Literacy Rates by Country'.\n[Model_answer]: Comparison of Literacy Rates by Country\nJudgement: 1\n",
    "\n[Question]: How many subplots are present in the figure?\n[Standard Answer]: There are 4 subplots in the figure.\n[Model_answer]: Four subplots.\nJudgement: 1\n",
    "\n[Question]: What is the color used for the background of the overall chart?\n[Standard Answer]: The color used for the background of the overall chart is off-white.\n[Model_answer]: white\nJudgement: 0\n",
    "\n[Question]: What is the percentage increase in the number of 'Prototypes Developed' compared to 'Ideas Proposed'?\n[Standard Answer]: The values for 'Prototypes Developed' and 'Ideas Proposed' are 800 and 500 respectively. The percentage increase is [(800 - 500) / 500] * 100 = 60%. Answer: 60%.\n[Model_answer]: 60%\nJudgement: 1\n",
    "\n[Question]: Which metric has the smallest value across all quartiles, and what is the corresponding quartile and value?\n[Standard Answer]: The smallest value is 65.0, corresponding to the metric 'Skewness' and quartile 'Q1'. Answer: Skewness, Q1, 65.0\n[Model_answer]: Q1 of Skewness, value 65.0\nJudgement: 1\n",
]

# Our benchmark -> the official ICE set its judge prompts used. mathvista is
# documented (run_data.sh: data_source wemath-pro => the MATH set); the other
# math benchmarks follow it; chart-style and visual open-ended follow ecd /
# deepeyes-minio3 respectively.
ICE_SETS = {
    "math": _ICE_MATH,
    "visual_search": _ICE_VISUAL_SEARCH,
    "chart": _ICE_CHART,
}
BENCHMARK_ICE_SET = {
    "mathvista": "math",
    "mathverse": "math",
    "mathvision": "math",
    "chartqa": "chart",
    "realworldqa": "visual_search",
}


def build_judge_prompt(question: str, gold: str, extracted: str, ice_set: str) -> str:
    """The official judge prompt: chat template + ICE examples + test block."""
    demo = _CHAT_TEMPLATE
    for ex in ICE_SETS[ice_set]:
        demo += ex + "\n\n"
    return (
        f"{demo}\n[Question]: {question}\n[Standard Answer]: {gold}\n"
        f"[Model_answer] : {extracted}\nJudgement:"
    )


# --- official answer extraction (eval_gpt_pl.py:extract_answer, balanced braces) ---

def official_boxed_extract(response: str) -> list[str]:
    """All balanced ``\\boxed{...}`` contents of the response (official port,
    including the ``\\box`` fixup). The judge consumes results[-1]."""
    s = response.replace("\box", "\\box")
    results = []
    for m in re.finditer(r"\\boxed\{", s):
        stack = []
        content_start = m.start() + len("\\boxed{")
        content_end = None
        for i in range(content_start, len(s)):
            if s[i] == "{":
                stack.append(i)
            elif s[i] == "}":
                if not stack:
                    content_end = i
                    break
                stack.pop()
        if content_end is not None:
            results.append(s[content_start:content_end])
    return results


def judge_input(response: str) -> str | None:
    """The official judge input: last boxed content; None = no boxed answer
    (official scores those 0 without judging). Anti-hack: spans containing
    interpreter/answer/boxed markers or >= 1000 chars score 0."""
    boxes = official_boxed_extract(response)
    if not boxes:
        return None
    ans = boxes[-1].strip()
    if not ans:
        return None
    if "<interpreter>" in ans or "<answer>" in ans or "\\boxed" in ans:
        return None
    if len(ans) >= 1000:
        return None
    return ans


# --- backend ----------------------------------------------------------------------

class OfficialJudge:
    """OpenAI-compatible judge backend (official: GPT-4.1, temp 0.6)."""

    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY") -> None:
        from openai import OpenAI

        self.model = model
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    def judge(self, question: str, gold: str, extracted: str, ice_set: str) -> bool:
        prompt = build_judge_prompt(question, gold, extracted, ice_set)
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.6,
        )
        text = (resp.choices[0].message.content or "").strip()
        verdict = text.split("Judgement:")[-1].strip() if "Judgement:" in text else text
        if "1" in verdict:
            return True
        if "0" in verdict:
            return False
        logger.warning("official judge: unparseable verdict %r -> 0", text[:80])
        return False


def get_judge() -> OfficialJudge | None:
    """The configured judge backend, or None (rules-fallback mode)."""
    base_url = os.environ.get("OFFICIAL_JUDGE_BASE_URL")
    model = os.environ.get("OFFICIAL_JUDGE_MODEL")
    if not base_url or not model:
        return None
    return OfficialJudge(
        base_url, model, os.environ.get("OFFICIAL_JUDGE_API_KEY", "EMPTY")
    )


__all__ = [
    "BENCHMARK_ICE_SET",
    "ICE_SETS",
    "OfficialJudge",
    "build_judge_prompt",
    "get_judge",
    "judge_input",
    "official_boxed_extract",
]
