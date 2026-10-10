"""Offline flow tests for SolverClient._solve_pyvision (mocked chat API).

The episode logic itself was validated live against sglang by the
experimental harness; these tests pin the training-integrated port's wiring:
message shapes, the guard -> steer -> force-commit flow, the first-impression
prior, and boxed extraction.
"""

from __future__ import annotations

import asyncio
import base64
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image

from examples.marvo.client import SolverClient

_IMG = Image.new("RGB", (320, 240), (30, 200, 30))
_MCQ = "What color is the square?\n(A) red\n(B) green\n(C) blue\n(D) yellow"


def _img_url() -> str:
    buf = BytesIO()
    _IMG.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class _FakeCompletions:
    """Scripted chat.completions: one response text per call, in order."""

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.requests: list[dict] = []

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        text = self._responses.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=text), finish_reason="stop",
        )])


def _client(responses: list[str], **kw) -> SolverClient:
    c = SolverClient(
        api_url="http://unused/v1", mode="pyvision", model="qwen3_vl",
        model_name="fake", **kw,
    )
    fake = _FakeCompletions(responses)
    c._client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    c._fake = fake
    return c


def _solve(c: SolverClient):
    return asyncio.run(c._solve_pyvision(_img_url(), _IMG, _MCQ))


def test_happy_path_code_then_commit():
    c = _client([
        "(B)",  # first impression
        "Let me crop. <code>\n```python\n"
        "crop = image_clue_0.crop((0, 0, 10, 10))\nprint(crop.size)\n```\n</code>",
        "The crop is green. <answer>\n\\boxed{B}\n</answer>",
    ])
    res = _solve(c)
    assert res.status == "success" and res.pred_letter == "B"
    msgs = res.trace
    assert msgs[0]["role"] == "user"  # single user prompt, no system message
    kinds = [p["type"] for p in msgs[0]["content"]]
    assert kinds == ["text", "image_url", "text", "text"]
    assert msgs[0]["content"][0]["text"] == "<image_clue_0>"
    # code turn: assistant keeps the stop string, then <interpreter> feedback
    assert msgs[1]["role"] == "assistant" and msgs[1]["content"].endswith("</code>\n")
    assert msgs[2]["role"] == "user"
    fb = msgs[2]["content"]
    assert fb[0]["text"].startswith("<interpreter>\nText Result:\n(10, 10)")
    # generation stopped at </code> on the code turn
    assert c._fake.requests[1]["stop"] == ["</code>", "<|im_end|>"]


def test_dup_loop_force_commits_with_prior():
    code_turn = "look <code>\n```python\nprint(image_clue_0.size)\n```\n</code>"
    c = _client([
        "(C)",          # first impression
        code_turn,      # executes
        code_turn,      # dup -> steer
        code_turn,      # 2nd consecutive dup -> stop -> force commit
        "Fine. <answer>\n\\boxed{(C)}\n</answer>",
    ])
    res = _solve(c)
    assert res.pred_letter == "C"
    texts = [m["content"] for m in res.trace if m["role"] == "user"]
    assert any("already executed" in t for t in texts if isinstance(t, str))
    # force-commit re-ask carries the first-impression prior
    assert any("first-impression answer was (C)" in t for t in texts if isinstance(t, str))
    # only ONE execution happened (steer/stop turns don't spend budget)
    execs = [m for m in res.trace if m["role"] == "user"
             and isinstance(m["content"], list)]
    assert len(execs) == 1 + 1  # first prompt + one interpreter feedback


def test_no_first_impression_when_disabled():
    c = _client(
        ["<answer>\n\\boxed{'D'}\n</answer>"],  # direct commit, no code
        first_impression=False,
    )
    res = _solve(c)
    assert res.pred_letter == "D"  # tolerant boxed extraction
    assert len(c._fake.requests) == 1  # no prior call


def test_budget_exhaustion_force_commits():
    # max_code_turns=1: the second code turn hits the budget guard (STOP) and
    # the episode ends in a force-commit re-ask.
    c = _client(
        ["(A)"]
        + ["crop <code>\n```python\ncrop = image_clue_0.crop((0, 0, 5, 5))\n```\n</code>"]
        + ["more <code>\n```python\ncrop2 = image_clue_0.crop((5, 5, 9, 9))\n```\n</code>"]
        + ["<answer>\n\\boxed{A}\n</answer>"],
        max_tool_turns=1,
    )
    res = _solve(c)
    assert res.pred_letter == "A"
    # prior + 2 loop generations + 1 force-commit
    assert len(c._fake.requests) == 4
    # the force-commit turn did NOT stop at </code> (it re-asks the question)
    assert c._fake.requests[-1]["stop"] == ["<|im_end|>"]


# --- strict-reference mode ---------------------------------------------------


def test_strict_prompt_has_no_grounding_hint():
    c = _client(
        ["<answer>\n\\boxed{'D'}\n</answer>"],
        pyvision_strict=True,
    )
    res = _solve(c)
    assert res.pred_letter == "D"
    prompt_texts = [p["text"] for p in res.trace[0]["content"] if p["type"] == "text"]
    joined = "".join(prompt_texts)
    assert "vistool" not in joined  # sanity: template body, not metadata
    assert "When you need to locate something" not in joined  # no scaffold
    assert "image resolution" in joined  # the verbatim template IS there


def test_strict_skips_first_impression_and_never_force_commits():
    code_turn = "look <code>\n```python\nprint(image_clue_0.size)\n```\n</code>"
    # max_tool_turns=1: second code turn hits the budget STOP. Strict: the
    # last generation stands (a code turn -> no_format), NO force-commit ask.
    c = _client([code_turn, code_turn], pyvision_strict=True, max_tool_turns=1)
    res = _solve(c)
    assert res.status == "no_format"
    # exactly 2 generations: no first-impression prior, no force-commit re-ask
    assert len(c._fake.requests) == 2
    texts = [m["content"] for m in res.trace if m["role"] == "user"]
    assert not any(isinstance(t, str) and "Stop — do NOT write" in t for t in texts)


def test_trunc_turns_force_commits_on_budget_under_strict():
    code_turn = "look <code>\n```python\nprint(image_clue_0.size)\n```\n</code>"
    # pyvision_trunc_turns=1 under the strict/official wire: the second code
    # turn hits the clamped budget, but instead of standing on a code turn
    # (strict) the episode FORCE-COMMITS — "answer with what you have".
    c = _client(
        [code_turn, code_turn, "green, clearly. <answer>\n\\boxed{B}\n</answer>"],
        pyvision_strict=True, pyvision_official=True,
        max_tool_turns=15, pyvision_trunc_turns=1,
    )
    res = _solve(c)
    assert res.status == "success" and res.pred_letter == "B"
    # 3 generations: 2 code attempts + the force-commit re-ask
    assert len(c._fake.requests) == 3
    texts = [m["content"] for m in res.trace if m["role"] == "user"]
    assert any(isinstance(t, str) and "Stop — do NOT write" in t for t in texts)


def test_strict_duplicate_code_reexecutes():
    code_turn = "look <code>\n```python\nprint(image_clue_0.size)\n```\n</code>"
    c = _client(
        [code_turn, code_turn, "done <answer>\n\\boxed{A}\n</answer>"],
        pyvision_strict=True,
    )
    res = _solve(c)
    assert res.pred_letter == "A"
    # no dup steer anywhere; both code turns really executed (2 feedbacks)
    texts = [m["content"] for m in res.trace if m["role"] == "user"]
    assert not any(isinstance(t, str) and "already executed" in t for t in texts)
    feedbacks = [m for m in res.trace if m["role"] == "user"
                 and isinstance(m["content"], list)
                 and m["content"][0].get("text", "").startswith("<interpreter>")]
    assert len(feedbacks) == 2


def test_shimmed_prompt_has_grounding_hint():
    c = _client(["<answer>\n\\boxed{'D'}\n</answer>"], first_impression=False)
    res = _solve(c)
    joined = "".join(p["text"] for p in res.trace[0]["content"] if p["type"] == "text")
    assert "When you need to locate something" in joined
