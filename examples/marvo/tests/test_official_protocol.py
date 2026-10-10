"""Official-protocol (released PyVision-RL-Eval) fidelity tests.

Pins the wire format against references/PyVision-RL-Eval verbatim:
vis_inference_demo_gpt.py (feedback assembly, code extraction, length retry,
image cap) and cal_score/answer_verify.py (judge prompt, anti-hack rules).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json

import pytest
from PIL import Image

from examples.marvo.tools.pyvision_code import (
    PyvisionSession,
    extract_code_block_official,
)
from examples.marvo.eval.judge import (
    build_judge_prompt,
    get_judge,
    judge_input,
    official_boxed_extract,
)


def _img(w: int = 8, h: int = 8) -> Image.Image:
    return Image.new("RGB", (w, h), (128, 64, 32))


def _png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# --- code extraction: LAST ```python block of the whole response -----------------

def test_official_extracts_last_python_block():
    text = 'reasoning\n```python\nprint(1)\n```\nmore\n<code>\n```python\nprint(2)\n```'
    assert extract_code_block_official(text) == "print(2)"


def test_official_extract_no_code_tag():
    assert extract_code_block_official("just prose ```python\nprint(1)\n```") is None


def test_official_extract_fallback_without_python_fence():
    assert extract_code_block_official("<code>\nprint(3)\n") == "print(3)"


# --- feedback wire format (vis_inference_demo_gpt.py:540-575) ---------------------

def test_official_feedback_error():
    s = PyvisionSession(_img(), official_reference=True)
    parts = s.render_feedback("", [], "Error: boom")
    assert parts == [("text", "<tool_response>\n<interpreter>Error: boom</interpreter>\n\n</tool_response>")]
    s.close()


def test_official_feedback_text_only():
    s = PyvisionSession(_img(), official_reference=True)
    parts = s.render_feedback("hello", [], None)
    assert parts == [("text", "<tool_response>\n<interpreter>\nText Result:\nhello\n</interpreter>\n\n</tool_response>")]
    s.close()


def test_official_feedback_empty_text_renders_none():
    s = PyvisionSession(_img(), official_reference=True)
    parts = s.render_feedback("", [], None)
    assert parts == [("text", "<tool_response>\n<interpreter>\nText Result:\nNone\n</interpreter>\n\n</tool_response>")]
    s.close()


def test_official_feedback_figures_omit_empty_text_section():
    s = PyvisionSession(_img(), official_reference=True)
    fig = _img()
    s._last_fig_b64s = [_png_b64(fig)]
    parts = s.render_feedback("", [fig], None)
    assert parts[0] == ("text", "<tool_response>\n<interpreter>\nImage Result:\n")
    assert parts[1] == ("text", "<image_clue_1>")
    assert parts[-1] == ("text", "</interpreter>\n\n</tool_response>")
    assert s.image_clue_idx == 2
    s.close()


def test_official_feedback_text_and_figures():
    s = PyvisionSession(_img(), official_reference=True)
    fig = _img()
    s._last_fig_b64s = [_png_b64(fig)]
    parts = s.render_feedback("3.14", [fig], None)
    assert parts[0] == ("text", "<tool_response>\n<interpreter>\nText Result:\n3.14\nImage Result:\n")
    s.close()


def test_official_feedback_truncates_400():
    s = PyvisionSession(_img(), official_reference=True)
    parts = s.render_feedback("x" * 1000, [], None)
    text = parts[0][1]
    assert "..." in text and len("x" * 1000) > 400
    assert "x" * 200 + "..." + "x" * 200 in text
    s.close()


def test_official_mode_no_code_turn_budget_and_image_cap():
    s = PyvisionSession(_img(), official_reference=True)
    # no budget stop in official mode (image cap is the caller's job)
    for _ in range(60):
        decision, _ = s.check("print(1)")
        assert decision == "execute"
    assert not s.over_image_cap()
    s.image_clue_idx = 49
    assert s.over_image_cap()  # 49 >= 50 - 1: official abort condition
    s.close()


# --- sandbox policy ----------------------------------------------------------------

def test_permissive_sandbox_allows_nonallowlisted_import():
    from examples.marvo.tools.sandbox import EpisodeSandbox

    sb = EpisodeSandbox(_img(), permissive_imports=True, official_errors=True)
    try:
        r = sb.run("import os\nprint('permissive-ok')")  # os not on the allowlist
        assert r["error"] is None and "permissive-ok" in r["stdout"]
        r = sb.run("import os\nos.system('echo hi')")  # still blocked (official regex)
        assert r["error"] is not None and r["error"].startswith("Error: Forbidden")
        assert "Traceback" not in r["error"]  # official errors carry no traceback
    finally:
        sb.close()


def test_default_sandbox_still_blocks():
    from examples.marvo.tools.sandbox import EpisodeSandbox

    sb = EpisodeSandbox(_img())
    try:
        r = sb.run("import os\nprint('nope')")
        assert r["error"] is not None and "not allowed" in r["error"]
    finally:
        sb.close()


# --- judge --------------------------------------------------------------------------

def test_official_boxed_extract_balanced():
    assert official_boxed_extract(r"the answer is \boxed{\frac{1}{2}} done") == ["\\frac{1}{2}"]
    assert official_boxed_extract(r"\boxed{A} then \boxed{B}") == ["A", "B"]
    assert official_boxed_extract("no boxes") == []
    assert official_boxed_extract(r"\boxed{unclosed") == []


def test_judge_input_anti_hack():
    assert judge_input(r"so \boxed{72}") == "72"
    assert judge_input("no boxed at all") is None
    assert judge_input(r"\boxed{" + "x" * 1000 + "}") is None       # >= 1000 chars
    assert judge_input(r"\boxed{<answer>hack</answer>}") is None    # marker injection
    assert judge_input(r"\boxed{}") is None


def test_judge_prompt_shape():
    p = build_judge_prompt("q?", "42", "42", "math")
    assert p.startswith("\nBelow are two answers to a question")
    assert "[Standard Answer]: 8.125\n[Model_answer]: 8.12\nJudgement: 1" in p  # ICE math
    assert p.rstrip().endswith("[Question]: q?\n[Standard Answer]: 42\n[Model_answer] : 42\nJudgement:")


def test_get_judge_defaults_to_none(monkeypatch):
    monkeypatch.delenv("OFFICIAL_JUDGE_BASE_URL", raising=False)
    monkeypatch.delenv("OFFICIAL_JUDGE_MODEL", raising=False)
    assert get_judge() is None


def test_llm_judge_scorer_rules_fallback():
    from examples.marvo.eval.scoring import score_prediction

    pred = {
        "question_id": "q", "sample_idx": 0, "gold": "72", "kind": "open",
        "scorer": "llm_judge", "meta": {"rule_scorer": "mathvista_free",
                                        "answer_type": "integer", "precision": ""},
        "response": "reasoning... \\boxed{72}", "answer_span": "\\boxed{72}",
        "status": "success",
    }
    out = score_prediction(pred, "q?")  # no judge configured
    assert out["correct"] == 1.0
    out = score_prediction({**pred, "response": "\\boxed{71}",
                                  "answer_span": "\\boxed{71}"}, "q?")
    assert out["correct"] == 0.0


def test_llm_judge_scorer_prejudged_cache():
    from examples.marvo.eval.scoring import score_prediction

    pred = {
        "question_id": "q", "sample_idx": 0, "gold": "72", "kind": "open",
        "scorer": "llm_judge", "meta": {"rule_scorer": "mathvista_free"},
        "response": "\\boxed{seventy-two}", "answer_span": "\\boxed{seventy-two}",
        "status": "success", "_judge_verdict": 1.0, "_judge_extracted": "seventy-two",
    }
    out = score_prediction(pred, "q?")
    assert out["correct"] == 1.0 and out["extracted"] == "seventy-two"


# --- client episode loop: length retry + abort ---------------------------------------

class _FakeChoice:
    def __init__(self, text: str, finish_reason: str):
        self.message = type("M", (), {"content": text})()
        self.finish_reason = finish_reason


class _FakeCompletions:
    def __init__(self, script: list[tuple[str, str]]):
        self.calls = 0
        self.script = script

    async def create(self, **kwargs):
        text, fr = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return type("R", (), {"choices": [_FakeChoice(text, fr)]})()


class _FakeChat:
    def __init__(self, script):
        self.completions = _FakeCompletions(script)


class _FakeOpenAI:
    def __init__(self, script):
        self.chat = _FakeChat(script)

    async def close(self):
        pass


def _official_client(script) -> "object":
    from examples.marvo.client import SolverClient

    c = SolverClient(
        api_url="http://unused", mode="pyvision", model="qwen2_5_vl",
        model_name="fake", n_samples=1, temperature=0.6, max_tokens=16000,
        pyvision_official=True,
    )
    c._client = _FakeOpenAI(script)
    return c


def _data_url() -> str:
    return "data:image/png;base64," + _png_b64(_img())


def test_length_retry_exhaustion_aborts():
    c = _official_client([("ramble" * 100, "length")])
    res = asyncio.run(c.solve_many(_data_url(), "q?\nA. x\nB. y"))
    assert res[0].status == "abort"
    assert "length" in (res[0].error or "")
    assert c._client.chat.completions.calls == 5  # exactly the official 5 tries
    asyncio.run(c.aclose())


def test_length_retry_then_success():
    script = [("x" * 50, "length"), ("x" * 50, "length"),
              ("<answer>\\boxed{(B)}</answer>", "stop")]
    c = _official_client(script)
    res = asyncio.run(c.solve_many(_data_url(), "q?\nA. x\nB. y"))
    assert res[0].status == "success"
    assert c._client.chat.completions.calls == 3
    asyncio.run(c.aclose())


def test_official_implies_strict_no_hint():
    c = _official_client([("done <answer>\\boxed{(A)}</answer>", "stop")])
    assert c.pyvision_strict is True
    assert c.first_impression is False
    asyncio.run(c.aclose())


# --- runner: episode retry + denominator exclusion -----------------------------------

def test_runner_retries_and_excludes():
    from examples.marvo.eval.benchmarks import Benchmark
    from examples.marvo.eval.questions import EvalQuestion
    from examples.marvo.eval.runner import BenchJob, run_benchmark_async
    from examples.marvo.client import SolveResult

    qs = [
        EvalQuestion(qid="ok", prompt="q?\nA. x\nB. y", gold="A", kind="mcq",
                     scorer="mcq", image_bytes=_png_bytes()),
        EvalQuestion(qid="flaky", prompt="q?\nA. x\nB. y", gold="B", kind="mcq",
                     scorer="mcq", image_bytes=_png_bytes()),
        EvalQuestion(qid="doomed", prompt="q?\nA. x\nB. y", gold="A", kind="mcq",
                     scorer="mcq", image_bytes=_png_bytes()),
    ]

    # Drive the retry/exclusion logic through run_benchmark_async with a fake
    # client keyed on a marker in the question prompt.
    import examples.marvo.eval.runner as runner_mod

    calls = {"flaky": 0, "doomed": 0, "ok": 0}

    class C:
        def __init__(self, **kw):
            pass

        async def solve_many(self, data_url, prompt, n_samples=None):
            n = n_samples or 1
            # prompt carries the qid via a marker we add below
            if "MARKER:flaky" in prompt:
                calls["flaky"] += 1
                if calls["flaky"] < 3:
                    return [SolveResult(pred_letter=None, raw_answer="", status="abort")
                            for _ in range(n)]
                return [SolveResult(pred_letter="B", raw_answer="\\boxed{(B)}",
                                    status="success", response="<answer>\\boxed{(B)}</answer>")
                        for _ in range(n)]
            if "MARKER:doomed" in prompt:
                calls["doomed"] += 1
                return [SolveResult(pred_letter=None, raw_answer="", status="abort")
                        for _ in range(n)]
            return [SolveResult(pred_letter="A", raw_answer="\\boxed{(A)}",
                                status="success", response="<answer>\\boxed{(A)}</answer>")
                    for _ in range(n)]

        async def aclose(self):
            pass

    qs[1].prompt += "\nMARKER:flaky"
    qs[2].prompt += "\nMARKER:doomed"

    bench = Benchmark("fake", qs)
    job = BenchJob(
        solver_model="qwen2_5_vl", api_url="http://unused", benchmark=bench,
        out_dir="/tmp/rz2_test_official_runner", modes=["pyvision"],
        official_reference=True, max_episode_retries=40,
    )

    orig_client = runner_mod._client
    runner_mod._client = lambda job, mode, kind: C()
    try:
        agg = asyncio.run(run_benchmark_async(job))
    finally:
        runner_mod._client = orig_client

    o = agg["pyvision"]["overall"]
    assert o["num_questions"] == 2          # doomed excluded from the denominator
    assert o["accuracy"] == 1.0             # ok + flaky both right
    assert agg["pyvision"]["n_excluded_samples"] == 1
    assert agg["pyvision"]["protocol"] == "official_reference"
    assert calls["flaky"] == 3              # 2 aborts then success
    assert calls["doomed"] == 41            # 1 + 40 retries


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    _img().save(buf, format="PNG")
    return buf.getvalue()
