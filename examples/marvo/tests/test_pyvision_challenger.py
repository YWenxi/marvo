"""Tests for the pyvision CHALLENGER variant (tool_pyvision_free, 2026-08-26).

The variant re-points the solver's validated pyvision wire at MCQ authoring:
same <code>/<interpreter>/image_clue conventions and guard chain, but the
finalize contract is the fenced ```json MCQ block and premature (no-crop)
commits are steered — even with zero code turns (authoring without inspection
is the degenerate behavior the regime exists to prevent).

The prompt literals are NEW compositions (not reference-verbatim like the
solver's), so they are pinned here by sha256 against accidental edits.
"""

from __future__ import annotations

import hashlib

import pytest
from PIL import Image

from examples.marvo.agents.mcq_challenger import McqChallengerAgent
from examples.marvo.models import get_model
from examples.marvo.models.base import (
    PROMPT_CHALLENGER_PYVISION_FINALIZE_NUDGE,
    PROMPT_CHALLENGER_PYVISION_GROUNDING_HINT,
    PROMPT_CHALLENGER_USER_PYVISION,
)
from examples.marvo.tools import ToolContext
from examples.marvo.tools.pyvision_code import (
    EXECUTE,
    STEER,
    STOP,
    PyvisionSession,
    nocrop_steer_challenger_text,
)


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


@pytest.fixture(scope="module")
def model():
    return get_model("qwen3_vl")


@pytest.fixture(scope="module")
def agent(model):
    return McqChallengerAgent(model, variant="tool_pyvision_free", max_turns=5)


# --- prompt pins ---------------------------------------------------------------

def test_challenger_pyvision_prompts_pinned(model):
    assert _sha(model.prompt(PROMPT_CHALLENGER_USER_PYVISION)) == "f334229d2f46f57b"
    assert _sha(model.prompt(PROMPT_CHALLENGER_PYVISION_GROUNDING_HINT)) == "53c52cc8dae9d07c"
    assert _sha(model.prompt(PROMPT_CHALLENGER_PYVISION_FINALIZE_NUDGE)) == "335aea660ce8406c"
    assert _sha(nocrop_steer_challenger_text(1280, 960)) == "92eecb07ac377a83"


def test_challenger_pyvision_wire_elements(model):
    template = model.prompt(PROMPT_CHALLENGER_USER_PYVISION)
    filled = template.format(width="1280", height="960")
    # vistool wire conventions carried over from the solver regime
    assert "image_clue_i" in filled
    assert "<code>" in filled and "```python" in filled
    assert "<interpreter>output_str</interpreter>" in filled
    assert "Image Width: 1280; Image Height: 960" in filled
    assert "plt.show()" in filled
    # the MCQ-authoring contract, NOT the solver's boxed answer
    assert '"question"' in filled and '"options"' in filled and '"answer"' in filled
    assert "```json" in filled
    assert "\\boxed" not in filled
    assert "<answer>" not in filled
    # grounding hint: the grid workflow WITHOUT the answer-centric final
    # paragraph (there is no "object asked about" when authoring)
    hint = model.prompt(PROMPT_CHALLENGER_PYVISION_GROUNDING_HINT)
    assert "plt.grid(color='red'" in hint
    assert "object asked about" not in hint
    # finalize nudge re-asks for the JSON block
    nudge = model.prompt(PROMPT_CHALLENGER_PYVISION_FINALIZE_NUDGE)
    assert "```json" in nudge and '"answer"' in nudge


# --- variant wiring --------------------------------------------------------------

def test_variant_registration(model):
    with pytest.raises(ValueError, match="unknown challenger variant"):
        McqChallengerAgent(model, variant="tool_pyvison_free")  # typo must fail


def test_variant_tools_and_message_shape(agent):
    assert [t.name for t in agent.tools] == ["pyvision_code"]
    msgs = agent.build_messages(image_size=(1280, 960))
    # single user message, NO system; image placeholder wrapped in image_clue_0
    assert len(msgs) == 1
    assert msgs[0]["role"] == "user"
    assert msgs[0]["content"].startswith("<image_clue_0><image></image_clue_0>\n\n")
    assert "Image Width: 1280; Image Height: 960" in msgs[0]["content"]


def test_build_messages_requires_image_size(agent):
    with pytest.raises(ValueError, match="image_size"):
        agent.build_messages()


class _FakeSample:
    def __init__(self):
        self.metadata = {}


def test_hooks_pyvision_overrides(agent):
    hooks = agent._hooks(_FakeSample())
    assert hooks.max_turns == 2 * agent.tools[0].max_code_turns + 4
    assert hooks.intercept is not None
    assert hooks.intercept_commit is not None
    assert hooks.reminder(0) == "" and hooks.reminder(99) == ""
    assert hooks.on_budget_exhausted is None  # reward prices uncommitted episodes


# --- session commit guard --------------------------------------------------------

def _img() -> Image.Image:
    return Image.new("RGB", (64, 48), "white")


def test_check_commit_challenger_fires_with_zero_code_turns():
    s = PyvisionSession(_img())
    # The solver's check_no_code would NOT fire here (code_execs == 0); the
    # challenger's must — authoring without any inspection is degenerate.
    assert s.check_no_code() is None
    steer = s.check_commit_challenger()
    assert steer is not None
    assert "authoring the question" in steer
    assert "64x48" in steer
    # one-shot: the next commit stands (deadlock-safe)
    assert s.check_commit_challenger() is None
    s.close()


def test_check_commit_challenger_quiet_after_crop():
    s = PyvisionSession(_img())
    decision, _ = s.check("crop = image_clue_0.crop((0, 0, 10, 10))\nprint(crop.size)")
    assert decision == EXECUTE
    assert s.check_commit_challenger() is None
    s.close()


def test_intercept_and_commit_closures(agent):
    hooks = agent._hooks(_FakeSample())
    ctx = ToolContext(model=agent.model, image=_img(), episode_key="t1")
    try:
        # commit guard through the hook closure
        steer = hooks.intercept_commit("```json\n{...}\n```", ctx)
        assert steer is not None and "authoring the question" in steer
        assert hooks.intercept_commit("```json\n{...}\n```", ctx) is None
        # loop guards through the intercept closure: dup -> steer -> stop
        tool = agent.tools[0]
        code = "print(1)"
        calls = [(tool, {"code": code})]
        assert hooks.intercept("", calls, ctx)[0] == EXECUTE
        assert hooks.intercept("", calls, ctx)[0] == STEER
        assert hooks.intercept("", calls, ctx)[0] == STOP
    finally:
        for t in agent.tools:
            t.close(ctx)


# --- collection content builder ---------------------------------------------------

def test_build_challenger_pyvision_content():
    from examples.marvo.data.collect import _build_challenger_pyvision_content

    parts = _build_challenger_pyvision_content(
        "<image_clue_0><image></image_clue_0>\n\nPROMPT BODY", "data:image/png;base64,XX",
    )
    assert [p["type"] for p in parts] == ["text", "image_url", "text"]
    assert parts[0]["text"] == "<image_clue_0>"
    assert parts[1]["image_url"]["url"] == "data:image/png;base64,XX"
    assert parts[2]["text"] == "</image_clue_0>\n\nPROMPT BODY"


# --- strict-reference mode -------------------------------------------------------


@pytest.fixture(scope="module")
def strict_agent(model):
    return McqChallengerAgent(
        model, variant="tool_pyvision_free", max_turns=5,
        strict_reference=True, pyvision_max_code_turns=15,
    )


def test_strict_build_messages_no_grounding_hint(strict_agent, model):
    msgs = strict_agent.build_messages(image_size=(1280, 960))
    assert len(msgs) == 1 and msgs[0]["role"] == "user"
    body = msgs[0]["content"]
    # the verbatim template is there ...
    assert "Image Width: 1280; Image Height: 960" in body
    # ... but NOT the grid-display scaffold
    assert "When you need to look closely at something" not in body
    shimmed = McqChallengerAgent(model, variant="tool_pyvision_free", max_turns=5)
    assert "When you need to look closely at something" in (
        shimmed.build_messages(image_size=(1280, 960))[0]["content"]
    )


def test_strict_tool_carries_flag_and_budget(strict_agent):
    tool = strict_agent.tools[0]
    assert tool.strict_reference is True
    assert tool.max_code_turns == 15


def test_strict_hooks_no_commit_guard(strict_agent):
    hooks = strict_agent._hooks(_FakeSample())
    assert hooks.intercept is not None        # budget cap still enforced
    assert hooks.intercept_commit is None     # premature commits stand
    assert hooks.max_turns == 2 * 15 + 4


def test_strict_intercept_never_steers(strict_agent):
    hooks = strict_agent._hooks(_FakeSample())
    ctx = ToolContext(model=strict_agent.model, image=_img(), episode_key="t-strict")
    try:
        tool = strict_agent.tools[0]
        code = "print(1)"
        calls = [(tool, {"code": code})]
        # duplicate code re-executes (no steer) until the budget caps it
        for _ in range(15):
            assert hooks.intercept("", calls, ctx)[0] == EXECUTE
        assert hooks.intercept("", calls, ctx)[0] == STOP
    finally:
        for t in strict_agent.tools:
            t.close(ctx)
