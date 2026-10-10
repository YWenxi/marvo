"""Wiring tests for the pyvision regime: agent hooks, reward branch, config.

No GPU / no server: pins how mcq_solver dispatches pyvision rows (tools,
intercept hook, reminder, turn budget, stop string is applied in generate),
how gold_answer extracts pyvision commits, and that the example config loads.
"""

from __future__ import annotations

import asyncio

import pytest
from PIL import Image

from examples.marvo.agents import get_agent
from examples.marvo.models import get_model
from examples.marvo.tools import ToolContext
from examples.marvo.tools.pyvision_code import PyvisionCodeTool

_MODEL = get_model("qwen3_vl")
_IMG = Image.new("RGB", (64, 48), (1, 2, 3))


def _sample(mode: str):
    from slime.utils.types import Sample

    s = Sample()
    s.metadata = {"mode": mode}
    return s


def _ctx() -> ToolContext:
    return ToolContext(model=_MODEL, image=_IMG, episode_key="ep-wire")


# --- agent hooks -------------------------------------------------------------------
def test_pyvision_hooks_wiring():
    agent = get_agent("mcq_solver", _MODEL, max_turns=8)
    hooks = agent._hooks(_sample("pyvision"))
    assert isinstance(hooks.tools[0], PyvisionCodeTool)
    assert hooks.reminder(0) == ""                       # reference: no reminder
    assert hooks.max_turns == 2 * 8 + 4                  # harness generation cap
    assert hooks.intercept is not None

    tool = hooks.tools[0]
    ctx = _ctx()
    try:
        code = "crop = image_clue_0.crop((1, 2, 30, 40))\nplt.imshow(crop)"
        calls = [(tool, {"code": code})]
        assert hooks.intercept("t", calls, ctx)[0] == "execute"
        # duplicate -> steer; second consecutive duplicate -> stop
        assert hooks.intercept("t", calls, ctx)[0] == "steer"
        assert hooks.intercept("t", calls, ctx)[0] == "stop"
    finally:
        tool.close(ctx)


def test_other_modes_have_no_intercept():
    agent = get_agent("mcq_solver", _MODEL, max_turns=8)
    code_hooks = agent._hooks(_sample("code"))
    assert code_hooks.intercept is None
    assert code_hooks.max_turns == 8
    assert code_hooks.reminder(0) != ""
    tool_hooks = agent._hooks(_sample("tool"))
    assert tool_hooks.intercept is None


# --- reward branch ------------------------------------------------------------------
def _gold_sample(final_raw: str, gold: str = "B", mode: str = "pyvision"):
    from slime.utils.types import Sample

    s = Sample()
    s.metadata = {
        "gold_label": gold,
        "final_answer_raw": final_raw,
        "mode": mode,
        "mcq_text": "What color?\n(A) red\n(B) green\n(C) blue\n(D) yellow",
    }
    s.response = ""
    return s


def test_gold_answer_pyvision_boxed_extraction():
    from examples.marvo.rewards.gold_answer import GoldAnswerReward

    r = GoldAnswerReward()
    run = lambda s: asyncio.run(r(None, s))
    # boxed letter variants
    assert run(_gold_sample("<answer>\n\\boxed{B}\n</answer>")) == 1.0
    assert run(_gold_sample("<answer>\n\\boxed{'B'}\n</answer>")) == 1.0
    assert run(_gold_sample("<answer>\n\\boxed{(B) green}\n</answer>")) == 1.0
    assert run(_gold_sample("<answer>\n\\boxed{A}\n</answer>")) == 0.0
    # boxed option CONTENT resolves via the question text
    assert run(_gold_sample("<answer>\n\\boxed{green}\n</answer>")) == 1.0
    # no commit -> format penalty
    assert run(_gold_sample("still thinking...")) == pytest.approx(-0.5)


def test_gold_answer_other_modes_unchanged():
    from examples.marvo.rewards.gold_answer import GoldAnswerReward

    r = GoldAnswerReward()
    # Strict extraction cannot resolve boxed option CONTENT (lowercase, no
    # standalone capital): format penalty in code mode, resolved in pyvision.
    s = _gold_sample("<answer>\n\\boxed{green}\n</answer>", mode="code")
    assert asyncio.run(r(None, s)) == pytest.approx(-0.5)
    s2 = _gold_sample("<answer>(B)</answer>", mode="code")
    assert asyncio.run(r(None, s2)) == 1.0


# --- config --------------------------------------------------------------------------
def test_example_pyvision_config_loads():
    from examples.marvo.config import load_config
    from examples.marvo.pipeline.eval_phase import _mode_list

    cfg = load_config(
        "examples/marvo/configs/pyvision/rzero_pyvision_qwen3_4b_smoke.yaml"
    )
    assert cfg.solver.train_mode == "pyvision_both"
    assert cfg.challenger.reward_solver_primary_mode == "pyvision"
    assert _mode_list(cfg.eval.modes) == ["pyvision", "direct"]
    assert cfg.solver.training.max_response_len == 8192
