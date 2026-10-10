"""Pin the code_interpreter-regime prompt literals against drift.

Unlike the zoom prompts these have no v1 source to compare against (v1 has no
code tool), so the long system prompts are pinned by SHA-256 (byte-exact
drift guard without a third copy of the text) and the short literals are
pinned byte-for-byte. If a prompt changes ON PURPOSE, update the hash in the
same commit — that's the review signal the repo's verbatim-prompt rule wants.

Also covers the code-mode wiring surface: challenger ``tool_code_free``
messages, solver ``mode="code"`` rows, agent default tools, SolverClient mode
validation, reward mode selection, and the code YAML config.
"""

from __future__ import annotations

import hashlib

import pytest

from examples.marvo import client as v2_client
from examples.marvo import mcq as v2_mcq
from examples.marvo.agents import get_agent
from examples.marvo.config import load_config
from examples.marvo.data import solver_rows as v2_rows
from examples.marvo.models import QWEN2_5_VL, QWEN3_VL
from examples.marvo.models.base import (
    PROMPT_CHALLENGER_CODE_FINALIZE_NUDGE,
    PROMPT_CHALLENGER_CODE_SYSTEM,
    PROMPT_CHALLENGER_CODE_USER,
    PROMPT_SOLVER_SYSTEM_CODE,
)

FAMILIES = [("qwen3_vl", QWEN3_VL), ("qwen2_5_vl", QWEN2_5_VL)]

# sha256 of each long prompt literal; recompute with:
#   python3 -c "import hashlib; from examples.marvo.models import QWEN3_VL; \
#       print(hashlib.sha256(QWEN3_VL.prompt('solver_system_code').encode()).hexdigest())"
_PROMPT_HASHES = {
    ("qwen3_vl", PROMPT_SOLVER_SYSTEM_CODE): "83d1a1b0d42ea8653b64d569b300c1c1d22f5ba63547d5e566b003ad40c4b44e",
    ("qwen3_vl", PROMPT_CHALLENGER_CODE_SYSTEM): "7fa9e6bdf882d757a76858b6464d3df4c0fab920b1217a3f53088f3ea104192b",
    ("qwen3_vl", PROMPT_CHALLENGER_CODE_USER): "2e541ae9bbed60b04eebfec26a28576f39ae1d0d899b093056ac96d7945c9c6f",
    ("qwen2_5_vl", PROMPT_SOLVER_SYSTEM_CODE): "c8ba483c7d16be6805c7e898ad4d2f60950a50261f9be664680658cdd334936a",
    ("qwen2_5_vl", PROMPT_CHALLENGER_CODE_SYSTEM): "d7d5fea833f5e1ec8fb08e0878feabbabc30868b0f50065bb154f685dd9d808d",
    ("qwen2_5_vl", PROMPT_CHALLENGER_CODE_USER): "2e541ae9bbed60b04eebfec26a28576f39ae1d0d899b093056ac96d7945c9c6f",
    ("qwen2_5_vl", PROMPT_CHALLENGER_CODE_FINALIZE_NUDGE): "c8222d93411587f3f134efa37a0e47ed3e7410c21072130f80064e4a5d675d05",
}


@pytest.mark.parametrize("name,model", FAMILIES, ids=[f[0] for f in FAMILIES])
def test_code_prompt_hashes(name, model):
    for key in (PROMPT_SOLVER_SYSTEM_CODE, PROMPT_CHALLENGER_CODE_SYSTEM,
                PROMPT_CHALLENGER_CODE_USER):
        digest = hashlib.sha256(model.prompt(key).encode()).hexdigest()
        assert digest == _PROMPT_HASHES[(name, key)], (
            f"{name}:{key} drifted; if deliberate, update _PROMPT_HASHES"
        )
    if name == "qwen2_5_vl":
        digest = hashlib.sha256(
            model.prompt(PROMPT_CHALLENGER_CODE_FINALIZE_NUDGE).encode()
        ).hexdigest()
        assert digest == _PROMPT_HASHES[(name, PROMPT_CHALLENGER_CODE_FINALIZE_NUDGE)]
    else:
        # Qwen3-VL commits unprompted: no code nudge (mirrors the zoom regime).
        assert PROMPT_CHALLENGER_CODE_FINALIZE_NUDGE not in model.prompts


def test_short_literals():
    assert v2_mcq.CODE_USER_REMINDER == (
        "Continue the workflow: think first, then either call code_interpreter again to inspect "
        "the image further, or, only if you have already gathered enough detail, "
        "finalize by emitting the MCQ as a fenced ```json ... ``` block."
    )
    assert v2_client.USER_PROMPT_CODE == (
        "\nThink first, call **code_interpreter** if needed, then answer. "
        "Format strictly as:  <think>...</think>  <tool_call>...</tool_call> (if tools needed)  <answer>...</answer> "
    )


@pytest.mark.parametrize("name,model", FAMILIES, ids=[f[0] for f in FAMILIES])
def test_code_tool_spec_shape(name, model):
    spec = model.tool_spec("code_interpreter")
    assert '"name":"code_interpreter"' in spec.replace(" ", "") or \
           '"name": "code_interpreter"' in spec
    # Family convention: qwen3 uses "arguments", qwen2.5 uses "parameters".
    if name == "qwen3_vl":
        assert '"arguments"' in spec
    else:
        assert '"parameters"' in spec


@pytest.mark.parametrize("model", [QWEN3_VL, QWEN2_5_VL], ids=["qwen3_vl", "qwen2_5_vl"])
def test_challenger_code_build_messages(model):
    agent = get_agent("mcq_challenger", model, variant="tool_code_free", max_turns=5)
    msgs = agent.build_messages()
    assert msgs[0]["role"] == "system"
    assert msgs[0]["content"] == model.prompt(PROMPT_CHALLENGER_CODE_SYSTEM)
    assert msgs[1]["content"] == "<image>\n" + model.prompt(PROMPT_CHALLENGER_CODE_USER)
    # Code variants need no proposals and default to the code tool.
    assert agent.needs_proposals is False
    assert agent.subsample_proposals is False
    assert [t.name for t in agent.tools] == ["code_interpreter"]


@pytest.mark.parametrize("model", [QWEN3_VL, QWEN2_5_VL], ids=["qwen3_vl", "qwen2_5_vl"])
def test_solver_code_row(model):
    row = v2_rows.build_solver_row(
        "data:image/png;base64,AA",
        "What is shown?\n(A) x\n(B) y\n(C) z\n(D) w",
        "b", 0.5, mode="code", model=model,
    )
    assert row["messages"][0]["content"] == model.prompt(PROMPT_SOLVER_SYSTEM_CODE)
    assert row["messages"][1]["content"].endswith(v2_client.USER_PROMPT_CODE)
    assert row["metadata"]["mode"] == "code"


@pytest.mark.parametrize("model", [QWEN3_VL, QWEN2_5_VL], ids=["qwen3_vl", "qwen2_5_vl"])
def test_mixed_rows_code_primary(model):
    rows = v2_rows.build_mixed_rows(
        "u", "t", "A", 0.5, direct_ratio=0.5, model=model, primary_mode="code",
    )
    assert [r["metadata"]["mode"] for r in rows] == ["code", "direct"]


def test_solver_agent_default_tools_by_mode():
    from slime.utils.types import Sample

    agent = get_agent("mcq_solver", QWEN3_VL, max_turns=8)
    s_tool = Sample(); s_tool.metadata = {"mode": "tool"}
    s_code = Sample(); s_code.metadata = {"mode": "code"}
    assert [t.name for t in agent._hooks(s_tool).tools] == ["image_zoom_in_tool"]
    assert [t.name for t in agent._hooks(s_code).tools] == ["code_interpreter"]
    # Explicit tools override applies to every mode.
    agent2 = get_agent("mcq_solver", QWEN3_VL, max_turns=8, tools=["code_interpreter"])
    assert [t.name for t in agent2._hooks(s_tool).tools] == ["code_interpreter"]


def test_solver_client_mode_validation():
    from examples.marvo.client import SolverClient
    with pytest.raises(ValueError, match="tool.*direct.*code"):
        SolverClient(api_url="http://127.0.0.1:1/v1", mode="bogus")


def test_reward_modes_to_run():
    from examples.marvo.config import PluginSpec, WorkerConfig
    from examples.marvo.rewards import get_reward

    reward = get_reward("solver_scored", reward_type="acc_sqrt_margin")

    class _Ctx:
        pass

    ctx = _Ctx()
    ctx.worker = WorkerConfig(
        model="qwen3_vl", agent=PluginSpec("mcq_challenger"),
        reward=PluginSpec("solver_scored"),
        reward_solver_mode="both", reward_solver_primary_mode="code",
    )
    # Margin types: primary tool-loop mode + direct.
    assert reward._modes_to_run(ctx) == ["code", "direct"]
    ctx.worker.reward_solver_primary_mode = "tool"
    assert reward._modes_to_run(ctx) == ["tool", "direct"]
    # Single-value reward with mode "code".
    reward_acc = get_reward("solver_scored", reward_type="acc")
    ctx.worker.reward_solver_mode = "code"
    assert reward_acc._modes_to_run(ctx) == ["code"]


def test_code_yaml_loads():
    cfg = load_config("examples/marvo/configs/code/rzero_code_qwen3_4b.yaml")
    assert cfg.challenger.agent.params["variant"] == "tool_code_free"
    assert cfg.challenger.reward_solver_primary_mode == "code"
    assert cfg.solver.train_mode == "code_both"
    assert cfg.eval.modes == "all"


def test_train_mode_validation(tmp_path):
    p = tmp_path / "m.yaml"
    p.write_text("run: {ckpt_root: /tmp/x}\nsolver: {train_mode: code}\n")
    assert load_config(p).solver.train_mode == "code"
    p.write_text("run: {ckpt_root: /tmp/x}\nsolver: {train_mode: bogus}\n")
    with pytest.raises(ValueError, match="train_mode"):
        load_config(p)
    p.write_text("run: {ckpt_root: /tmp/x}\nchallenger: {reward_solver_primary_mode: bogus}\n")
    with pytest.raises(ValueError, match="reward_solver_primary_mode"):
        load_config(p)
