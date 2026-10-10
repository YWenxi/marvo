"""Pin every v2 prompt literal byte-for-byte against the v1 sources.

v2 is self-contained (its literals are complete copies), so these tests are
the drift guard: if anyone edits a v1 reference OR a v2 copy, the mismatch
fails here. Covers the model-plugin prompts/tool specs, the shared MCQ
literals, the client prompt suffixes, and — end-to-end — the exact
``build_messages`` output of every challenger variant x both models and the
solver training rows.
"""

from __future__ import annotations

import pytest

# v1 references (test-only imports; v2 runtime never imports these).
from examples.visual_rzero.eval.utils import multiple_choice as v1_mc
from examples.visual_rzero.exps import vlm_family as v1_fam
from examples.visual_rzero.exps.challenger_explore import challenger as v1_chal
from examples.visual_rzero.exps.challenger_rl import challenger as v1_rl_chal
from examples.visual_rzero.exps.challenger_rl import solver_client as v1_sc
from examples.visual_rzero.exps.rzero import solver_data_prep as v1_rows

# v2 modules under test.
from examples.marvo import client as v2_client
from examples.marvo import mcq as v2_mcq
from examples.marvo.agents import get_agent
from examples.marvo.data import solver_rows as v2_rows
from examples.marvo.models import QWEN2_5_VL, QWEN3_VL
from examples.marvo.models.base import (
    PROMPT_CHALLENGER_PROPOSAL_HINT_HEADER,
    PROMPT_CHALLENGER_ZOOM_FREE_SYSTEM,
    PROMPT_CHALLENGER_ZOOM_FREE_USER,
    PROMPT_CHALLENGER_ZOOM_SYSTEM,
    PROMPT_SOLVER_SYSTEM_TOOL,
)

FAMILIES = [("qwen3_vl", QWEN3_VL, v1_fam.QWEN3_VL), ("qwen2_5_vl", QWEN2_5_VL, v1_fam.QWEN2_5_VL)]


@pytest.mark.parametrize("name,v2,v1", FAMILIES, ids=[f[0] for f in FAMILIES])
def test_solver_system_tool_prompt(name, v2, v1):
    assert v2.prompt(PROMPT_SOLVER_SYSTEM_TOOL) == v1.solver_system_tool


@pytest.mark.parametrize("name,v2,v1", FAMILIES, ids=[f[0] for f in FAMILIES])
def test_challenger_prompts(name, v2, v1):
    assert v2.prompt(PROMPT_CHALLENGER_ZOOM_SYSTEM) == v1.challenger_zoom_system_prompt
    assert v2.prompt(PROMPT_CHALLENGER_ZOOM_FREE_SYSTEM) == v1.challenger_zoom_free_system_prompt
    assert v2.prompt(PROMPT_CHALLENGER_ZOOM_FREE_USER) == v1.challenger_zoom_free_user_text
    assert v2.prompt(PROMPT_CHALLENGER_PROPOSAL_HINT_HEADER) == v1.challenger_proposal_hint_header


@pytest.mark.parametrize("name,v2,v1", FAMILIES, ids=[f[0] for f in FAMILIES])
def test_tool_spec_and_nudge(name, v2, v1):
    assert v2.tool_spec("image_zoom_in_tool") == v1.zoom_in_tool_spec
    assert v2.challenger_finalize_nudge == v1.challenger_finalize_nudge


def test_mcq_literals():
    assert v2_mcq.MCQ_TASK_INSTRUCTION == v1_chal._MCQ_TASK_INSTRUCTION
    assert v2_mcq.MCQ_SCHEMA_INSTRUCTIONS == v1_chal._MCQ_SCHEMA_INSTRUCTIONS
    assert v2_mcq.ZOOM_IN_MCQ_SCHEMA_HINT == v1_chal._ZOOM_IN_MCQ_SCHEMA_HINT
    assert v2_mcq.ZOOM_IN_USER_REMINDER == v1_chal._ZOOM_IN_USER_REMINDER


def test_client_constants():
    assert v2_client.USER_PROMPT_TOOL == v1_sc.USER_PROMPT_TOOL
    assert v2_client.USER_PROMPT_DIRECT == v1_sc.USER_PROMPT_DIRECT
    assert v2_client.INSTRUCTION_PROMPT_SYSTEM_DIRECT == v1_sc.INSTRUCTION_PROMPT_SYSTEM_DIRECT
    assert v2_client.DIRECT_ANSWER_TAIL == v1_sc.DIRECT_ANSWER_TAIL


def test_extract_mc_letter_parity():
    cases = [
        "The answer is B.",
        "<answer>(C)</answer>",
        "A",
        "final answer: D",
        "\\boxed{A}",
        "I think A is correct",
        "none of the above",
        "",
        "The answer is (C) A white neon sign",
    ]
    for text in cases:
        assert v2_mcq.extract_mc_letter(text) == v1_mc.extract_mc_letter(text), text


VARIANTS = ["naive", "tool_zoom_in", "tool_zoom_in_sample", "tool_zoom_in_free"]
PROPOSALS = [(10, 20, 100, 200), (300, 400, 500, 600)]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("model", [QWEN3_VL, QWEN2_5_VL], ids=["qwen3_vl", "qwen2_5_vl"])
def test_challenger_build_messages_parity(variant, model):
    """v2 agent.build_messages == v1 challenger.build_messages for the full matrix."""
    v1 = v1_rl_chal.get_challenger(variant, family=model.name)
    v2 = get_agent("mcq_challenger", model, variant=variant, max_turns=5)
    for proposals in (None, [], PROPOSALS):
        assert v2.build_messages(proposals=proposals) == v1.build_messages(proposals=proposals), (
            variant, model.name, proposals
        )


@pytest.mark.parametrize("model", [QWEN3_VL, QWEN2_5_VL], ids=["qwen3_vl", "qwen2_5_vl"])
def test_solver_row_parity(model):
    mcq_text = "What is shown?\n(A) x\n(B) y\n(C) z\n(D) w Answer with the option's letter from the given choices directly."
    for mode in ("tool", "direct"):
        v1 = v1_rows.build_solver_row(
            "data:image/png;base64,AA", mcq_text, "b", 0.5,
            uncertainty=0.6, margin=0.4, mode=mode, family=model.name,
        )
        v2 = v2_rows.build_solver_row(
            "data:image/png;base64,AA", mcq_text, "b", 0.5,
            uncertainty=0.6, margin=0.4, mode=mode, model=model,
        )
        assert v2["messages"] == v1["messages"]
        assert v2["images"] == v1["images"]
        assert v2["category"] == v1["category"]
        # metadata: v2 renames solver_family -> solver_model; everything else identical.
        m1 = {k: v for k, v in v1["metadata"].items() if k != "solver_family"}
        m2 = {k: v for k, v in v2["metadata"].items() if k != "solver_model"}
        assert m2 == m1
        assert v2["metadata"]["solver_model"] == v1["metadata"]["solver_family"]


@pytest.mark.parametrize("model", [QWEN3_VL, QWEN2_5_VL], ids=["qwen3_vl", "qwen2_5_vl"])
def test_mixed_rows_parity(model):
    v1 = v1_rows.build_mixed_rows("u", "t", "A", 0.5, direct_ratio=0.5, family=model.name)
    v2 = v2_rows.build_mixed_rows("u", "t", "A", 0.5, direct_ratio=0.5, model=model)
    assert [r["messages"] for r in v2] == [r["messages"] for r in v1]
