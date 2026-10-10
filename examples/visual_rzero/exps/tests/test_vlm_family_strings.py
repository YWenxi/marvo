"""Pin the per-family prompt strings in vlm_family byte-for-byte.

A previous multi-family refactor rebuilt these strings programmatically and
the reconstructed text drifted from the original token sequence, measurably
changing Qwen3-VL eval scores. These tests make that class of regression
impossible: every Qwen3-VL string in vlm_family must equal its original
source definition exactly, and the Qwen2.5-VL solver prompt must equal the
literal in the (untouched) qwen2.5 vstar eval script.

Run: PYTHONPATH=. pytest examples/visual_rzero/exps/tests/test_vlm_family_strings.py
"""

import re
from pathlib import Path

from examples.visual_rzero.exps import vlm_family as vf
from examples.visual_rzero.exps.challenger_explore import challenger as ce
from examples.visual_rzero.exps.challenger_rl import challenger as crl
from examples.visual_rzero.exps.challenger_rl import solver_client as sc

_REPO_ROOT = Path(__file__).resolve().parents[4]
_QWEN2_5_EVAL = (
    _REPO_ROOT
    / "examples/visual_rzero/eval/vstar/eval_vstar_think_with_images_qwen2_5_vl.py"
)


def test_qwen3_solver_system_tool_matches_solver_client():
    assert vf.QWEN3_VL.solver_system_tool == sc.INSTRUCTION_PROMPT_SYSTEM_TOOL


def test_qwen3_challenger_prompts_match_originals():
    assert vf.QWEN3_VL.challenger_zoom_system_prompt == ce._ZOOM_IN_SYSTEM_PROMPT
    assert (
        vf.QWEN3_VL.challenger_zoom_free_system_prompt
        == ce._ZOOM_IN_FREE_SYSTEM_PROMPT
    )
    assert vf.QWEN3_VL.challenger_zoom_free_user_text == ce._ZOOM_IN_FREE_USER_TEXT
    assert vf.QWEN3_VL.zoom_in_tool_spec == ce._ZOOM_IN_TOOL_SPEC


def test_qwen3_proposal_hint_header_matches_legacy_format():
    """The pre-refactor _format_proposal_block embedded this exact header."""
    expected = (
        "Here are some candidate regions that may be worth examining (format "
        "[x1, y1, x2, y2] on a 0-1000 scale, the same format the "
        "image_zoom_in_tool expects). Treat them as hints, not requirements:\n"
    )
    assert vf.QWEN3_VL.challenger_proposal_hint_header == expected


def test_qwen3_build_messages_golden():
    """tool_zoom_in messages for qwen3 must equal the pre-refactor output."""
    ch = crl.get_challenger("tool_zoom_in_sample")
    msgs = ch.build_messages(proposals=[(10, 20, 300, 400), (1, 2, 3, 4)])
    assert msgs[0] == {"role": "system", "content": ce._ZOOM_IN_SYSTEM_PROMPT}
    expected_user = (
        "<image>"
        + "\n"
        + (
            "Here are some candidate regions that may be worth examining (format "
            "[x1, y1, x2, y2] on a 0-1000 scale, the same format the "
            "image_zoom_in_tool expects). Treat them as hints, not requirements:\n"
            "- [10, 20, 300, 400]\n- [1, 2, 3, 4]\n\n"
        )
        + ce._MCQ_TASK_INSTRUCTION
        + "\n\n"
        + (
            "Think first, then start by inspecting the image with image_zoom_in_tool -- "
            "do not propose the final MCQ in your first reply. Only after you have made "
            "at least one tool call and reviewed the result(s) should you finalize by "
            "emitting the JSON block."
        )
        + "\n\n"
        + ce._ZOOM_IN_MCQ_SCHEMA_HINT
    )
    assert msgs[1] == {"role": "user", "content": expected_user}


def test_qwen3_free_build_messages_golden():
    ch = crl.get_challenger("tool_zoom_in_free")
    msgs = ch.build_messages()
    assert msgs[0] == {"role": "system", "content": ce._ZOOM_IN_FREE_SYSTEM_PROMPT}
    assert msgs[1] == {"role": "user", "content": "<image>\n" + ce._ZOOM_IN_FREE_USER_TEXT}


def test_qwen3_solver_system_tool_matches_eval_solver_module():
    """eval_solver.py now sends FAMILY.solver_system_tool; for the default
    qwen3_vl family that must equal the module's original literal (kept in
    the file as the reference). Extracted from source because importing the
    module runs its argparse."""
    src = (
        _REPO_ROOT
        / "examples/visual_rzero/exps/challenger_explore/eval_solver.py"
    ).read_text()
    m = re.search(r'INSTRUCTION_PROMPT_SYSTEM_TOOL = """(.*?)"""', src, re.DOTALL)
    assert m, "could not extract INSTRUCTION_PROMPT_SYSTEM_TOOL from eval_solver.py"
    assert vf.QWEN3_VL.solver_system_tool == m.group(1)


def test_qwen2_5_solver_system_tool_matches_eval_script():
    src = _QWEN2_5_EVAL.read_text()
    m = re.search(r'instruction_prompt_system = """(.*?)"""', src, re.DOTALL)
    assert m, "could not extract instruction_prompt_system from the qwen2.5 eval"
    assert vf.QWEN2_5_VL.solver_system_tool == m.group(1)


def test_qwen2_5_tool_spec_matches_eval_prompt_line():
    """The spec constant must be the exact <tools> line of the eval prompt."""
    lines = vf.QWEN2_5_VL.solver_system_tool.splitlines()
    idx = lines.index("<tools>")
    assert vf.QWEN2_5_VL.zoom_in_tool_spec == lines[idx + 1]
    # and it is embedded verbatim in both challenger prompts
    assert vf.QWEN2_5_VL.zoom_in_tool_spec in vf.QWEN2_5_VL.challenger_zoom_system_prompt
    assert (
        vf.QWEN2_5_VL.zoom_in_tool_spec
        in vf.QWEN2_5_VL.challenger_zoom_free_system_prompt
    )


def test_finalize_nudge_family_gating():
    """qwen3 MUST have no finalize nudge (its zoom-loop transcripts stay
    byte-identical to the pre-family code); qwen2.5 needs one (base model
    never commits an MCQ unprompted)."""
    assert vf.QWEN3_VL.challenger_finalize_nudge is None
    assert vf.QWEN2_5_VL.challenger_finalize_nudge
    assert "```json" in vf.QWEN2_5_VL.challenger_finalize_nudge


def test_qwen2_5_prompts_have_no_qwen3_artifacts():
    for s in (
        vf.QWEN2_5_VL.solver_system_tool,
        vf.QWEN2_5_VL.challenger_zoom_system_prompt,
        vf.QWEN2_5_VL.challenger_zoom_free_system_prompt,
        vf.QWEN2_5_VL.challenger_zoom_free_user_text,
        vf.QWEN2_5_VL.challenger_proposal_hint_header,
    ):
        assert "img_idx" not in s
        assert "0-1000" not in s


def test_family_lookup_and_detection():
    assert vf.get_family("qwen3_vl") is vf.QWEN3_VL
    assert vf.get_family("Qwen2.5-VL") is vf.QWEN2_5_VL
    assert vf.get_family("qwen2_5_vl") is vf.QWEN2_5_VL
    assert vf.get_family(vf.QWEN3_VL) is vf.QWEN3_VL
    hf = _REPO_ROOT / "pretrained_models"
    if (hf / "Qwen3-VL-4B-Instruct/config.json").exists():
        assert vf.detect_family_from_hf(hf / "Qwen3-VL-4B-Instruct") is vf.QWEN3_VL
    if (hf / "Qwen2.5-VL-7B-Instruct/config.json").exists():
        assert vf.detect_family_from_hf(hf / "Qwen2.5-VL-7B-Instruct") is vf.QWEN2_5_VL
