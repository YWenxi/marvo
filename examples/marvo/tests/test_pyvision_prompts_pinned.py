"""Pin the pyvision-regime prompt literals against their sources.

The pyvision regime (``tools/pyvision_code.py``) adopts the reference
PyVision-RL wire format, so its solver user template is pinned BYTE-FOR-BYTE
against ``references/pyvison-rl/prompt_template_vis.json`` (key
``vistool_with_img_info_v2``) and the grounding hint against the experimental
harness's ``GROUNDING_HINT`` — the exact strings the validated results
(0.817 n=1 / 0.848 maj@4 on V*) were produced with. If either changes on
purpose, change the source and this test's expectation in the same commit.
"""

from __future__ import annotations

import json
from pathlib import Path

from examples.marvo.experimental.pyvision_harness import GROUNDING_HINT
from examples.marvo.models import QWEN2_5_VL, QWEN3_VL
from examples.marvo.models import pyvision_prompts as pp
from examples.marvo.models.base import (
    PROMPT_CHALLENGER_PYVISION_FINALIZE_NUDGE,
    PROMPT_CHALLENGER_PYVISION_GROUNDING_HINT,
    PROMPT_CHALLENGER_USER_PYVISION,
    PROMPT_PYVISION_GROUNDING_HINT,
    PROMPT_SOLVER_USER_PYVISION,
)

REFERENCE_JSON = (
    Path(__file__).resolve().parents[1]
    / "references" / "pyvison-rl" / "prompt_template_vis.json"
)

BOTH_PLUGINS = (QWEN3_VL, QWEN2_5_VL)


def test_solver_user_pyvision_matches_reference():
    ref = json.loads(REFERENCE_JSON.read_text())["vistool_with_img_info_v2"]
    for plugin in BOTH_PLUGINS:
        assert plugin.prompt(PROMPT_SOLVER_USER_PYVISION) == ref, plugin.name
    assert pp.SOLVER_USER_PYVISION == ref


def test_grounding_hint_matches_harness():
    for plugin in BOTH_PLUGINS:
        assert plugin.prompt(PROMPT_PYVISION_GROUNDING_HINT) == GROUNDING_HINT, plugin.name
    assert pp.PYVISION_GROUNDING_HINT == GROUNDING_HINT


def test_plugins_serve_identical_pyvision_prompts():
    """The two families share the literals via models/pyvision_prompts.py —
    any drift breaks cross-family comparability of the pyvision regime."""
    for key in (
        PROMPT_SOLVER_USER_PYVISION,
        PROMPT_PYVISION_GROUNDING_HINT,
        PROMPT_CHALLENGER_USER_PYVISION,
        PROMPT_CHALLENGER_PYVISION_GROUNDING_HINT,
        PROMPT_CHALLENGER_PYVISION_FINALIZE_NUDGE,
    ):
        assert QWEN3_VL.prompt(key) == QWEN2_5_VL.prompt(key), key


def test_template_format_placeholders():
    filled = QWEN3_VL.prompt(PROMPT_SOLVER_USER_PYVISION).format(
        query="What color?", width="640", height="480"
    )
    assert "Image Width: 640; Image Height: 480" in filled
    assert "What color?" in filled
    # Doubled braces in the template resolve to single braces after format().
    assert "\\boxed{'The final answer goes here.'}" in filled
