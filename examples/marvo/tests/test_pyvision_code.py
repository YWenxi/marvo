"""Tests for the pyvision regime tool (tools/pyvision_code.py).

Covers code-block extraction, the guard chain (dup / gridless / full-display /
budget / no-crop), image_clue injection into the sandbox namespace, feedback
rendering, and the episode lifecycle. Sandbox tests spawn real worker
processes, so they run a handful of small snippets only.
"""

from __future__ import annotations

import pytest
from PIL import Image

from examples.marvo.models import get_model
from examples.marvo.tools import ToolContext, get_tool
from examples.marvo.tools.pyvision_code import (
    EXECUTE,
    STEER,
    STOP,
    PyvisionCodeTool,
    PyvisionSession,
    extract_code_block,
    force_commit_nudge,
    parse_first_impression,
    parts_to_http_content,
    truncate_ref,
)

_MODEL = get_model("qwen3_vl")
_IMG = Image.new("RGB", (64, 48), (200, 30, 30))


def _ctx(key: str = "ep-pyv") -> ToolContext:
    return ToolContext(model=_MODEL, image=_IMG, episode_key=key)


# --- extraction ------------------------------------------------------------------
def test_extract_code_block_reference_rule():
    assert extract_code_block("no code") is None
    assert extract_code_block("<code>\n```python\nprint(1)\n```\n</code>") == "print(1)"
    # no language tag
    assert extract_code_block("<code>```\nx = 1\n```</code>") == "x = 1"
    # stopped at </code> (stop-string turn keeps the tag via no_stop_trim)
    assert extract_code_block('think <code>```python\na=2\n```</code>') == "a=2"
    # empty body is not a code turn
    assert extract_code_block("<code>```python\n\n```</code>") is None


def test_truncate_ref():
    assert truncate_ref("short") == "short"
    out = truncate_ref("x" * 500)
    assert len(out) == 403 and out.startswith("x" * 200) and out.endswith("x" * 200)


def test_first_impression_and_force_commit():
    assert parse_first_impression(" (B) ") == "B"
    assert parse_first_impression("The answer is C") == "C"
    nudge = force_commit_nudge("Q?", prior="A")
    assert "first-impression answer was (A)" in nudge and "Q?" in nudge
    assert "first-impression" not in force_commit_nudge("Q?")


# --- guard chain (pure state, no sandbox needed) ----------------------------------
def _session(strict_reference: bool = False) -> PyvisionSession:
    s = PyvisionSession.__new__(PyvisionSession)  # guards don't need the sandbox
    s._sandbox = None
    s._pending = []
    s.width, s.height = 1000, 800
    s.max_code_turns = 2
    s.strict_reference = strict_reference
    s.official_reference = False
    s.max_images = 50
    s.image_cap = False  # non-official default: code-turn budget
    s.image_clue_idx = 1
    s.seen_codes = set()
    s.consecutive_dups = 0
    s.gridless_displays = 0
    s.full_displays = 0
    s.full_display_steers = 0
    s.did_crop = False
    s.nocrop_steered = False
    s.code_execs = 0
    return s


_CROP = "crop = image_clue_0.crop((1, 2, 30, 40))\nplt.imshow(crop)\nplt.show()"
_GRIDLESS = "plt.imshow(image_clue_0)\nplt.show()"
_GRID = "plt.imshow(image_clue_0)\nplt.xticks([0, 500])\nplt.grid()\nplt.show()"


def test_guard_dup_steer_then_stop():
    s = _session()
    assert s.check(_CROP)[0] == EXECUTE
    decision, msg = s.check(_CROP)
    assert decision == STEER and "already executed" in msg
    # steered turn did not consume execution budget
    assert s.code_execs == 1
    decision, _ = s.check(_CROP)
    assert decision == STOP  # 2nd consecutive dup: greedy loop, kill it


def test_guard_gridless_then_full_display_cap():
    s = _session()
    # (vary the snippets: the dup guard runs before the display guards)
    assert s.check(_GRIDLESS)[0] == EXECUTE                    # one overview allowed
    assert s.check(_GRID)[0] == EXECUTE                        # grid overview ok
    decision, msg = s.check(_GRIDLESS + "\n# v2")
    assert decision == STEER and "coordinate grid" in msg      # 2nd gridless
    decision, msg = s.check(_GRID + "\n# v2")
    assert decision == STEER and "enough overviews" in msg     # 3rd full display
    decision, _ = s.check(_GRID + "\n# v3")
    assert decision == STOP                                    # steer ignored twice


def test_guard_budget_and_no_crop():
    s = _session()
    assert s.check(_CROP)[0] == EXECUTE
    assert s.check("print(1)")[0] == EXECUTE
    assert s.check("print(2)")[0] == STOP            # max_code_turns=2
    # no-crop steer fires once, only after executions without any crop
    s2 = _session()
    assert s2.check_no_code() is None                # no executions yet
    s2.check(_GRIDLESS)
    assert "not zoomed into any region" in s2.check_no_code()
    assert s2.check_no_code() is None                # only once
    s3 = _session()
    s3.check(_CROP)
    assert s3.check_no_code() is None                # did crop


# --- sandbox integration ------------------------------------------------------------
def test_execute_feedback_and_injection_roundtrip():
    tool = PyvisionCodeTool()
    ctx = _ctx("ep-inject")
    try:
        # turn 1: display a figure -> advertised as image_clue_1 and injected
        obs = tool.execute({"code": "import matplotlib.pyplot as plt\n"
                                    "plt.imshow(image_clue_0)\nplt.show()"}, ctx)
        kinds = [b["type"] for b in obs.blocks]
        assert kinds[0] == "text" and "image" in kinds
        joined = "".join(b["text"] for b in obs.blocks if b["type"] == "text")
        assert joined.startswith("<interpreter>\nText Result:\nNone\nImage Result:\n")
        assert "<image_clue_1>" in joined and "</image_clue_1>" in joined
        assert joined.endswith("</interpreter>\n")

        # turn 2: image_clue_1 must exist as a real PIL var (injection prelude)
        obs2 = tool.execute({"code": "print(type(image_clue_1).__name__, "
                                     "image_clue_1.size)"}, ctx)
        texts = [b["text"] for b in obs2.blocks if b["type"] == "text"]
        assert any("PngImageFile" in t or "JpegImageFile" in t or "Image" in t
                   for t in texts), texts
    finally:
        tool.close(ctx)
    assert tool._sessions == {}


def test_execute_error_feedback():
    tool = PyvisionCodeTool()
    ctx = _ctx("ep-err")
    try:
        obs = tool.execute({"code": "raise ValueError('boom')"}, ctx)
        assert obs.blocks == [
            {"type": "text", "text": "<interpreter>Error:\nValueError: boom</interpreter>\n"}
        ] or "ValueError" in obs.blocks[0]["text"]
    finally:
        tool.close(ctx)


def test_render_feedback_no_figures():
    s = _session()
    parts = s.render_feedback("hello", [], None)
    assert parts == [
        ("text", "<interpreter>\nText Result:\nhello\nImage Result:\n"),
        ("text", "None"),
        ("text", "</interpreter>\n"),
    ]


def test_parts_to_http_content():
    s = _session()
    parts = s.render_feedback("None", [_IMG], None)
    content = parts_to_http_content(parts)
    assert content[0] == {"type": "text", "text": parts[0][1]}
    img_blocks = [c for c in content if c["type"] == "image_url"]
    assert len(img_blocks) == 1
    assert img_blocks[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    # figure was advertised for injection as image_clue_1
    assert s._pending and s._pending[0][0] == "image_clue_1"


def test_registered():
    assert isinstance(get_tool("pyvision_code"), PyvisionCodeTool)


# --- strict-reference mode ---------------------------------------------------


def test_strict_check_no_guards_but_budget():
    s = _session(strict_reference=True)
    # Duplicate code is NOT steered — it re-executes and burns the budget.
    assert s.check(_CROP)[0] == EXECUTE
    assert s.check(_CROP)[0] == EXECUTE
    decision, msg = s.check(_CROP)
    assert decision == STOP and "budget" in msg  # cap still applies
    # did_crop is still tracked (harmless; commit checks stay inert anyway)
    assert s.did_crop


def test_strict_check_no_guard_gridless_or_full_display():
    s = _session(strict_reference=True)
    s.max_code_turns = 10
    for i in range(4):
        # gridless full redisplays run without any steer
        assert s.check(_GRIDLESS + f"\n# v{i}")[0] == EXECUTE
    assert s.code_execs == 4


def test_strict_commit_checks_inert():
    s = _session(strict_reference=True)
    s.code_execs = 1  # solver no-crop steer precondition
    assert s.check_no_code() is None
    assert s.check_commit_challenger() is None
    assert not s.nocrop_steered  # never armed


def test_strict_render_feedback_advertises_but_never_injects():
    s = _session(strict_reference=True)
    parts = s.render_feedback("None", [_IMG], None)
    # the tag IS advertised in the feedback text (reference behavior) ...
    assert ("text", "<image_clue_1>") in parts
    assert s.image_clue_idx == 2
    # ... but nothing is queued for namespace injection (the reference's own
    # injection loop is commented out — image_clue_1 NameErrors on use)
    assert s._pending == []
    # and the prelude therefore passes code through unmodified
    assert s._with_prelude("print(1)") == "print(1)"


def test_strict_render_feedback_carries_raw_png_bytes():
    s = _session(strict_reference=True)
    s._last_fig_b64s = ["UkFXUE5HQlRS"]  # the sandbox's raw savefig PNG b64
    parts = s.render_feedback("None", [_IMG], None)
    img_parts = [v for k, v in parts if k == "image"]
    assert img_parts == [(_IMG, "UkFXUE5HQlRS")]
    content = parts_to_http_content(parts)
    url = [c for c in content if c["type"] == "image_url"][0]["image_url"]["url"]
    # the reference's exact bytes on the wire — no JPEG re-encode
    assert url == "data:image/png;base64,UkFXUE5HQlRS"


def test_strict_transport_fullres_uncapped():
    """Strict sessions ship figures like the reference harness: no
    max_figures cap, no 1024px thumbnail."""
    big = Image.new("RGB", (64, 48), (30, 30, 200))
    tool = PyvisionCodeTool(max_figures=1, strict_reference=True)
    ctx = ToolContext(model=_MODEL, image=big, episode_key="ep-strict-xport")
    try:
        code = (
            "import matplotlib.pyplot as plt\n"
            "plt.figure(figsize=(15, 4), dpi=100)\n"  # 1500px-wide canvas
            "plt.imshow(image_clue_0)\nplt.show()\n"
            "plt.figure()\nplt.imshow(image_clue_0)\nplt.show()"
        )
        obs = tool.execute({"code": code}, ctx)
        assert len(obs.images) == 2                       # max_figures ignored
        assert max(obs.images[0].size) > 1024             # no thumbnail
        # raw savefig PNG bytes are available for the HTTP wire path
        session = tool._sessions["ep-strict-xport"]
        assert len(session._last_fig_b64s) == 2
        import base64, io as _io
        raw = Image.open(_io.BytesIO(base64.b64decode(session._last_fig_b64s[0])))
        assert raw.size == obs.images[0].size             # full-res pixels
    finally:
        tool.close(ctx)


def test_shimmed_transport_still_caps_and_thumbnails():
    """Non-strict transport is unchanged: cap + 1024px thumbnail + JPEG."""
    big = Image.new("RGB", (64, 48), (30, 200, 30))
    tool = PyvisionCodeTool(max_figures=1)
    ctx = ToolContext(model=_MODEL, image=big, episode_key="ep-shim-xport")
    try:
        code = (
            "import matplotlib.pyplot as plt\n"
            "plt.figure(figsize=(15, 4), dpi=100)\n"
            "plt.imshow(image_clue_0)\nplt.show()\n"
            "plt.figure()\nplt.imshow(image_clue_0)\nplt.show()"
        )
        obs = tool.execute({"code": code}, ctx)
        assert len(obs.images) == 1                       # max_figures applies
        assert max(obs.images[0].size) <= 1024            # thumbnail applies
    finally:
        tool.close(ctx)


def test_shimmed_render_feedback_still_injects():
    s = _session()
    s.render_feedback("None", [_IMG], None)
    assert s._pending and s._pending[0][0] == "image_clue_1"
    assert "image_clue_1 = " in s._with_prelude("print(1)")
