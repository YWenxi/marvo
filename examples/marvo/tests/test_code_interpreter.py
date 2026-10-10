"""Tests for the code_interpreter tool and its EpisodeSandbox.

Covers tool-call parsing (strict/lenient/non-code), observation building
(stdout, error feedback, figure round-trip), per-episode state persistence,
sandbox safety (import allowlist, forbidden calls), timeout restart, and the
episode lifecycle (close releases the sandbox). Sandbox tests spawn real
worker processes, so they run a handful of small code snippets only.
"""

from __future__ import annotations

import pytest
from PIL import Image

from examples.marvo.models import get_model
from examples.marvo.tools import ToolContext, get_tool
from examples.marvo.tools.code_interpreter import (
    CODE_INTERPRETER_SPEC,
    CodeInterpreterTool,
    arun_code_feedback,
    pil_to_jpeg_b64,
    run_code_feedback,
)
from examples.marvo.tools.sandbox import EpisodeSandbox, SandboxPoolBusy

_MODEL = get_model("qwen3_vl")
_IMG = Image.new("RGB", (64, 48), (200, 30, 30))


def _ctx(key: str = "ep-test") -> ToolContext:
    return ToolContext(model=_MODEL, image=_IMG, episode_key=key)


# --- parse_calls -----------------------------------------------------------------
def test_parse_well_formed():
    t = CodeInterpreterTool()
    text = (
        'think <tool_call>{"name": "code_interpreter", "arguments": '
        '{"code": "print(1)"}}</tool_call> tail'
    )
    assert t.parse_calls(text) == [{"code": "print(1)"}]


def test_parse_lenient_and_missing_name():
    t = CodeInterpreterTool()
    # single quotes + trailing comma (qwen3-vl style drift), no "name" field
    text = "<tool_call>{'arguments': {'code': 'x = 1',}}</tool_call>"
    assert t.parse_calls(text) == [{"code": "x = 1"}]


def test_parse_ignores_zoom_and_malformed():
    t = CodeInterpreterTool()
    zoom = ('<tool_call>{"name": "image_zoom_in_tool", "arguments": '
            '{"bbox_2d": [1, 2, 3, 4]}}</tool_call>')
    assert t.parse_calls(zoom) == []
    assert t.parse_calls("<tool_call>{not json at all</tool_call>") == []
    assert t.parse_calls("no tool call here") == []
    # empty code is not a usable call
    assert t.parse_calls('<tool_call>{"arguments": {"code": "  "}}</tool_call>') == []


def test_parse_multiple_calls_in_order():
    t = CodeInterpreterTool()
    text = (
        '<tool_call>{"arguments": {"code": "a = 1"}}</tool_call>'
        ' between '
        '<tool_call>{"arguments": {"code": "b = 2"}}</tool_call>'
    )
    assert t.parse_calls(text) == [{"code": "a = 1"}, {"code": "b = 2"}]


def test_spec_is_qwen_native_shape():
    import json
    spec = json.loads(CODE_INTERPRETER_SPEC)
    assert spec["type"] == "function"
    assert spec["function"]["name"] == "code_interpreter"
    assert "code" in spec["function"]["parameters"]["properties"]
    # Registered + resolves through the generic registry.
    assert isinstance(get_tool("code_interpreter"), CodeInterpreterTool)


# --- sandbox (real worker processes) ----------------------------------------------
def test_sandbox_stdout_and_state_persistence():
    sb = EpisodeSandbox(_IMG, timeout=20)
    try:
        r = sb.run("print(image_clue_0.size)\nx = 41")
        assert r["error"] is None
        assert r["stdout"] == "(64, 48)"
        assert r["images"] == []
        r = sb.run("print(x + 1)")  # variables persist across calls
        assert r["error"] is None
        assert r["stdout"] == "42"
    finally:
        sb.close()


def test_sandbox_figure_capture_roundtrip():
    sb = EpisodeSandbox(_IMG, timeout=30)
    try:
        r = sb.run(
            "import matplotlib.pyplot as plt\n"
            "crop = image_clue_0.crop((0, 0, 32, 24))\n"
            "plt.imshow(crop)\n"
            "plt.show()\n"
            "print('done')"
        )
        assert r["error"] is None
        assert r["stdout"] == "done"
        assert len(r["images"]) == 1
        assert isinstance(r["images"][0], Image.Image)
        assert r["images"][0].mode == "RGB"
    finally:
        sb.close()


def test_sandbox_error_feedback_and_safety():
    sb = EpisodeSandbox(_IMG, timeout=20)
    try:
        r = sb.run("print(undefined_var)")
        assert r["error"] is not None and "undefined_var" in r["error"]
        r = sb.run("import os")
        assert r["error"] is not None and "not allowed" in r["error"]
        r = sb.run("os.system('echo hi')")
        assert r["error"] is not None and "Forbidden" in r["error"]
        # The namespace survives failed calls.
        r = sb.run("print('still alive')")
        assert r["error"] is None and r["stdout"] == "still alive"
    finally:
        sb.close()


def test_sandbox_timeout_restarts_worker():
    sb = EpisodeSandbox(_IMG, timeout=2)
    try:
        sb.run("y = 7")
        r = sb.run("while True: pass")
        assert r["error"] is not None and "timed out" in r["error"]
        # Worker was restarted: responsive again, but the old namespace is gone.
        r = sb.run("print('y' in dir())")
        assert r["error"] is None and r["stdout"] == "False"
    finally:
        sb.close()


def test_sandbox_close_is_idempotent():
    sb = EpisodeSandbox(None, timeout=5)
    sb.run("print('hi')")
    sb.close()
    sb.close()  # must not raise
    r = sb.run("print('after close')")
    assert r["error"] is not None


def test_run_code_feedback_shapes():
    sb = EpisodeSandbox(_IMG, timeout=30)
    try:
        stdout, b64s, error = run_code_feedback(
            sb, "import matplotlib.pyplot as plt\nplt.imshow(image_clue_0)\nplt.show()"
        )
        assert error is None and stdout == "" and len(b64s) == 1
        # The b64 must decode back to a JPEG.
        import base64
        from io import BytesIO
        img = Image.open(BytesIO(base64.b64decode(b64s[0])))
        assert img.format == "JPEG"
        stdout, b64s, error = run_code_feedback(sb, "import os")
        assert error is not None and b64s == []
    finally:
        sb.close()


# --- the Tool over the sandbox ------------------------------------------------------
def test_execute_observation_blocks_and_close():
    t = CodeInterpreterTool(timeout=30)
    ctx = _ctx()
    obs = t.execute({"code": "print(image_clue_0.size)"}, ctx)
    texts = [b.get("text") for b in obs.blocks if b["type"] == "text"]
    assert texts[0] == "<tool_response>" and texts[-1] == "</tool_response>"
    assert "(64, 48)" in texts
    assert obs.images == []

    # Error feedback is an observation, not an exception.
    obs = t.execute({"code": "print(nope)"}, ctx)
    assert any("Error:" in (b.get("text") or "") for b in obs.blocks)

    # Two episodes get independent namespaces.
    ctx2 = _ctx("ep-other")
    t.execute({"code": "shared = 1"}, ctx)
    obs = t.execute({"code": "print('shared' in dir())"}, ctx2)
    assert any("'False'" in (b.get("text") or "") or "False" in (b.get("text") or "")
               for b in obs.blocks)

    assert set(t._sandboxes) == {"ep-test", "ep-other"}
    t.close(ctx)
    assert set(t._sandboxes) == {"ep-other"}
    t.close(ctx2)
    assert t._sandboxes == {}


def test_execute_no_output_placeholder():
    t = CodeInterpreterTool(timeout=20)
    ctx = _ctx("ep-noout")
    try:
        obs = t.execute({"code": "x = 1"}, ctx)
        assert any(b.get("text") == "(no output)" for b in obs.blocks)
    finally:
        t.close(ctx)


def test_pil_to_jpeg_b64_handles_modes():
    b64 = pil_to_jpeg_b64(Image.new("RGBA", (8, 8), (1, 2, 3, 4)))
    import base64
    from io import BytesIO
    img = Image.open(BytesIO(base64.b64decode(b64)))
    assert img.format == "JPEG" and img.mode == "RGB"


def test_sandbox_pool_slot_released():
    """close() must release the pool slot so later sandboxes never starve."""
    from examples.marvo.tools import sandbox as sb_mod
    sandboxes = [EpisodeSandbox(None, timeout=5) for _ in range(3)]
    for sb in sandboxes:
        sb.run("pass")
    before = sb_mod._slots._value if sb_mod._slots is not None else None
    for sb in sandboxes:
        sb.close()
    after = sb_mod._slots._value if sb_mod._slots is not None else None
    assert before is not None and after == before + 3


def test_concurrent_sandboxes_make_progress():
    """3x-oversubscribed pool must still let every episode finish.

    Guards the executor-starvation deadlock from the first vstar eval runs:
    blocking slot acquisition held executor threads hostage while
    slot-holders waited for a thread to run their next turn (49
    futex-blocked threads, zero progress). The fixed design is fail-fast
    ``SandboxPoolBusy`` + event-loop retry (``arun_code_feedback``) + inline
    ``close()``, exercised here with 12 sandboxes against a pool of 4.
    """
    import asyncio

    from examples.marvo.tools import sandbox as sb_mod
    sb_mod._slots = None  # fresh pool sized by this test's max_workers

    N = 12

    async def one():
        sb = EpisodeSandbox(None, timeout=30, max_workers=4)
        try:
            return await arun_code_feedback(sb, "print(1)")
        finally:
            sb.close()  # inline, not to_thread — see client._solve_code

    async def main():
        return await asyncio.wait_for(
            asyncio.gather(*[one() for _ in range(N)]), timeout=600,
        )

    results = asyncio.run(main())
    assert all(err is None and out == "1" for out, _figs, err in results)
    # Every slot was released.
    assert sb_mod._slots._value == 4
    sb_mod._slots = None  # don't leak this test's pool size into others


def test_sandbox_strips_markdown_fences():
    """Models emit the code argument as a fenced block (```py ... ```) — 28/28
    round-trips in the first vstar eval. The sandbox must unwrap it."""
    sb = EpisodeSandbox(_IMG, timeout=20)
    try:
        r = sb.run("```py\nprint(2 + 3)\n```")
        assert r["error"] is None and r["stdout"] == "5"
        r = sb.run("```python\nprint(6)")  # missing closing fence tolerated
        assert r["error"] is None and r["stdout"] == "6"
        r = sb.run("print(7)")  # plain code untouched
        assert r["error"] is None and r["stdout"] == "7"
    finally:
        sb.close()


def test_sandbox_cwd_isolated():
    """Model code that writes files must NOT land in the parent's cwd (the
    repo root collected stray PNGs during the first training run)."""
    import os
    probe = f"rz2_probe_{os.getpid()}.txt"
    assert not os.path.exists(probe)
    sb = EpisodeSandbox(None, timeout=20)
    try:
        r = sb.run(f"open({probe!r}, 'w').write('x')")
        assert r["error"] is None
        assert not os.path.exists(probe)  # nothing written in our cwd
        # The file is readable back within the same episode (relative paths
        # resolve in the worker's private cwd).
        r = sb.run(f"print(open({probe!r}).read())")
        assert r["error"] is None and r["stdout"] == "x"
    finally:
        sb.close()
        if os.path.exists(probe):
            os.unlink(probe)


# --- namespace tolerance (harness optimizations from round-0 eval traces) --------
def test_sandbox_np_plt_usable_without_import():
    """np/plt are lazy proxies: the model forgetting to import them (the most
    common NameError in eval traces) must not cost a tool turn."""
    sb = EpisodeSandbox(_IMG, timeout=30)
    try:
        r = sb.run("print(np.add(1, 2))")
        assert r["error"] is None and r["stdout"] == "3"
        r = sb.run("plt.plot([0, 1], [0, 1])\nplt.show()")
        assert r["error"] is None and len(r["images"]) == 1
        # A real import rebinds the name cleanly over the proxy.
        r = sb.run("import numpy as np\nprint(np.zeros(2).sum())")
        assert r["error"] is None and r["stdout"] == "0.0"
    finally:
        sb.close()


def test_sandbox_image_open_tolerances():
    """Image.open(image_clue_0) and guessed on-disk paths must succeed (the
    top two error classes in round-0 eval traces)."""
    sb = EpisodeSandbox(_IMG, timeout=30)
    try:
        # The already-open image passed to Image.open is returned as-is.
        r = sb.run("from PIL import Image\nimg2 = Image.open(image_clue_0)\nprint(img2.size)")
        assert r["error"] is None and r["stdout"] == "(64, 48)"
        # The guessed paths resolve (written into the worker's private cwd).
        for name, expected in [("image.jpg", "JPEG"), ("image_clue_0", "JPEG"),
                               ("image.png", "PNG")]:
            r = sb.run(f"from PIL import Image\nprint(Image.open({name!r}).format)")
            assert r["error"] is None and r["stdout"] == expected
        # A genuinely missing file still errors normally.
        r = sb.run("from PIL import Image\nImage.open('nope.jpg')")
        assert r["error"] is not None and "No such file" in r["error"]
    finally:
        sb.close()


# --- SolverClient._solve_code loop hardening (stub HTTP client) -------------------
class _StubResp:
    def __init__(self, content):
        self.choices = [type("C", (), {"message": type("M", (), {"content": content})()})()]


class _StubCompletions:
    """Plays back a scripted list of assistant responses, recording calls."""

    def __init__(self, script):
        self._script = list(script)
        self.kw_calls = []

    async def create(self, **kwargs):
        self.kw_calls.append(kwargs)
        content = self._script.pop(0) if self._script else "<answer>(A)</answer>"
        return _StubResp(content)


def _code_client(script, **overrides):
    import asyncio
    from examples.marvo.client import SolverClient
    kwargs = dict(api_url="http://unused", mode="code", model_name="stub",
                  n_samples=1, max_tool_turns=2)
    kwargs.update(overrides)
    c = SolverClient(**kwargs)
    stub = _StubCompletions(script)
    c._client = type("StubClient", (), {"chat": type("Chat", (), {"completions": stub})()})()
    return c, stub, asyncio


def _mcq():
    return ("What color is it?\n(A) red\n(B) blue\n(C) green\n"
            "Answer with the option's letter from the given choices directly.")


def _data_url():
    return f"data:image/jpeg;base64,{pil_to_jpeg_b64(_IMG)}"


def _last_user_texts(kwargs):
    msgs = kwargs["messages"]
    last_user = [m for m in msgs if m["role"] == "user"][-1]
    return " ".join(b.get("text", "") for b in last_user["content"])


def test_solve_code_turn_cap_finalize_nudge():
    """Budget exhausted mid-loop → one tool-free commit turn (was no_format
    for 29% of base-model vstar episodes)."""
    from examples.marvo.client import CODE_FINALIZE_NUDGE
    call = '<tool_call>{"name": "code_interpreter", "arguments": {"code": "print(1)"}}</tool_call>'
    client, stub, asyncio = _code_client([call, call, call, "done. <answer>(B)</answer>"])
    result = asyncio.run(client._solve_code(_data_url(), _IMG, _mcq()))
    assert result.status == "success" and result.pred_letter == "B"
    assert len(stub.kw_calls) == 4  # 3 loop turns (max_tool_turns=2) + finalize
    assert CODE_FINALIZE_NUDGE.strip() in _last_user_texts(stub.kw_calls[-1])


def test_solve_code_malformed_call_retries():
    """A broken tool call is fed back as an observation, not an episode kill."""
    client, stub, asyncio = _code_client(
        ['<tool_call>{"name": "code_interpreter", "arguments": {"code": "print(1)"',
         "retry worked. <answer>(C)</answer>"]
    )
    result = asyncio.run(client._solve_code(_data_url(), _IMG, _mcq()))
    assert result.status == "success" and result.pred_letter == "C"
    assert len(stub.kw_calls) == 2
    assert "could not be parsed" in _last_user_texts(stub.kw_calls[-1])


def test_solve_code_prose_answer_commits():
    """Direct-mode parity: an extractable letter without <answer> tags commits."""
    client, stub, asyncio = _code_client(["The correct answer is: (B) blue."])
    result = asyncio.run(client._solve_code(_data_url(), _IMG, _mcq()))
    assert result.status == "success" and result.pred_letter == "B"
    assert len(stub.kw_calls) == 1



def test_pool_busy_fail_fast():
    """A second sandbox over a 1-slot pool raises SandboxPoolBusy immediately
    (never blocks the caller's thread)."""
    import time

    from examples.marvo.tools import sandbox as sb_mod
    sb_mod._slots = None
    sb1 = EpisodeSandbox(None, timeout=10, max_workers=1)
    sb2 = EpisodeSandbox(None, timeout=10, max_workers=1)
    try:
        sb1.run("pass")
        t0 = time.monotonic()
        with pytest.raises(SandboxPoolBusy):
            sb2.run("pass")
        assert time.monotonic() - t0 < 5  # fail-fast, not a wait
        # Releasing sb1's slot lets sb2 in.
        sb1.close()
        assert sb2.run("print(3)")["stdout"] == "3"
    finally:
        sb1.close()
        sb2.close()
        sb_mod._slots = None


@pytest.mark.parametrize("model_name", ["qwen3_vl", "qwen2_5_vl"])
def test_tool_spec_for_model(model_name):
    t = CodeInterpreterTool()
    spec = t.spec_for(get_model(model_name))
    assert "code_interpreter" in spec
