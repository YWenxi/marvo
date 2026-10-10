"""The built-in ``code_interpreter`` tool: sandboxed persistent Python.

Ported from the PyVision-RL reference
(``references/pyvison-rl/safe_persis_shared_vis_python_exe.py``) onto the v2
``Tool`` interface, with the execution itself delegated to
``tools.sandbox.EpisodeSandbox``. The episode's original image is pre-injected
into the namespace as ``image_clue_0`` (a PIL Image); variables persist across
calls within one episode (one sandbox process per episode); stdout comes back
as text and every ``plt.show()`` figure comes back as an image the model can
see.

Unlike ``image_zoom_in_tool`` (which raises on a degenerate bbox so the engine
skips the call), code failures — syntax errors, exceptions, timeouts — are
returned as error-text observations so the model can see what went wrong and
fix its code on the next turn (retool behavior).

Tool-call parsing keys on the *argument shape* (``arguments.code``), not the
``name`` field, so this tool and ``image_zoom_in_tool`` can both be active on
one agent without their parses colliding, and name-less calls still work.
"""

from __future__ import annotations

import base64
import json
import logging
import re
from io import BytesIO
from typing import Any

from PIL import Image

from examples.marvo.tools import Observation, Tool, ToolContext, register_tool
from examples.marvo.tools.sandbox import EpisodeSandbox, SandboxPoolBusy
from examples.marvo.tools.zoom_in import (
    TOOL_CALL_END,
    TOOL_CALL_START,
    safe_parse_tool_call,
)

logger = logging.getLogger(__name__)

_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", flags=re.DOTALL)

# Model-neutral spec in Qwen's native function-calling shape (the same format
# Qwen2.5/3 saw for code_interpreter in tool-calling pretraining; retool uses
# the same skeleton). A ModelPlugin may still override via tool_specs.
CODE_INTERPRETER_SPEC = (
    '{"type":"function","function":{"name":"code_interpreter","description":'
    '"A tool for executing Python code in a persistent sandbox. The image '
    'under discussion is pre-loaded as the PIL Image variable `image_clue_0` '
    '- it is ALREADY an opened PIL Image object, so do NOT call Image.open() '
    'on it or on any file path (no image files exist on disk). Variables you '
    'define persist across calls within the session. Standard output (print) '
    'is returned as text; call plt.show() after plotting or displaying an '
    'image to have the figure returned to you as an image. numpy, PIL and '
    'matplotlib are available.","parameters":{"type":"object",'
    '"properties":{"code":{"type":"string","description":"The Python code to '
    'execute."}},"required":["code"]}}}'
)


def pil_to_jpeg_b64(img: Image.Image, quality: int = 95) -> str:
    """JPEG base64 for one figure (the HTTP-client feedback path)."""
    buf = BytesIO()
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def run_code_feedback(sandbox: EpisodeSandbox, code: str):
    """One ``sandbox.run(code)`` call + figure JPEG encoding, returning
    ``(stdout, figure_b64s, error)``. Sync (pure CPU); HTTP paths run it via
    ``asyncio.to_thread``. Shared by ``client.py`` and ``data/collect.py``.

    May raise :class:`SandboxPoolBusy`; async callers should use
    :func:`arun_code_feedback` instead.
    """
    result = sandbox.run(code)
    figure_b64s = [pil_to_jpeg_b64(im) for im in result["images"]]
    return result["stdout"], figure_b64s, result["error"]


async def arun_code_feedback(
    sandbox: EpisodeSandbox, code: str, *, max_wait_s: float = 150.0, retry_s: float = 1.0,
):
    """``run_code_feedback`` with event-loop retry on :class:`SandboxPoolBusy`.

    Waiting happens via ``asyncio.sleep`` — NO executor thread is held while
    the pool is full, so slot-holding episodes can always get threads for
    their next turns and the pool drains (see SandboxPoolBusy's docstring).
    Gives up after ``max_wait_s`` with an error tuple.
    """
    import asyncio

    waited = 0.0
    while True:
        try:
            return await asyncio.to_thread(run_code_feedback, sandbox, code)
        except SandboxPoolBusy:
            if waited >= max_wait_s:
                return "", [], (
                    "The code sandbox pool stayed busy; this call was skipped. "
                    "Retry your code."
                )
            await asyncio.sleep(retry_s)
            waited += retry_s


@register_tool
class CodeInterpreterTool(Tool):
    """``code_interpreter``: run model-written Python in a per-episode sandbox."""

    name = "code_interpreter"
    default_spec = CODE_INTERPRETER_SPEC

    def __init__(self, timeout: float = 30.0, max_output_chars: int = 2000,
                 max_figures: int = 4, max_workers: int = 64, **params: Any) -> None:
        self.timeout = timeout
        self.max_output_chars = max_output_chars
        self.max_figures = max_figures
        self.max_workers = max_workers
        self._sandboxes: dict[str, EpisodeSandbox] = {}

    def parse_calls(self, text: str) -> list[dict]:
        """Every well-formed ``<tool_call>`` carrying a non-empty ``code`` arg."""
        calls: list[dict] = []
        for match in _TOOL_CALL_RE.finditer(text):
            try:
                call = json.loads(match.group(1).strip())
            except Exception:
                try:
                    call = safe_parse_tool_call(match.group(1).strip())
                except Exception as e:
                    logger.warning("code_interpreter: malformed tool_call (%s); skipping", e)
                    continue
            try:
                arguments = call["arguments"]
                code = arguments["code"]
            except Exception:
                continue  # not a code call (e.g. a zoom call); other tools' business
            if not (isinstance(code, str) and code.strip()):
                logger.warning("code_interpreter: empty code argument; skipping")
                continue
            calls.append(arguments)
        return calls

    def _sandbox_for(self, ctx: ToolContext) -> EpisodeSandbox:
        sb = self._sandboxes.get(ctx.episode_key)
        if sb is None:
            sb = EpisodeSandbox(
                ctx.image,
                timeout=self.timeout,
                max_output_chars=self.max_output_chars,
                max_figures=self.max_figures,
                max_workers=self.max_workers,
            )
            self._sandboxes[ctx.episode_key] = sb
        return sb

    def execute(self, arguments: dict, ctx: ToolContext) -> Observation:
        """Run the code; errors come back as error-text blocks, never raised."""
        try:
            result = self._sandbox_for(ctx).run(arguments["code"])
        except SandboxPoolBusy as e:
            # Rollout path can't await: tell the model to retry (its next
            # turn's call will re-attempt acquisition).
            result = {
                "stdout": "", "images": [],
                "error": f"{e}. The sandbox pool is temporarily busy; "
                         f"please retry your code on the next turn.",
            }
        blocks: list[dict] = [{"type": "text", "text": "<tool_response>"}]
        if result["error"] is not None:
            blocks.append({"type": "text", "text": f"Error:\n{result['error']}"})
        else:
            if result["stdout"]:
                blocks.append({"type": "text", "text": result["stdout"]})
            blocks.extend({"type": "image", "image": img} for img in result["images"])
            if not result["stdout"] and not result["images"]:
                blocks.append({"type": "text", "text": "(no output)"})
        blocks.append({"type": "text", "text": "</tool_response>"})
        return Observation(blocks=blocks, images=result["images"])

    def render_blocks(self, obs: Observation) -> list[dict]:
        return obs.blocks

    def close(self, ctx: ToolContext) -> None:
        """Terminate the episode's sandbox process (engine finally-hook)."""
        sb = self._sandboxes.pop(ctx.episode_key, None)
        if sb is not None:
            try:
                sb.close()
            except Exception:  # noqa: BLE001 - close must never raise
                logger.warning("code_interpreter: sandbox close failed", exc_info=True)

    # --- HTTP-client path (reward Solver / collection / eval) ------------------
    def parse_first_call_lenient(self, text: str) -> dict | None:
        """The first ``<tool_call>``'s full payload (tolerant parse; HTTP path)."""
        if TOOL_CALL_START not in text:
            return None
        raw = text.split(TOOL_CALL_START, 1)[1].split(TOOL_CALL_END, 1)[0].strip()
        return safe_parse_tool_call(raw)


__all__ = [
    "CodeInterpreterTool",
    "CODE_INTERPRETER_SPEC",
    "pil_to_jpeg_b64",
    "run_code_feedback",
    "arun_code_feedback",
]
