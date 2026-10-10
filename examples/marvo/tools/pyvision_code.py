"""The pyvision regime: reference PyVision-RL wire format for code execution.

This is the training-integrated port of the validated experimental harness
(``experimental/pyvision_harness.py`` — 0.817 n=1 / 0.848 maj@4 vs direct
0.796/0.832 on V*, Qwen3-VL-4B). It differs from ``tools/code_interpreter.py``
(the ``<tool_call>`` JSON regime, worst of the three evaluated regimes) in
every wire-format element:

  * code is emitted in ``<code>```python ... ```</code>`` blocks (generation
    stops at ``</code>`` — the stop string is wiring in agents/client, not
    here) and extracted with the reference split rule;
  * feedback is a user-role ``<interpreter>`` message with ``Text Result:`` /
    ``Image Result:`` sections and ``<image_clue_N>``-tagged figures;
  * advertised ``image_clue_N`` tags are made REAL: returned figures are
    injected into the episode sandbox namespace via a base64 prelude on the
    next snippet, so the model can chain crops (zoom into a zoom);
  * a guard chain (duplicate-code / gridless-redisplay / full-display cap)
    steers loop turns, deadlock-safe: steer once, force an end on the second
    consecutive duplicate.

Shared between the two consumers so the training and eval paths cannot drift:

  * the rollout engine via :class:`PyvisionCodeTool` (``agents/mcq_solver.py``
    mode ``pyvision``);
  * the HTTP client path (``client.py:_solve_pyvision``) via
    :class:`PyvisionSession` directly.

The episode lifecycle (guard check -> execute -> render) is identical in both;
only the mapping of a ``stop`` decision differs (training ends the episode and
lets the reward price it; the client re-asks the question — ``force_commit``).

``strict_reference=True`` (session + tool) removes the tolerance shims and
keeps only what the reference harness observes: no injection (advertised
``image_clue_N`` tags NameError on use), no guard chain, no commit steers,
and the reference's own figure transport — raw savefig PNG bytes, full
resolution, uncapped. The episode runs until the model stops writing code or
the code-turn budget caps it, and the reward prices whatever it produced.
See PyvisionSession.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from PIL import Image

from examples.marvo.tools import Observation, Tool, ToolContext, register_tool
from examples.marvo.tools.code_interpreter import pil_to_jpeg_b64
from examples.marvo.tools.sandbox import EpisodeSandbox, SandboxPoolBusy

logger = logging.getLogger(__name__)


# --- reference text helpers (ported verbatim from the experimental harness) ----

def truncate_ref(s: str, max_length: int = 400) -> str:
    """The reference executor's head/tail truncation (``PythonExecutor.truncate``)."""
    if len(s) > max_length:
        half = max_length // 2
        return s[:half] + "..." + s[-half:]
    return s


def extract_code_block(text: str) -> str | None:
    """Reference code extraction: ``text.split("```python")[-1].split("```")[0]``.

    Returns None when the turn is not a code turn (no ``<code>`` tag, or no
    extractable code body).
    """
    if "<code>" not in text:
        return None
    seg = text.split("<code>", 1)[1]
    if "```python" in seg:
        seg = seg.split("```python", 1)[1]
    elif "```" in seg:
        seg = seg.split("```", 1)[1]
    code = seg.split("```")[0].strip()
    return code or None


def extract_code_block_official(text: str) -> str | None:
    """The RELEASED PyVision-RL-Eval extraction: the LAST ```python block of
    the whole response (``vis_inference_demo_gpt.py``
    ``response_text.split("```python")[-1].split("```")[0].strip()``).

    Falls back to :func:`extract_code_block` when no ```python fence exists
    (the official rule would execute the whole tail in that case — an
    official bug we do not reproduce).
    """
    if "<code>" not in text:
        return None
    if "```python" not in text:
        return extract_code_block(text)
    code = text.split("```python")[-1].split("```")[0].strip()
    return code or None


def _is_gridless_full_display(code: str) -> bool:
    """Heuristic: code displays an image but neither crops nor draws a grid."""
    if "imshow" not in code and "plt.show" not in code:
        return False
    if ".crop(" in code or "grid" in code or "xticks" in code:
        return False
    # array-slice crop like img[100:300, 200:400] before imshow
    pre = code.split("imshow")[0]
    if re.search(r"\w+\[\s*\d*\s*:", pre):
        return False
    return True


def _is_full_display(code: str) -> bool:
    """Heuristic: code displays a whole image (grid or not), no crop."""
    if "imshow" not in code and "plt.show" not in code:
        return False
    if ".crop(" in code:
        return False
    pre = code.split("imshow")[0]
    if re.search(r"\w+\[\s*\d*\s*:", pre):
        return False
    return True


def _did_crop(code: str) -> bool:
    return ".crop(" in code or re.search(r"\w+\[\s*\d*\s*:", code) is not None


# --- guard / commit message literals (exact wording the harness validated) -----

def dup_steer_text(width: int, height: int) -> str:
    return (
        f"<interpreter>This exact code was already executed and produced the "
        f"same output. Do NOT repeat it. Either crop a specific region — e.g. "
        f"`crop = image_clue_0.crop((x1, y1, x2, y2))` with pixel coordinates "
        f"(the original image is {width}x{height}) — then plt.show() the crop, "
        f"or commit your final answer now.</interpreter>\n"
    )


def gridless_steer_text(width: int, height: int) -> str:
    return (
        f"<interpreter>Re-displaying the whole image without a crop or a "
        f"coordinate grid gives no new detail — the returned figure is "
        f"downscaled and small objects are LOST. Instead: display the full "
        f"image WITH `plt.xticks`/`plt.yticks`/`plt.grid(...)` to read off "
        f"pixel coordinates, then `image_clue_0.crop((x1, y1, x2, y2))` a "
        f"tight box around the target and display the crop. The original "
        f"image is {width}x{height} pixels.</interpreter>\n"
    )


def full_display_steer_text(width: int, height: int) -> str:
    return (
        f"<interpreter>You already have enough overviews of the full "
        f"image. Do NOT display it again — crop a specific region with "
        f"image_clue_0.crop((x1, y1, x2, y2)) using pixel coordinates "
        f"(image: {width}x{height}) and examine the crop, or commit your "
        f"final answer now.</interpreter>\n"
    )


def nocrop_steer_text(width: int, height: int) -> str:
    return (
        f"<interpreter>You have not zoomed into any region yet — every "
        f"view so far was downscaled, and small-object details are lost "
        f"in them. The original image is {width}x{height} pixels. Display "
        f"it with a coordinate grid, locate the target, crop a tight box "
        f"around it with image_clue_0.crop((x1, y1, x2, y2)), and check "
        f"the crop before answering.</interpreter>\n"
    )


def nocrop_steer_challenger_text(width: int, height: int) -> str:
    """The no-crop commit steer, MCQ-authoring wording (challenger variant).

    Unlike the solver's ``nocrop_steer_text`` this fires even with ZERO code
    turns: authoring a question without any inspection is exactly the
    degenerate behavior the regime exists to prevent (a solver may
    legitimately answer an easy question directly — a challenger may not).
    """
    return (
        f"<interpreter>You have not zoomed into any region yet — every "
        f"view so far was downscaled, and small-object details are lost "
        f"in them. The original image is {width}x{height} pixels. Display "
        f"it with a coordinate grid, locate an interesting detail, crop a "
        f"tight box around it with image_clue_0.crop((x1, y1, x2, y2)), and "
        f"check the crop before authoring the question.</interpreter>\n"
    )


def force_commit_nudge_free(question: str) -> str:
    """The open-ended/math counterpart of ``force_commit_nudge``.

    Same stop-coding re-ask, but the commit format is a boxed VALUE (no
    option-letter wording, no first-impression prior — both MCQ-specific).
    Used by the standalone benchmark eval (``eval/``) on free-form questions.
    """
    return (
        "Stop — do NOT write any more code. Based on everything you have observed "
        "so far, answer the ORIGINAL question directly right now.\n\n"
        f"Original question: {question}\n\n"
        "Reply immediately with your best answer in the format:\n"
        "<answer>\n\\boxed{...}\n</answer>\n"
        "If you are unsure, give your best guess."
    )


FIRST_IMPRESSION_SUFFIX = (
    "\nAnswer immediately with only the option "
    "letter in parentheses, e.g. (A). No explanation."
)
_FIRST_IMPRESSION_LETTER_RE = re.compile(r"\(?\b([A-Z])\b\)?")


def parse_first_impression(text: str) -> str | None:
    m = _FIRST_IMPRESSION_LETTER_RE.search(text.strip())
    return m.group(1) if m else None


def force_commit_nudge(question: str, prior: str | None = None) -> str:
    """Re-ask the original question directly with best-guess license.

    A bare "stop coding" nudge is ignored by the model (it emits another code
    block); re-asking the question as a fresh instruction reliably produces a
    boxed letter. ``prior`` (a first-impression letter captured before tool
    use) counters over-skepticism: failed crops talk the model out of correct
    first impressions.
    """
    prior_line = (
        f"\nBefore you began inspecting, your first-impression answer was ({prior}). "
        "Treat it as a strong prior — only override it if your inspections gave "
        "you clear evidence against it."
        if prior else ""
    )
    return (
        "Stop — do NOT write any more code. Based on everything you have observed "
        "so far, answer the ORIGINAL question directly right now.\n\n"
        f"Original question: {question}\n\n"
        "Reply immediately with your best answer in the format:\n"
        "<answer>\n\\boxed{(X)}\n</answer>\n"
        "where X is one of the option letters. If you are unsure, give your best "
        "guess based on your first impression of the image — the object IS in the "
        f"image somewhere.{prior_line}"
    )


# --- per-episode session --------------------------------------------------------

# Guard decisions (check()'s first return element):
#   "execute" — run the code and render feedback
#   "steer"   — skip execution; feed the returned message instead
#   "stop"    — loop detected / budget exhausted; end the episode (training)
#               or force-commit (HTTP client)
EXECUTE, STEER, STOP = "execute", "steer", "stop"


class PyvisionSession:
    """Per-episode pyvision state: sandbox + image_clue injection + guards.

    Wraps an unmodified :class:`EpisodeSandbox` (persistent namespace,
    ``image_clue_0`` pre-injected, ``plt.show()`` capture). Returned figures
    are advertised as ``image_clue_1..N`` and injected into the namespace via
    a base64 prelude prepended to the next executed snippet — the reference
    harness tags figures but never injects them, which loops the 4B model on
    NameErrors without this.

    ``strict_reference=True`` drops every tolerance shim and keeps ONLY what
    the reference PyVision-RL harness observes (references/pyvison-rl
    safe_persis_shared_vis_python_exe.py + vis_inference_demo_gpt.py):
    figures are advertised in the feedback text but NEVER injected (the
    reference's own injection loop is commented out — ``image_clue_1``
    NameErrors surface as ``<interpreter>Error:``), and the guard chain is
    disabled (no dup/gridless/full-display steers, no no-crop commit steer).
    The code-turn budget still STOPs the episode — the reference demo loops
    unbounded, but RL rollouts need a cap; on cap the episode simply ends
    and the reward prices it. The figure transport is also faithful: figures
    are the reference's raw savefig PNG bytes, full resolution, uncapped (no
    1024px thumbnail, no ``max_figures``, no JPEG re-encode on the wire).
    Use for harness-faithful training: the shims rescue mistakes the reward
    should punish, and policies trained under them co-adapt to the
    scaffolding (measured 2026-08-30: a shim-trained solver scores 0.188
    under the original harness vs 0.829 under ours).
    """

    def __init__(
        self,
        pil_img: Image.Image,
        *,
        timeout: float | None = None,
        max_output_chars: int = 2000,
        max_figures: int = 4,
        max_code_turns: int = 8,
        max_workers: int = 64,
        strict_reference: bool = False,
        official_reference: bool = False,
        max_images: int = 50,
        image_cap: bool | None = None,
    ) -> None:
        # official_reference (released PyVision-RL-Eval protocol) implies the
        # strict shim-off chain plus: 300s sandbox timeout, permissive imports
        # (no allowlist), official error text, and — by default — the
        # image-count episode cap (official --max_images 50: abort when
        # image_clue_idx >= max_images - 1) INSTEAD of the code-turn budget.
        # image_cap=False keeps the official wire/sandbox but the code-turn
        # budget (the challenger hybrid: official wire, strict 8-turn budget).
        # timeout: None = auto (300 official / 30 otherwise); explicit wins.
        if image_cap is None:
            image_cap = official_reference
        if official_reference:
            strict_reference = True
            if timeout is None:
                timeout = 300.0
        if timeout is None:
            timeout = 30.0
        self._sandbox = EpisodeSandbox(
            pil_img, timeout=timeout,
            max_output_chars=max_output_chars, max_figures=max_figures,
            max_workers=max_workers, strict_reference=strict_reference,
            permissive_imports=official_reference,
            official_errors=official_reference,
        )
        self.width, self.height = pil_img.size
        self.max_code_turns = max_code_turns
        self.strict_reference = strict_reference
        self.official_reference = official_reference
        self.max_images = max_images
        self.image_cap = image_cap
        self._pending: list[tuple[str, str]] = []  # (name, jpeg b64) to inject
        self._last_fig_b64s: list[str] = []  # raw savefig PNG b64s, last run
        self.image_clue_idx = 1
        # guard state (harness parity)
        self.seen_codes: set[str] = set()
        self.consecutive_dups = 0
        self.gridless_displays = 0
        self.full_displays = 0
        self.full_display_steers = 0
        self.did_crop = False
        self.nocrop_steered = False
        self.code_execs = 0

    # -- guards (harness run_pyvision_episode ordering, minus generations) --
    def check(self, code: str) -> tuple[str, str | None]:
        """Guard chain for a code turn. Returns ``(decision, message)``."""
        if self.strict_reference:
            # Reference fidelity: no loop guards — duplicate/aimless code
            # simply burns the budget. The cap still applies (the reference
            # demo loops unbounded; RL rollouts cannot) — EXCEPT when the
            # image cap is active (official default), where the episode is
            # capped by the image count instead (checked by the caller after
            # feedback: image_clue_idx >= max_images - 1 aborts the episode,
            # official semantics).
            if _did_crop(code):
                self.did_crop = True
            self.code_execs += 1
            if not self.image_cap and self.code_execs > self.max_code_turns:
                return STOP, "code budget exhausted"
            return EXECUTE, None
        if code in self.seen_codes:
            # Re-running identical code wastes the budget (observed: full-image
            # redisplay loops). Steer ONCE; a second consecutive duplicate means
            # greedy decoding is stuck (same context → same code → same steer →
            # same code…), so stop.
            self.consecutive_dups += 1
            if self.consecutive_dups >= 2:
                return STOP, "dup loop detected"
            return STEER, dup_steer_text(self.width, self.height)
        self.consecutive_dups = 0
        self.seen_codes.add(code)

        if _is_gridless_full_display(code):
            # Gridless full redisplays carry no new information (the returned
            # figure is thumbnailed to 1024px — lower res than the prompt
            # image). Allow one overview; then steer; then stop.
            self.gridless_displays += 1
            if self.gridless_displays > 2:
                return STOP, "gridless redisplay loop"
            if self.gridless_displays > 1:
                return STEER, gridless_steer_text(self.width, self.height)

        if _is_full_display(code):
            # Overviews (grid or not) beyond two are the model re-orienting
            # instead of cropping — they burn the code budget crops need
            # (62/191 harness episodes exhausted it this way).
            self.full_displays += 1
            if self.full_displays > 2:
                self.full_display_steers += 1
                if self.full_display_steers >= 2:
                    return STOP, "full-display loop"
                return STEER, full_display_steer_text(self.width, self.height)

        if _did_crop(code):
            self.did_crop = True
        self.code_execs += 1
        if self.code_execs > self.max_code_turns:
            return STOP, "code budget exhausted"
        return EXECUTE, None

    def check_no_code(self) -> str | None:
        """One-time steer when the model tries to answer after only full-image
        (downscaled) views. None => let the turn commit."""
        if self.strict_reference:
            return None
        if not self.did_crop and self.code_execs > 0 and not self.nocrop_steered:
            self.nocrop_steered = True
            return nocrop_steer_text(self.width, self.height)
        return None

    def check_commit_challenger(self) -> str | None:
        """One-time steer when the CHALLENGER tries to finalize without having
        cropped — fires even with zero code turns (inspection is mandatory for
        question authoring). None => let the turn commit."""
        if self.strict_reference:
            return None
        if not self.did_crop and not self.nocrop_steered:
            self.nocrop_steered = True
            return nocrop_steer_challenger_text(self.width, self.height)
        return None

    # -- execution --
    def _with_prelude(self, code: str) -> str:
        if not self._pending:
            return code
        prelude = [
            "import base64 as _b64, io as _io",
            "from PIL import Image as _PILImg",
        ]
        for name, b64 in self._pending:
            prelude.append(
                f"{name} = _PILImg.open(_io.BytesIO(_b64.b64decode('{b64}'))).convert('RGB')"
            )
        self._pending = []
        return "\n".join(prelude) + "\n" + code

    def run(self, code: str):
        """Sync execute (engine path). Returns ``(stdout, pil_figs, error)``;
        may raise :class:`SandboxPoolBusy`."""
        result = self._sandbox.run(self._with_prelude(code))
        self._last_fig_b64s = result.get("figure_b64s", [])
        return result["stdout"], result["images"], result["error"]

    async def arun(self, code: str):
        """Async execute (HTTP client path); retries SandboxPoolBusy on the
        event loop without holding an executor thread. Returns
        ``(stdout, pil_figs, error)``."""
        import asyncio

        snippet = self._with_prelude(code)  # consume pending injections once
        waited = 0.0
        while True:
            try:
                result = await asyncio.to_thread(self._sandbox.run, snippet)
                self._last_fig_b64s = result.get("figure_b64s", [])
                return result["stdout"], result["images"], result["error"]
            except SandboxPoolBusy:
                if waited >= 150.0:
                    return "", [], (
                        "The code sandbox pool stayed busy; this call was skipped. "
                        "Retry your code."
                    )
                await asyncio.sleep(1.0)
                waited += 1.0

    def over_image_cap(self) -> bool:
        """Official image-count episode cap: abort when the next figure index
        would reach ``max_images - 1`` (vis_inference_demo_gpt.py:
        ``if image_clue_idx >= max_images - 1: return None, None``)."""
        return self.image_clue_idx >= self.max_images - 1

    # -- feedback rendering --
    def render_feedback(
        self, stdout: str, pil_figs: list[Image.Image], error: str | None
    ) -> list[tuple[str, Any]]:
        """The ``<interpreter>`` feedback as ordered parts: ``("text", str)`` /
        ``("image", PIL.Image)``. Also advertises the figures for injection
        into the next executed snippet. Engine and client each map the parts
        onto their own message shapes.

        In ``strict_reference`` mode the image value is instead a
        ``(PIL.Image, png_b64)`` pair carrying the raw savefig PNG bytes, so
        the HTTP path can put the reference harness's exact figure bytes on
        the wire (no JPEG re-encode, no thumbnail).

        ``official_reference`` renders the RELEASED toolkit's wire format
        (vis_inference_demo_gpt.py update_messages_with_execute_content):
        a ``<tool_response>`` wrapper, empty sections omitted, error text
        ``Error: {msg}`` (400-char head/tail), no figure injection.
        """
        if self.official_reference:
            return self._render_feedback_official(stdout, pil_figs, error)
        if error is not None:
            return [("text", f"<interpreter>Error:\n{error}</interpreter>\n")]
        text_result = truncate_ref(stdout) if stdout else "None"
        parts: list[tuple[str, Any]] = [
            ("text", f"<interpreter>\nText Result:\n{text_result}\nImage Result:\n")
        ]
        if pil_figs:
            fig_b64s = getattr(self, "_last_fig_b64s", [])
            for i, fig in enumerate(pil_figs):
                # Strict reference mode advertises the tag (the reference
                # feedback text does) but never queues the namespace
                # injection (the reference's own injection is commented
                # out) — referencing image_clue_1 then NameErrors, which is
                # the mistake signal strict mode exists to preserve.
                if not self.strict_reference:
                    self._pending.append((f"image_clue_{self.image_clue_idx}", pil_to_jpeg_b64(fig)))
                parts.append(("text", f"<image_clue_{self.image_clue_idx}>"))
                b64 = fig_b64s[i] if i < len(fig_b64s) else None
                if self.strict_reference and b64 is not None:
                    parts.append(("image", (fig, b64)))
                else:
                    parts.append(("image", fig))
                parts.append(("text", f"</image_clue_{self.image_clue_idx}>"))
                self.image_clue_idx += 1
        else:
            parts.append(("text", "None"))
        parts.append(("text", "</interpreter>\n"))
        return parts

    def _render_feedback_official(
        self, stdout: str, pil_figs: list[Image.Image], error: str | None
    ) -> list[tuple[str, Any]]:
        """Byte-faithful port of the released toolkit's feedback assembly
        (vis_inference_demo_gpt.py:540-575). Figures stay raw savefig PNG
        (strict transport); the official ``data:image/jpeg`` mislabel is a
        transport no-op we do not reproduce."""
        if error is not None:
            return [("text", f"<tool_response>\n<interpreter>{error}</interpreter>\n\n</tool_response>")]
        text_result = truncate_ref(stdout) if stdout else "None"
        parts: list[tuple[str, Any]] = []
        if pil_figs:
            if stdout:
                parts.append(("text", f"<tool_response>\n<interpreter>\nText Result:\n{text_result}\nImage Result:\n"))
            else:
                parts.append(("text", "<tool_response>\n<interpreter>\nImage Result:\n"))
            fig_b64s = getattr(self, "_last_fig_b64s", [])
            for i, fig in enumerate(pil_figs):
                # Official advertises the tag but never injects (its injection
                # loop is commented out) — same as strict_reference.
                parts.append(("text", f"<image_clue_{self.image_clue_idx}>"))
                b64 = fig_b64s[i] if i < len(fig_b64s) else None
                if b64 is not None:
                    parts.append(("image", (fig, b64)))
                else:
                    parts.append(("image", fig))
                parts.append(("text", f"</image_clue_{self.image_clue_idx}>"))
                self.image_clue_idx += 1
            parts.append(("text", "</interpreter>\n\n</tool_response>"))
        else:
            parts.append(("text", f"<tool_response>\n<interpreter>\nText Result:\n{text_result}\n</interpreter>\n\n</tool_response>"))
        return parts

    def close(self) -> None:
        self._sandbox.close()


def parts_to_http_content(parts: list[tuple[str, Any]]) -> list[dict]:
    """Map render_feedback parts onto OpenAI chat-content blocks.

    Strict-reference ``("image", (pil, png_b64))`` parts go on the wire as
    the reference harness's own savefig PNG bytes. The URL is correctly
    labeled ``image/png`` — the reference mislabels its PNG bytes as
    ``data:image/jpeg`` (``vis_inference_demo_gpt.py``), which is a transport
    no-op: the label never enters the prompt and decoders sniff magic bytes.
    """
    content: list[dict] = []
    for kind, val in parts:
        if kind == "text":
            content.append({"type": "text", "text": val})
        elif isinstance(val, tuple):
            _, png_b64 = val
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{png_b64}"},
            })
        else:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{pil_to_jpeg_b64(val)}"},
            })
    return content


# --- rollout-engine tool ---------------------------------------------------------

@register_tool
class PyvisionCodeTool(Tool):
    """``pyvision_code``: the pyvision code regime on the rollout engine.

    No ``default_spec``: the pyvision prompt instructs ``<code>`` blocks in
    natural language — there is no JSON tool spec to bake into prompts.
    """

    name = "pyvision_code"
    default_spec = ""

    def __init__(self, timeout: float | None = None, max_output_chars: int = 2000,
                 max_figures: int = 4, max_code_turns: int = 8,
                 max_workers: int = 64, strict_reference: bool = False,
                 official_reference: bool = False, max_images: int = 50,
                 image_cap: bool | None = None, max_figure_edge: int | None = None,
                 **params: Any) -> None:
        self.timeout = timeout
        self.max_output_chars = max_output_chars
        self.max_figures = max_figures
        self.max_code_turns = max_code_turns
        self.max_workers = max_workers
        self.strict_reference = strict_reference
        self.official_reference = official_reference
        self.max_images = max_images
        # None = auto (official -> image-count cap, else code-turn budget);
        # False = official wire/sandbox with the code-turn budget kept
        # (the challenger hybrid).
        self.image_cap = image_cap
        # TRAINING-engine-only figure resolution cap (None = uncapped raw
        # transport). Official episodes carry up to max_images raw savefig
        # figures; dpi-inflated figures (5000+ px from a 1536-edge source)
        # OOM the trainer's vision tower (measured 2026-09-09: a 24.78 GiB
        # norm1 alloc, ~5.1M patches in ONE sample). The HTTP eval path
        # (parts_to_http_content) is untouched — raw full-res stands there.
        self.max_figure_edge = max_figure_edge
        self._sessions: dict[str, PyvisionSession] = {}

    def parse_calls(self, text: str) -> list[dict]:
        """The turn's ``<code>`` block, if any (at most one per turn).

        Official mode uses the released toolkit's rule: the LAST ```python
        block of the whole turn."""
        extract = extract_code_block_official if self.official_reference else extract_code_block
        code = extract(text)
        return [{"code": code}] if code else []

    def session_for(self, ctx: ToolContext) -> PyvisionSession:
        session = self._sessions.get(ctx.episode_key)
        if session is None:
            session = PyvisionSession(
                ctx.image,
                timeout=self.timeout,
                max_output_chars=self.max_output_chars,
                max_figures=self.max_figures,
                max_code_turns=self.max_code_turns,
                max_workers=self.max_workers,
                strict_reference=self.strict_reference,
                official_reference=self.official_reference,
                max_images=self.max_images,
                image_cap=self.image_cap,
            )
            self._sessions[ctx.episode_key] = session
        return session

    def guard_check(self, code: str, ctx: ToolContext) -> tuple[str, str | None]:
        """The agent's intercept hook: guard decision for this code turn."""
        return self.session_for(ctx).check(code)

    def execute(self, arguments: dict, ctx: ToolContext) -> Observation:
        """Run the code; errors come back as ``<interpreter>`` error text."""
        session = self.session_for(ctx)
        try:
            stdout, pil_figs, error = session.run(arguments["code"])
        except SandboxPoolBusy as e:
            stdout, pil_figs, error = "", [], (
                f"{e}. The sandbox pool is temporarily busy; "
                f"please retry your code on the next turn."
            )
        parts = session.render_feedback(stdout, pil_figs, error)
        blocks: list[dict] = []
        images: list[Image.Image] = []
        for kind, val in parts:
            if kind == "text":
                blocks.append({"type": "text", "text": val})
            else:
                # strict mode carries (pil, png_b64); the engine feeds PIL
                # straight to the processor, so the raw bytes aren't needed
                pil = val[0] if isinstance(val, tuple) else val
                if self.max_figure_edge is not None and (
                    pil.width > self.max_figure_edge or pil.height > self.max_figure_edge
                ):
                    pil = pil.copy()
                    pil.thumbnail((self.max_figure_edge, self.max_figure_edge))
                blocks.append({"type": "image", "image": pil})
                images.append(pil)
        return Observation(blocks=blocks, images=images)

    def render_blocks(self, obs: Observation) -> list[dict]:
        return obs.blocks

    def close(self, ctx: ToolContext) -> None:
        """Terminate the episode's sandbox process (engine finally-hook)."""
        session = self._sessions.pop(ctx.episode_key, None)
        if session is not None:
            try:
                session.close()
            except Exception:  # noqa: BLE001 - close must never raise
                logger.warning("pyvision_code: sandbox close failed", exc_info=True)


__all__ = [
    "EXECUTE",
    "STEER",
    "STOP",
    "FIRST_IMPRESSION_SUFFIX",
    "PyvisionCodeTool",
    "PyvisionSession",
    "dup_steer_text",
    "extract_code_block",
    "extract_code_block_official",
    "force_commit_nudge",
    "full_display_steer_text",
    "gridless_steer_text",
    "nocrop_steer_challenger_text",
    "nocrop_steer_text",
    "parse_first_impression",
    "parts_to_http_content",
    "truncate_ref",
]
