"""PyVision-RL-style visual-agent harness on the sglang native ``/generate`` API.

A standalone, faithful re-implementation of the reference harness
(``references/pyvison-rl/vis_inference_demo_gpt.py`` +
``references/pyvison-rl/prompt_template_vis.json``) for Qwen3-VL served by
sglang, built to diagnose why the v2 ``code_interpreter`` regime underperforms
training-free on V*.

Three episode modes:

- ``pyvision``  — the reference regime verbatim: ``vistool_with_img_info_v2``
  prompt (single user message, no system), image wrapped in
  ``<image_clue_0>`` tags with width/height stated, code in
  ``<code>```python ... ```</code>`` blocks (generation stopped at
  ``</code>``), feedback as a user-role ``<interpreter>`` message with
  ``Text Result:`` / ``Image Result:`` sections and ``<image_clue_N>``-tagged
  figures, final answer ``<answer>\\boxed{...}</answer>``.
- ``direct``    — the reference ``no_tool`` prompt (CoT, boxed answer).
- ``current``   — today's v2 code-mode regime (``_SOLVER_SYSTEM_CODE`` system
  prompt, ``<tool_call>`` JSON, ``<tool_response>`` feedback), replicating
  ``client.py:_solve_code`` so all three can be compared in one runner.

Execution reuses the v2 ``EpisodeSandbox`` (itself a port of the reference
``safe_persis_shared_vis_python_exe.py``: persistent per-episode namespace,
``image_clue_0`` pre-injected, ``plt.show()`` capture), and figure/stdout
feedback goes through ``arun_code_feedback`` exactly like the v2 HTTP path.

Prompt rendering is manual but matches
``pretrained_models/Qwen3-VL-4B-Instruct/chat_template.json`` byte-for-byte
for the restricted content used here (text + image parts, no videos, no
``tools`` key, optional leading system message).
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from examples.marvo.mcq import extract_answer_span, extract_mc_letter
from examples.marvo.tools.code_interpreter import (
    CodeInterpreterTool,
    arun_code_feedback,
)
from examples.marvo.tools.sandbox import EpisodeSandbox, SandboxPoolBusy

logger = logging.getLogger(__name__)

PROMPT_TEMPLATE_JSON = (
    Path(__file__).resolve().parents[1] / "references" / "pyvison-rl" / "prompt_template_vis.json"
)

VISTOOL_PROMPT_KEY = "vistool_with_img_info_v2"  # forced for single-image tool use (reference :470)
NO_TOOL_PROMPT_KEY = "no_tool"

# Training-free grounding scaffold appended to the reference prompt
# (--grounding-hint). Failure analysis on V* showed the 4B model cannot map
# "where the object is in the displayed view" to crop pixel coordinates: it
# redisplays the full image (thumbnailed to 1024px — LOWER res than the
# prompt image) and guesses boxes. Teaching the grid-display idiom makes
# every display carry coordinate information the model can read off.
GROUNDING_HINT = """
When you need to locate something in the image, follow this workflow:
1. Display the FULL image WITH coordinate axes and a grid (do NOT call plt.axis('off')):
```python
import matplotlib.pyplot as plt
plt.figure(figsize=(12, 8))
plt.imshow(image_clue_0)
plt.xticks(range(0, image_clue_0.size[0] + 1, 200))
plt.yticks(range(0, image_clue_0.size[1] + 1, 200))
plt.grid(color='red', linewidth=0.5)
plt.show()
```
2. Read the target's approximate pixel coordinates from the axes in the returned figure.
3. Crop a generous box around the target (`crop = image_clue_0.crop((x1, y1, x2, y2))`), display the crop the same way (with axes), and refine with a tighter crop if needed.
Never re-display a view you have already seen; every display should either be a grid overview or a NEW crop.
The object asked about IS present somewhere in the image. If your crops do not contain it, go back to the grid overview and pick a different region — never conclude the object is absent."""


# Tolerant boxed-letter extraction (harness-local; v2 mcq.py stays pinned).
# Handles \boxed{'D'}, \boxed{(A) white}, \boxed{D}; skips \boxed{\text{...}}.
_BOXED_LETTER_RE = re.compile(r"\\?boxed\{\s*['\"(]?\s*([A-Za-z])\b")
_OPTION_TOKEN_RE = re.compile(r"\(?([A-Z])(?:[\.\):]|(?=\s))\s*")
_BOXED_CONTENT_RE = re.compile(r"\\?boxed\{(.*)\}", re.S)


def _parse_options(question: str) -> dict[str, str]:
    """Option letter -> text, tolerant of ``A.``, ``(A)``, ``A:``, ``A text``,
    one-per-line or inline (``(A) x (B) y``) layouts.

    Only accept sequences starting at A and running consecutively (>=2), so
    prose sentences starting with a capital letter aren't parsed as options.
    """
    matches = list(_OPTION_TOKEN_RE.finditer(question))
    best: dict[str, str] = {}
    for i, m in enumerate(matches):
        if m.group(1) != "A":
            continue
        found: dict[str, str] = {}
        j = i
        while j < len(matches) and matches[j].group(1) == chr(ord("A") + len(found)):
            end = matches[j + 1].start() if j + 1 < len(matches) else len(question)
            text = question[matches[j].end():end].strip()
            text = re.split(r"\n\s*\n|Answer with|Select from", text)[0].strip()
            if not text or len(text) > 200:
                break
            found[matches[j].group(1)] = text
            j += 1
        if len(found) > len(best):
            best = found
    return best if len(best) >= 2 else {}


def extract_letter(answer_span: str) -> str | None:
    for m in _BOXED_LETTER_RE.finditer(answer_span):
        if answer_span[max(0, m.start() - 6):m.start()].endswith("\\text{"):
            continue
        return m.group(1).upper()
    return extract_mc_letter(answer_span)


_LATEX_JUNK_RE = re.compile(
    r"\\text\{[^{}]*\}|\\mathrm\{[^{}]*\}|\^\{\\?circ\}|\^\\?circ|\\circ|\\%|\\\$|\$|\\~|~|\\,"
)


def _norm_option(s: str) -> str:
    s = _LATEX_JUNK_RE.sub(" ", s)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def extract_letter_with_options(answer_span: str, question: str) -> str | None:
    """``extract_letter`` + option-content matching.

    On RealWorldQA (options are full sentences/values, e.g. ``A. Yes`` or
    ``B. 30``) the model often boxes the CONTENT (``\\boxed{30}``) instead of
    the letter — 37/438 episodes there. Match the boxed content against the
    option texts parsed from the question (exact for digits, exact-then-
    containment for text).
    """
    letter = extract_letter(answer_span)
    if letter is not None:
        return letter
    m = _BOXED_CONTENT_RE.search(answer_span)
    if not m:
        return None
    nb = _norm_option(m.group(1).strip().strip("'\"").rstrip("."))
    if not nb:
        return None
    normed = {L: _norm_option(t) for L, t in _parse_options(question).items()}
    if nb.isdigit():  # digits: exact only ("2" must not match "25")
        for L, nt in normed.items():
            if nt == nb:
                return L
        return None
    for L, nt in normed.items():
        if nt == nb:
            return L
    if len(nb) >= 3:
        for L, nt in normed.items():
            if nt and (nb in nt or (len(nt) >= 3 and nt in nb)):
                return L
    return None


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


def load_prompt_templates(path: Path = PROMPT_TEMPLATE_JSON) -> dict[str, str]:
    with open(path) as f:
        return json.load(f)


# --- chat rendering (Qwen3-VL template, restricted subset) ---------------------

class Chat:
    """Ordered (role, parts) log rendering to Qwen3-VL ``/generate`` text.

    Parts are ``("text", str)`` or ``("image", data_uri)``. Images render as
    ``<|vision_start|><|image_pad|><|vision_end|>`` and their data URIs are
    collected in order for the request's ``image_data`` field.
    """

    def __init__(self) -> None:
        self.turns: list[tuple[str, list[tuple[str, str]]]] = []

    def add(self, role: str, *parts: tuple[str, str]) -> None:
        self.turns.append((role, list(parts)))

    def render(self) -> tuple[str, list[str]]:
        out: list[str] = []
        images: list[str] = []
        for role, parts in self.turns:
            out.append(f"<|im_start|>{role}\n")
            for kind, val in parts:
                if kind == "image":
                    out.append("<|vision_start|><|image_pad|><|vision_end|>")
                    images.append(val)
                else:
                    out.append(val)
            out.append("<|im_end|>\n")
        out.append("<|im_start|>assistant\n")
        return "".join(out), images


# --- sglang native /generate ----------------------------------------------------

async def generate(
    client: httpx.AsyncClient,
    api_url: str,
    chat: Chat,
    *,
    max_new_tokens: int,
    temperature: float,
    stop: list[str] | None = None,
    repetition_penalty: float | None = None,
) -> tuple[str, dict]:
    text, images = chat.render()
    sampling: dict = {"max_new_tokens": max_new_tokens, "temperature": temperature}
    if stop:
        sampling["stop"] = stop
    if repetition_penalty:
        sampling["repetition_penalty"] = repetition_penalty
    payload: dict = {"text": text, "sampling_params": sampling}
    if images:
        payload["image_data"] = images
    # The dev server occasionally 502s/restarts under multimodal load; the API
    # is stateless (full context resent each call) so retrying is safe.
    last_err: Exception | None = None
    for attempt in range(6):
        try:
            resp = await client.post(f"{api_url}/generate", json=payload, timeout=600)
            resp.raise_for_status()
            data = resp.json()
            return data["text"], data["meta_info"].get("finish_reason", {})
        except (httpx.HTTPStatusError, httpx.TransportError) as e:
            last_err = e
            wait = min(5 * 2 ** attempt, 60)
            logger.warning("/generate attempt %d failed (%s); retrying in %ds", attempt + 1, e, wait)
            await asyncio.sleep(wait)
    raise last_err  # type: ignore[misc]


# --- helpers ---------------------------------------------------------------------

def image_to_data_uri(raw_bytes: bytes, mime: str = "image/jpeg") -> str:
    return f"data:{mime};base64," + base64.b64encode(raw_bytes).decode()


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


@dataclass
class EpisodeResult:
    pred_letter: str | None
    final_text: str
    status: str                    # "success" | "no_format" | "error"
    num_turns: int = 1
    num_code_execs: int = 0
    trace: list[dict] = field(default_factory=list)
    error: str | None = None


class InjectingSandbox:
    """``EpisodeSandbox`` wrapper that makes ``<image_clue_N>`` tags real.

    The reference harness tags feedback figures ``<image_clue_1>``,
    ``<image_clue_2>``, ... but never injects them into the sandbox — the
    model then does ``Image.open(image_clue_1)`` / ``plt.imshow(image_clue_2)``
    and NameErrors (observed loop failure on Qwen3-VL-4B). This wrapper
    prepends a base64 decode prelude to the *next* executed snippet so every
    advertised ``image_clue_N`` exists as a PIL Image; the model can chain
    crops (zoom into a zoom). No changes to the v2 sandbox itself.
    """

    def __init__(self, pil_img: Image.Image, *, timeout: float = 30.0) -> None:
        self._sb = EpisodeSandbox(pil_img, timeout=timeout)
        self._pending: list[tuple[str, str]] = []

    def advertise(self, fig_b64s: list[str], start_idx: int) -> None:
        for i, b64 in enumerate(fig_b64s):
            self._pending.append((f"image_clue_{start_idx + i}", b64))

    async def run(self, code: str):
        if self._pending:
            prelude = [
                "import base64 as _b64, io as _io",
                "from PIL import Image as _PILImg",
            ]
            for name, b64 in self._pending:
                prelude.append(
                    f"{name} = _PILImg.open(_io.BytesIO(_b64.b64decode('{b64}'))).convert('RGB')"
                )
            code = "\n".join(prelude) + "\n" + code
            self._pending = []
        return await arun_code_feedback(self._sb, code)

    def close(self) -> None:
        self._sb.close()


# --- pyvision mode (reference-faithful) -------------------------------------------

async def _force_commit(
    client: httpx.AsyncClient,
    api_url: str,
    chat: Chat,
    *,
    question: str,
    max_new_tokens: int,
    temperature: float,
    repetition_penalty: float | None,
    trace: list[dict],
    prior: str | None = None,
) -> str:
    """Re-ask the original question directly and return the commit text.

    A bare "stop coding" nudge is ignored by the model (it emits another code
    block); re-asking the question as a fresh instruction with best-guess
    license reliably produces a boxed letter. ``prior`` (a first-impression
    letter captured before tool use) counters over-skepticism: failed crops
    talk the model out of correct first impressions.
    """
    prior_line = (
        f"\nBefore you began inspecting, your first-impression answer was ({prior}). "
        "Treat it as a strong prior — only override it if your inspections gave "
        "you clear evidence against it."
        if prior else ""
    )
    nudge = (
        "Stop — do NOT write any more code. Based on everything you have observed "
        "so far, answer the ORIGINAL question directly right now.\n\n"
        f"Original question: {question}\n\n"
        "Reply immediately with your best answer in the format:\n"
        "<answer>\n\\boxed{(X)}\n</answer>\n"
        "where X is one of the option letters. If you are unsure, give your best "
        "guess based on your first impression of the image — the object IS in the "
        f"image somewhere.{prior_line}"
    )
    chat.add("user", ("text", nudge))
    trace.append({"role": "user", "text": nudge, "nudge": True})
    text, finish = await generate(
        client, api_url, chat,
        max_new_tokens=max_new_tokens, temperature=temperature,
        stop=["<|im_end|>"], repetition_penalty=repetition_penalty,
    )
    chat.add("assistant", ("text", text))
    trace.append({"role": "assistant", "text": text, "finish": finish, "forced_final": True})
    return text


async def run_pyvision_episode(
    client: httpx.AsyncClient,
    api_url: str,
    *,
    question: str,
    image_uri: str,
    pil_img: Image.Image,
    templates: dict[str, str],
    temperature: float = 0.0,
    max_new_tokens: int = 4096,
    max_code_turns: int = 8,
    sandbox_timeout: float = 30.0,
    repetition_penalty: float | None = None,
    grounding_hint: bool = False,
    first_impression: bool = False,
) -> EpisodeResult:
    width, height = pil_img.size

    prior_letter: str | None = None
    if first_impression:
        # One cheap direct generation before tool use; surfaced only at
        # commit time as an anti-over-skepticism prior.
        prior_chat = Chat()
        prior_chat.add(
            "user", ("image", image_uri),
            ("text", question + "\nAnswer immediately with only the option "
                               "letter in parentheses, e.g. (A). No explanation."),
        )
        prior_text, _ = await generate(
            client, api_url, prior_chat,
            max_new_tokens=16, temperature=0.0, stop=["<|im_end|>"],
        )
        m = re.search(r"\(?\b([A-Z])\b\)?", prior_text.strip())
        if m:
            prior_letter = m.group(1)

    user_prompt = templates[VISTOOL_PROMPT_KEY].format(
        query=question, width=str(width), height=str(height)
    )
    if grounding_hint:
        user_prompt += "\n" + GROUNDING_HINT
    chat = Chat()
    chat.add(
        "user",
        ("text", "<image_clue_0>"),
        ("image", image_uri),
        ("text", "</image_clue_0>\n\n"),
        ("text", user_prompt),
    )
    trace: list[dict] = [
        {"role": "user", "text": f"<image_clue_0>[IMAGE]</image_clue_0>\n\n{user_prompt}"}
    ]

    sandbox = InjectingSandbox(pil_img, timeout=sandbox_timeout)
    image_clue_idx = 1
    code_execs = 0
    num_turns = 0
    final_text = ""
    seen_codes: set[str] = set()
    gridless_displays = 0
    full_displays = 0
    full_display_steers = 0
    consecutive_dups = 0
    did_crop = False
    nocrop_steered = False
    max_gens = 2 * max_code_turns + 4  # hard cap on model generations per episode
    try:
        while num_turns < max_gens:
            num_turns += 1
            text, finish = await generate(
                client, api_url, chat,
                max_new_tokens=max_new_tokens, temperature=temperature,
                stop=["</code>", "<|im_end|>"],
                repetition_penalty=repetition_penalty,
            )
            code = extract_code_block(text)
            if code is None:
                # No-crop commit steer: answering after only full-image views
                # means deciding on a DOWNSCALED figure — steer once.
                if not did_crop and code_execs > 0 and not nocrop_steered:
                    nocrop_steered = True
                    chat.add("assistant", ("text", text))
                    trace.append({"role": "assistant", "text": text, "finish": finish,
                                  "nocrop_steer": True})
                    steer_msg = (
                        f"<interpreter>You have not zoomed into any region yet — every "
                        f"view so far was downscaled, and small-object details are lost "
                        f"in them. The original image is {width}x{height} pixels. Display "
                        f"it with a coordinate grid, locate the target, crop a tight box "
                        f"around it with image_clue_0.crop((x1, y1, x2, y2)), and check "
                        f"the crop before answering.</interpreter>\n"
                    )
                    chat.add("user", ("text", steer_msg))
                    trace.append({"role": "user", "text": steer_msg, "dup_guard": True})
                    continue
                final_text = text
                chat.add("assistant", ("text", text))
                trace.append({"role": "assistant", "text": text, "finish": finish})
                break

            chat.add("assistant", ("text", text + "</code>\n"))
            trace.append({"role": "assistant", "text": text + "</code>", "code": code})

            # Duplicate-code guard: re-running identical code wastes the budget
            # (observed: full-image redisplay loops). Steer ONCE; a second
            # consecutive duplicate means greedy decoding is stuck (same
            # context → same code → same steer → same code…), so force-commit.
            if code in seen_codes:
                consecutive_dups += 1
                if consecutive_dups >= 2:
                    trace.append({"role": "harness", "text": "dup loop detected; forcing commit"})
                    final_text = await _force_commit(
                        client, api_url, chat, question=question,
                        max_new_tokens=max_new_tokens, temperature=temperature,
                        repetition_penalty=repetition_penalty, trace=trace,
                        prior=prior_letter,
                    )
                    num_turns += 1
                    break
                dup_msg = (
                    f"<interpreter>This exact code was already executed and produced the "
                    f"same output. Do NOT repeat it. Either crop a specific region — e.g. "
                    f"`crop = image_clue_0.crop((x1, y1, x2, y2))` with pixel coordinates "
                    f"(the original image is {width}x{height}) — then plt.show() the crop, "
                    f"or commit your final answer now.</interpreter>\n"
                )
                chat.add("user", ("text", dup_msg))
                trace.append({"role": "user", "text": dup_msg, "dup_guard": True})
                continue
            consecutive_dups = 0
            seen_codes.add(code)

            # Gridless-redisplay guard: re-showing the full image with no crop
            # and no grid carries no new information (the returned figure is
            # thumbnailed to 1024px — lower res than the prompt image). Allow
            # one overview; steer afterwards without spending execution budget.
            if _is_gridless_full_display(code):
                gridless_displays += 1
                if gridless_displays > 2:
                    trace.append({"role": "harness", "text": "gridless redisplay loop; forcing commit"})
                    final_text = await _force_commit(
                        client, api_url, chat, question=question,
                        max_new_tokens=max_new_tokens, temperature=temperature,
                        repetition_penalty=repetition_penalty, trace=trace,
                        prior=prior_letter,
                    )
                    num_turns += 1
                    break
                if gridless_displays > 1:
                    steer_msg = (
                        f"<interpreter>Re-displaying the whole image without a crop or a "
                        f"coordinate grid gives no new detail — the returned figure is "
                        f"downscaled and small objects are LOST. Instead: display the full "
                        f"image WITH `plt.xticks`/`plt.yticks`/`plt.grid(...)` to read off "
                        f"pixel coordinates, then `image_clue_0.crop((x1, y1, x2, y2))` a "
                        f"tight box around the target and display the crop. The original "
                        f"image is {width}x{height} pixels.</interpreter>\n"
                    )
                    chat.add("user", ("text", steer_msg))
                    trace.append({"role": "user", "text": steer_msg, "dup_guard": True})
                    continue

            # Full-display cap: overviews (grid or not) beyond two are the
            # model re-orienting instead of cropping — they burn the code
            # budget that crops need (62/191 episodes exhausted it this way).
            # Steer once without spending budget, then force-commit.
            if _is_full_display(code):
                full_displays += 1
                if full_displays > 2:
                    full_display_steers += 1
                    if full_display_steers >= 2:
                        trace.append({"role": "harness", "text": "full-display loop; forcing commit"})
                        final_text = await _force_commit(
                            client, api_url, chat, question=question,
                            max_new_tokens=max_new_tokens, temperature=temperature,
                            repetition_penalty=repetition_penalty, trace=trace,
                            prior=prior_letter,
                        )
                        num_turns += 1
                        break
                    steer_msg = (
                        f"<interpreter>You already have enough overviews of the full "
                        f"image. Do NOT display it again — crop a specific region with "
                        f"image_clue_0.crop((x1, y1, x2, y2)) using pixel coordinates "
                        f"(image: {width}x{height}) and examine the crop, or commit your "
                        f"final answer now.</interpreter>\n"
                    )
                    chat.add("user", ("text", steer_msg))
                    trace.append({"role": "user", "text": steer_msg, "dup_guard": True})
                    continue

            if ".crop(" in code or re.search(r"\w+\[\s*\d*\s*:", code):
                did_crop = True

            code_execs += 1
            if code_execs > max_code_turns:
                # Budget exhausted: re-ask the question directly (a bare
                # "stop coding" nudge is ignored — the model emits another
                # code block). The reference loops unbounded; we cap.
                final_text = await _force_commit(
                    client, api_url, chat, question=question,
                    max_new_tokens=max_new_tokens, temperature=temperature,
                    repetition_penalty=repetition_penalty, trace=trace,
                    prior=prior_letter,
                )
                num_turns += 1
                break

            stdout, fig_b64s, error = await sandbox.run(code)

            parts: list[tuple[str, str]] = []
            if error is not None:
                parts.append(("text", f"<interpreter>Error:\n{error}</interpreter>\n"))
                trace.append({"role": "user", "text": parts[0][1], "error": True})
            else:
                text_result = truncate_ref(stdout) if stdout else "None"
                parts.append(("text", f"<interpreter>\nText Result:\n{text_result}\nImage Result:\n"))
                fb_images = []
                if fig_b64s:
                    # Make the advertised tags real in the sandbox namespace.
                    sandbox.advertise(fig_b64s, image_clue_idx)
                    for b64 in fig_b64s:
                        parts.append(("text", f"<image_clue_{image_clue_idx}>"))
                        parts.append(("image", f"data:image/jpeg;base64,{b64}"))
                        parts.append(("text", f"</image_clue_{image_clue_idx}>"))
                        fb_images.append(image_clue_idx)
                        image_clue_idx += 1
                else:
                    parts.append(("text", "None"))
                parts.append(("text", "</interpreter>\n"))
                trace.append({
                    "role": "user",
                    "text": f"<interpreter>\nText Result:\n{text_result}\nImage Result:"
                            f"\n{fb_images if fb_images else 'None'}</interpreter>",
                    "stdout": stdout,
                })
            chat.add("user", *parts)
        if not final_text:
            # Generation cap hit without a commit: force the answer.
            final_text = await _force_commit(
                client, api_url, chat, question=question,
                max_new_tokens=max_new_tokens, temperature=temperature,
                repetition_penalty=repetition_penalty, trace=trace,
                prior=prior_letter,
            )
            num_turns += 1
    finally:
        sandbox.close()

    answer_span = extract_answer_span(final_text)
    letter = extract_letter_with_options(answer_span, question)
    status = "success" if letter is not None else "no_format"
    return EpisodeResult(
        pred_letter=letter, final_text=final_text, status=status,
        num_turns=num_turns, num_code_execs=code_execs, trace=trace,
    )


# --- direct mode (reference no_tool) ----------------------------------------------

async def run_direct_episode(
    client: httpx.AsyncClient,
    api_url: str,
    *,
    question: str,
    image_uri: str,
    templates: dict[str, str],
    temperature: float = 0.0,
    max_new_tokens: int = 4096,
) -> EpisodeResult:
    user_prompt = templates[NO_TOOL_PROMPT_KEY].format(query=question)
    chat = Chat()
    chat.add("user", ("image", image_uri), ("text", user_prompt))
    trace = [{"role": "user", "text": f"[IMAGE]{user_prompt}"}]
    text, finish = await generate(
        client, api_url, chat,
        max_new_tokens=max_new_tokens, temperature=temperature, stop=["<|im_end|>"],
    )
    trace.append({"role": "assistant", "text": text, "finish": finish})
    answer_span = extract_answer_span(text)
    letter = extract_mc_letter(answer_span)
    return EpisodeResult(
        pred_letter=letter, final_text=text,
        status="success" if letter is not None else "no_format",
        num_turns=1, trace=trace,
    )


# --- current v2 code-mode regime (for comparison) ----------------------------------
# Literal replication of client.py:_solve_code so the runner can score today's
# regime against the pyvision one on identical inputs. Prompt literals are
# imported (verbatim) rather than copied.

from examples.marvo.client import (  # noqa: E402
    CODE_CALL_RETRY,
    CODE_FINALIZE_NUDGE,
    DIRECT_ANSWER_TAIL,
    USER_PROMPT_CODE,
)
from examples.marvo.models import get_model  # noqa: E402
from examples.marvo.models.base import PROMPT_SOLVER_SYSTEM_CODE  # noqa: E402
from examples.marvo.tools.zoom_in import TOOL_CALL_START  # noqa: E402


async def run_current_episode(
    client: httpx.AsyncClient,
    api_url: str,
    *,
    question: str,
    image_uri: str,
    pil_img: Image.Image,
    temperature: float = 0.0,
    max_new_tokens: int = 4096,
    max_tool_turns: int = 10,
    sandbox_timeout: float = 30.0,
    repetition_penalty: float | None = None,
) -> EpisodeResult:
    plugin = get_model("qwen3_vl")
    system_prompt = plugin.prompt(PROMPT_SOLVER_SYSTEM_CODE)
    cleaned = question.replace(DIRECT_ANSWER_TAIL, "").strip()

    chat = Chat()
    chat.add("system", ("text", system_prompt))
    chat.add("user", ("image", image_uri), ("text", cleaned + USER_PROMPT_CODE))
    trace: list[dict] = [
        {"role": "system", "text": system_prompt},
        {"role": "user", "text": f"[IMAGE]{cleaned}{USER_PROMPT_CODE}"},
    ]

    tool = CodeInterpreterTool()
    sandbox = EpisodeSandbox(pil_img, timeout=sandbox_timeout)
    num_turns = 0
    tool_turns = 0
    final_text = ""
    try:
        for _ in range(max_tool_turns + 1):
            num_turns += 1
            text, finish = await generate(
                client, api_url, chat,
                max_new_tokens=max_new_tokens, temperature=temperature,
                stop=["<|im_end|>"], repetition_penalty=repetition_penalty,
            )
            trace.append({"role": "assistant", "text": text, "finish": finish})
            chat.add("assistant", ("text", text))

            if TOOL_CALL_START not in text:
                final_text = text
                break
            tool_turns += 1
            call = None
            try:
                call = tool.parse_first_call_lenient(text)
            except Exception as e:  # noqa: BLE001
                feedback_text = "<tool_response>" + CODE_CALL_RETRY.format(reason=e) + "</tool_response>"
                chat.add("user", ("text", feedback_text))
                trace.append({"role": "user", "text": feedback_text, "error": True})
                continue
            code = (call or {}).get("arguments", {}).get("code", "")
            if not code.strip():
                feedback_text = "<tool_response>" + CODE_CALL_RETRY.format(reason="empty code") + "</tool_response>"
                chat.add("user", ("text", feedback_text))
                trace.append({"role": "user", "text": feedback_text, "error": True})
                continue

            try:
                stdout, fig_b64s, error = await arun_code_feedback(sandbox, code)
            except SandboxPoolBusy as e:  # arun already retries; belt-and-braces
                stdout, fig_b64s, error = "", [], str(e)

            parts: list[tuple[str, str]] = [("text", "<tool_response>")]
            fb_desc = ["<tool_response>"]
            if error is not None:
                parts.append(("text", f"Error:\n{error}"))
                fb_desc.append(f"Error:\n{error}")
            else:
                if stdout:
                    parts.append(("text", stdout))
                    fb_desc.append(stdout)
                for b64 in fig_b64s:
                    parts.append(("image", f"data:image/jpeg;base64,{b64}"))
                if fig_b64s:
                    fb_desc.append(f"[{len(fig_b64s)} figure(s)]")
                if not stdout and not fig_b64s:
                    parts.append(("text", "(no output)"))
                    fb_desc.append("(no output)")
            if tool_turns >= max_tool_turns:
                parts.append(("text", CODE_FINALIZE_NUDGE))
                fb_desc.append(CODE_FINALIZE_NUDGE)
            else:
                parts.append(("text", USER_PROMPT_CODE))
            parts.append(("text", "</tool_response>"))
            fb_desc.append("</tool_response>")
            chat.add("user", *parts)
            trace.append({"role": "user", "text": "".join(fb_desc), "stdout": stdout})
        if not final_text:
            # Budget exhausted while still calling tools: one commit turn.
            num_turns += 1
            text, finish = await generate(
                client, api_url, chat,
                max_new_tokens=max_new_tokens, temperature=temperature,
                stop=["<|im_end|>"], repetition_penalty=repetition_penalty,
            )
            chat.add("assistant", ("text", text))
            trace.append({"role": "assistant", "text": text, "finish": finish,
                          "forced_final": True})
            final_text = text
    finally:
        sandbox.close()

    answer_span = extract_answer_span(final_text)
    letter = extract_mc_letter(answer_span)
    return EpisodeResult(
        pred_letter=letter, final_text=final_text,
        status="success" if letter is not None else "no_format",
        num_turns=num_turns, num_code_execs=tool_turns, trace=trace,
    )


__all__ = [
    "Chat",
    "EpisodeResult",
    "extract_code_block",
    "generate",
    "image_to_data_uri",
    "load_prompt_templates",
    "run_current_episode",
    "run_direct_episode",
    "run_pyvision_episode",
    "truncate_ref",
]
