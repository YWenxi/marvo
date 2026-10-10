"""Async client for a served Solver (OpenAI-compatible HTTP server).

Ported from ``examples/visual_rzero/exps/challenger_rl/solver_client.py``,
with the model-family plumbing replaced by ``ModelPlugin`` and the crop path
delegated to ``tools.ZoomInTool``. Used by:

  * the ``solver_scored`` reward (served Solver scores Challenger MCQs);
  * the collection pass (difficulty filter);
  * the eval phase.

Modes:
  * ``direct``   — single API call with the V*-style direct prompt;
  * ``tool``     — multi-turn ``image_zoom_in_tool`` loop over HTTP;
  * ``code``     — multi-turn ``code_interpreter`` loop over HTTP (PyVision-style;
    executes model-written Python in a per-solve EpisodeSandbox and feeds
    stdout + figures back).
  * ``pyvision`` — the reference PyVision-RL regime (single user message,
    ``<code>`` blocks, ``<interpreter>`` feedback with image_clue injection,
    guards + force-commit); see tools/pyvision_code.py.

The family-neutral prompt suffixes (``USER_PROMPT_TOOL`` / ``USER_PROMPT_DIRECT``
/ ``USER_PROMPT_CODE`` / ``INSTRUCTION_PROMPT_SYSTEM_DIRECT`` / ``DIRECT_ANSWER_TAIL``)
live here as the single source; the per-model tool system prompt comes from
the plugin.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from dataclasses import dataclass
from io import BytesIO

import httpx
import requests
from openai import AsyncOpenAI
from PIL import Image

from examples.marvo.mcq import (
    extract_answer_span,
    extract_mc_letter,
    extract_mc_letter_boxed,
)
from examples.marvo.models import get_model
from examples.marvo.models.base import (
    PROMPT_PYVISION_GROUNDING_HINT,
    PROMPT_SOLVER_USER_PYVISION,
    ModelPlugin,
)
from examples.marvo.tools.code_interpreter import (
    CodeInterpreterTool,
    arun_code_feedback,
)
from examples.marvo.tools.pyvision_code import (
    FIRST_IMPRESSION_SUFFIX,
    STOP,
    STEER,
    PyvisionSession,
    extract_code_block,
    extract_code_block_official,
    force_commit_nudge,
    force_commit_nudge_free,
    parse_first_impression,
    parts_to_http_content,
)
from examples.marvo.tools.sandbox import EpisodeSandbox
from examples.marvo.tools.zoom_in import TOOL_CALL_START, ZoomInTool

logger = logging.getLogger(__name__)

INSTRUCTION_PROMPT_SYSTEM_DIRECT = "You are a helpful assistant."

USER_PROMPT_TOOL = (
    "\nThink first, call **image_zoom_in_tool** if needed, then answer. "
    "Format strictly as:  <think>...</think>  <tool_call>...</tool_call> (if tools needed)  <answer>...</answer> "
)
USER_PROMPT_DIRECT = (
    "\nThink first, then select the correct answer from the options above. "
    "Format strictly as:  <think>...</think>  <answer>...</answer> "
)
# Open-ended/math counterpart of USER_PROMPT_DIRECT (no "options above"
# wording); used when the client's answer_kind is "free" (benchmark evals on
# MathVista/MathVerse/MathVision/ChartQA free-form questions).
USER_PROMPT_DIRECT_FREE = (
    "\nThink first, then answer the question. "
    "Format strictly as:  <think>...</think>  <answer>...</answer> "
)
# code_interpreter analog of USER_PROMPT_TOOL (NEW in v2, no v1 counterpart).
USER_PROMPT_CODE = (
    "\nThink first, call **code_interpreter** if needed, then answer. "
    "Format strictly as:  <think>...</think>  <tool_call>...</tool_call> (if tools needed)  <answer>...</answer> "
)
# Folded into the last tool_response when the code turn budget runs out:
# forces a commit instead of scoring the episode no_format (29% of
# base-model vstar episodes died this way before this nudge existed).
CODE_FINALIZE_NUDGE = (
    "\nYou have reached the maximum number of code executions. Do NOT call "
    "code_interpreter again. Review everything you have observed and commit "
    "to your final answer now. The last line of your response must be "
    "<answer>(X)</answer> where X is the letter of your chosen option."
)
# Fed back when a tool call can't be parsed/executed, so the model gets to
# retry within its turn budget instead of the episode dying as no_format.
CODE_CALL_RETRY = (
    "Error:\nYour last tool call could not be parsed or executed ({reason}). "
    "Either emit exactly one valid call of the form "
    '<tool_call>{{"name": "code_interpreter", "arguments": {{"code": "..."}}}}</tool_call> '
    "with well-formed JSON, or give your final answer."
)

# A V*-flavoured suffix that some Challenger templates append; we strip it
# from MCQ text before re-prompting the Solver because it directly conflicts
# with the structured-output instruction.
DIRECT_ANSWER_TAIL = "Answer with the option's letter from the given choices directly."


def build_pyvision_user_prompt(
    query: str, width: int, height: int, model: ModelPlugin, *,
    grounding_hint: bool = True,
) -> str:
    """The pyvision regime's single user prompt (reference wire format).

    Single source shared by ``data.solver_rows`` (training rows) and
    ``_solve_pyvision`` below so the two cannot drift: the verbatim
    ``vistool_with_img_info_v2`` template filled with query/width/height, plus
    the grid-display grounding hint (part of every validated harness run).
    ``grounding_hint=False`` is the strict-reference regime: the model sees
    exactly the reference prompt, nothing else.
    """
    prompt = model.prompt(PROMPT_SOLVER_USER_PYVISION).format(
        query=query, width=str(width), height=str(height)
    )
    if not grounding_hint:
        return prompt
    return prompt + "\n" + model.prompt(PROMPT_PYVISION_GROUNDING_HINT)


# --- image helpers --------------------------------------------------------------
def decode_image_data_url(data_url: str) -> Image.Image:
    if not data_url.startswith("data:"):
        raise ValueError(f"Expected data: URL, got {data_url[:32]!r}...")
    _, _, payload = data_url.partition("base64,")
    if not payload:
        raise ValueError("data URL has no base64 payload")
    img = Image.open(BytesIO(base64.b64decode(payload)))
    # Force a full decode here. The tool path shares this single Image across
    # n_samples solves running in worker threads; Image.open is lazy, and a
    # concurrent first .crop()/.load() from several threads can race. Loading
    # now (off the event loop, before the fan-out) makes it read-only safe.
    img.load()
    return img


# --- result type --------------------------------------------------------------
@dataclass
class SolveResult:
    pred_letter: str | None       # extracted A/B/C/D, or None when uncommitted
    raw_answer: str               # the <answer>...</answer> span (or whole reply)
    status: str                   # "success" | "no_format" | "error" | "abort"
                                  # ("abort" = official-protocol episode abort:
                                  # length-retry exhausted / image cap — runner
                                  # retries these, chronic ones are excluded)
    error: str | None = None
    num_turns: int = 1            # model inference calls this solve took (direct=1)
    trace: list[dict] | None = None  # tool mode: full messages incl. crops
    response: str = ""            # the full final generation (free-form scoring)


def autodetect_served_model(api_url: str) -> str:
    resp = requests.get(f"{api_url}/models")
    return resp.json()["data"][0]["id"]


_TRANSIENT_PATTERNS = (
    "timed out", "timeout", "503", "service unavailable", "no_available",
    "connection", "temporarily",
)


def _is_transient_serving_error(e: Exception) -> bool:
    msg = str(e).lower()
    return any(p in msg for p in _TRANSIENT_PATTERNS)


class SolverClient:
    """Fans out ``n_samples`` solves of one MCQ against the served Solver."""

    def __init__(
        self,
        *,
        api_url: str,
        mode: str,
        model: str | ModelPlugin = "qwen3_vl",
        model_name: str | None = None,
        api_key: str = "EMPTY",
        n_samples: int = 8,
        temperature: float = 1.0,
        repetition_penalty: float = 1.05,
        top_p: float = 1.0,
        top_k: int | None = None,
        min_p: float | None = None,
        max_tokens: int = 1024 * 4,
        max_tool_turns: int = 10,
        concurrency: int = 16,
        request_timeout: float = 300.0,
        first_impression: bool = True,
        sandbox_max_workers: int | None = None,
        pyvision_strict: bool = False,
        answer_kind: str = "mcq",
        transient_retries: int = 2,
        pyvision_official: bool = False,
        pyvision_max_images: int = 50,
        pyvision_timeout: float | None = None,
        pyvision_trunc_turns: int | None = None,
    ):
        if mode not in ("tool", "direct", "code", "pyvision"):
            raise ValueError(
                f"mode must be 'tool', 'direct', 'code' or 'pyvision', got {mode!r}"
            )
        if answer_kind not in ("mcq", "free"):
            raise ValueError(f"answer_kind must be 'mcq' or 'free', got {answer_kind!r}")
        self.api_url = api_url
        self.mode = mode
        # "mcq": option-letter prompts/extraction (training pipeline default).
        # "free": open-ended/math questions (benchmark evals) — no
        # options wording, no letter extraction, generic force-commit.
        self.answer_kind = answer_kind
        # Retries for transient serving faults (router 503 under mm pressure,
        # per-request timeouts); 0 disables. Terminal failures still return
        # status="error" exactly as before.
        self.transient_retries = transient_retries
        self.model = get_model(model)
        self._zoom = ZoomInTool()
        self._code = CodeInterpreterTool()
        self.model_name = model_name or autodetect_served_model(api_url)
        self.n_samples = n_samples
        self.temperature = temperature
        self.repetition_penalty = repetition_penalty
        # top_p is a standard OpenAI param; top_k/min_p ride extra_body
        # (sglang extensions). None = don't send (server default).
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.max_tokens = max_tokens
        self.max_tool_turns = max_tool_turns
        # pyvision mode only: capture a first-impression answer before tool
        # use and surface it at commit time (anti-over-skepticism prior).
        # Strict-reference mode never force-commits, so the prior would be
        # dead weight — skip the generation entirely.
        # pyvision_official: the RELEASED PyVision-RL-Eval protocol — implies
        # the strict shim-off chain plus length-retried generations, last-
        # ```python-block extraction, the image-count episode cap (no code-
        # turn budget; pyvision_max_images, official 50, tightened to 20 on
        # solver-facing TRAINING solves), the <tool_response> feedback
        # wrapper, permissive sandbox imports, and 300s execution timeouts.
        # Implied BEFORE first_impression is computed (official episodes
        # never generate the prior).
        if pyvision_official:
            pyvision_strict = True
        self.pyvision_strict = pyvision_strict
        self.pyvision_official = pyvision_official
        self.pyvision_max_images = pyvision_max_images
        # Sandbox execution timeout per code turn; None = session auto
        # (300s official / 30s strict). Eval YAML: sampling.sandbox_timeout.
        self.pyvision_timeout = pyvision_timeout
        # Truncated-pyvision arm (acc_margin contrast experiments): the SAME
        # strict/official wire, but the code-turn budget is clamped to
        # pyvision_trunc_turns AND budget exhaustion force-commits instead of
        # letting the last (code) generation stand — "answer with what you
        # have after k code turns". None = full harness (unchanged).
        self.pyvision_trunc_turns = pyvision_trunc_turns
        self.first_impression = (
            first_impression and not pyvision_strict and answer_kind == "mcq"
        )
        # Sandbox process-pool size for code/pyvision solves. The pool must be
        # at least as wide as the solve concurrency or episodes stall on
        # SandboxPoolBusy retries (measured 2.9x reward-path speedup from
        # 64->128). Default: match concurrency, floor 64 (the historical cap).
        self.sandbox_max_workers = (
            sandbox_max_workers
            if sandbox_max_workers is not None
            else max(64, concurrency)
        )
        self._sem = asyncio.Semaphore(concurrency)
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=api_url,
            timeout=httpx.Timeout(request_timeout),
        )

    async def aclose(self) -> None:
        await self._client.close()

    def _sampling_extra(self) -> dict:
        """extra_body for every chat.completions call (sglang extensions)."""
        body: dict = {"repetition_penalty": self.repetition_penalty}
        if self.top_k is not None:
            body["top_k"] = self.top_k
        if self.min_p is not None:
            body["min_p"] = self.min_p
        return body

    async def solve_many(self, image_data_url: str, mcq_text: str,
                         n_samples: int | None = None) -> list[SolveResult]:
        """Run ``n_samples`` independent solves and return their results."""
        n = n_samples if n_samples is not None else self.n_samples
        # Tool/code modes decode the full image once here (off the event loop)
        # and share the read-only PIL image across all solves, instead of
        # decoding it n_samples times. Direct mode passes the data URL straight
        # to the server, so no client-side decode is needed.
        pil_img = None
        if self.mode in ("tool", "code", "pyvision"):
            pil_img = await asyncio.to_thread(decode_image_data_url, image_data_url)
        tasks = [
            self._solve_with_sem(image_data_url, pil_img, mcq_text, i)
            for i in range(n)
        ]
        return await asyncio.gather(*tasks)

    async def _solve_with_sem(
        self, image_data_url: str, pil_img: Image.Image | None, mcq_text: str, idx: int
    ) -> SolveResult:
        async with self._sem:
            last_err: Exception | None = None
            for attempt in range(self.transient_retries + 1):
                try:
                    if self.mode == "direct":
                        return await self._solve_direct(image_data_url, mcq_text)
                    if self.mode == "code":
                        return await self._solve_code(image_data_url, pil_img, mcq_text)
                    if self.mode == "pyvision":
                        return await self._solve_pyvision(image_data_url, pil_img, mcq_text)
                    return await self._solve_tool(image_data_url, pil_img, mcq_text)
                except Exception as e:
                    last_err = e
                    # Retry only transient serving faults (router 503 under mm
                    # pressure, per-request timeouts, connection resets) — a
                    # 53/800 error tail on HRBench-4K 2026-09-06 was exactly
                    # these, and each one scores as a wrong answer.
                    if not _is_transient_serving_error(e) or attempt >= self.transient_retries:
                        break
                    backoff = 2.0 * (attempt + 1)
                    logger.warning(
                        "transient solve error (%s); retry %d/%d in %.0fs",
                        str(e)[:120], attempt + 1, self.transient_retries, backoff,
                    )
                    await asyncio.sleep(backoff)
            return SolveResult(pred_letter=None, raw_answer="", status="error",
                               error=str(last_err))

    # --- direct mode -------------------------------------------------------------
    async def _solve_direct(self, image_data_url: str, mcq_text: str) -> SolveResult:
        cleaned = mcq_text.replace(DIRECT_ANSWER_TAIL, "").strip()
        suffix = USER_PROMPT_DIRECT if self.answer_kind == "mcq" else USER_PROMPT_DIRECT_FREE
        prompt = cleaned + suffix
        messages = [
            {"role": "system", "content": INSTRUCTION_PROMPT_SYSTEM_DIRECT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                    {"type": "text", "text": prompt},
                ],
            },
        ]
        resp = await self._client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            stop=["<|im_end|>"],
            extra_body=self._sampling_extra(),
        )
        raw = resp.choices[0].message.content or ""
        answer_span = extract_answer_span(raw)
        if self.answer_kind == "free":
            status = "success" if answer_span.strip() else "no_format"
            return SolveResult(
                pred_letter=None, raw_answer=answer_span, status=status, response=raw,
            )
        letter = extract_mc_letter(answer_span)
        if "<answer>" in raw and "</answer>" in raw:
            status = "success"
        elif letter is not None:
            status = "success"
        else:
            status = "no_format"
        return SolveResult(pred_letter=letter, raw_answer=answer_span, status=status,
                           response=raw)

    # --- tool mode -------------------------------------------------------------
    async def _solve_tool(
        self, image_data_url: str, pil_img: Image.Image, mcq_text: str
    ) -> SolveResult:
        # ``pil_img`` is the already-decoded full image (shared, read-only) used
        # for crops; ``image_data_url`` is reused verbatim for the first prompt.
        from examples.marvo.models.base import PROMPT_SOLVER_SYSTEM_TOOL

        cleaned = mcq_text.replace(DIRECT_ANSWER_TAIL, "").strip()
        prompt = cleaned + USER_PROMPT_TOOL
        messages: list[dict] = [
            {"role": "system", "content": self.model.prompt(PROMPT_SOLVER_SYSTEM_TOOL)},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                    {"type": "text", "text": prompt},
                ],
            },
        ]

        response_message = ""
        status = "success"
        num_turns = 0
        for _ in range(self.max_tool_turns + 1):
            if "</answer>" in response_message and "<answer>" in response_message:
                break
            resp = await self._client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_tokens,
                stop=["<|im_end|>"],
                extra_body=self._sampling_extra(),
            )
            num_turns += 1
            response_message = resp.choices[0].message.content or ""

            if TOOL_CALL_START in response_message:
                # Parse tool call, crop, re-prompt with cropped image.
                try:
                    call = self._zoom.parse_first_call_lenient(response_message)
                    # crop + resize + encode is pure CPU; keep it off the loop.
                    cropped_b64 = await asyncio.to_thread(
                        self._zoom.crop_b64,
                        pil_img, call["arguments"]["bbox_2d"], self.model,
                    )
                except Exception as e:
                    # Malformed tool call: keep the assistant turn but bail with no_format
                    # so the sample contributes to the no_format counter rather than NaN.
                    messages.append({"role": "assistant", "content": response_message})
                    return SolveResult(
                        pred_letter=None,
                        raw_answer=response_message,
                        status="no_format",
                        error=f"tool_call_parse: {e}",
                        num_turns=num_turns,
                        trace=messages,
                    )

                messages.append({"role": "assistant", "content": response_message})
                messages.append({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "<tool_response>"},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{cropped_b64}"}},
                        {"type": "text", "text": USER_PROMPT_TOOL},
                        {"type": "text", "text": "</tool_response>"},
                    ],
                })
                continue

            # No tool call -- expect a final answer.
            messages.append({"role": "assistant", "content": response_message})
            if "<answer>" not in response_message:
                status = "no_format"
            break
        else:
            status = "no_format"

        answer_span = extract_answer_span(response_message)
        if self.answer_kind == "free":
            if status == "success" and not answer_span.strip():
                status = "no_format"
            return SolveResult(
                pred_letter=None, raw_answer=answer_span, status=status,
                num_turns=num_turns, trace=messages, response=response_message,
            )
        letter = extract_mc_letter(answer_span)
        if status == "success" and letter is None:
            status = "no_format"
        return SolveResult(
            pred_letter=letter, raw_answer=answer_span, status=status, num_turns=num_turns,
            trace=messages, response=response_message,
        )

    # --- code mode -------------------------------------------------------------
    async def _solve_code(
        self, image_data_url: str, pil_img: Image.Image, mcq_text: str
    ) -> SolveResult:
        # Mirrors _solve_tool, with the sandboxed code_interpreter in place of
        # the crop: one EpisodeSandbox per solve (persistent namespace across
        # the solve's turns), torn down in the finally.
        from examples.marvo.models.base import PROMPT_SOLVER_SYSTEM_CODE

        cleaned = mcq_text.replace(DIRECT_ANSWER_TAIL, "").strip()
        prompt = cleaned + USER_PROMPT_CODE
        messages: list[dict] = [
            {"role": "system", "content": self.model.prompt(PROMPT_SOLVER_SYSTEM_CODE)},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                    {"type": "text", "text": prompt},
                ],
            },
        ]

        response_message = ""
        status = "success"
        num_turns = 0
        sandbox = EpisodeSandbox(pil_img, max_workers=self.sandbox_max_workers)
        try:
            for _ in range(self.max_tool_turns + 1):
                if "</answer>" in response_message and "<answer>" in response_message:
                    break
                resp = await self._client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    max_tokens=self.max_tokens,
                    stop=["<|im_end|>"],
                    extra_body=self._sampling_extra(),
                )
                num_turns += 1
                response_message = resp.choices[0].message.content or ""

                if TOOL_CALL_START in response_message:
                    try:
                        call = self._code.parse_first_call_lenient(response_message)
                        code = call["arguments"]["code"]
                        if not (isinstance(code, str) and code.strip()):
                            raise ValueError(f"code argument not a non-empty string: {code!r}")
                        # Sandbox execution + figure JPEG encoding is pure CPU;
                        # arun retries SandboxPoolBusy on the event loop (no
                        # executor thread held while the pool is full).
                        result = await arun_code_feedback(sandbox, code)
                    except Exception as e:
                        # Malformed/truncated call: feed the failure back and
                        # let the model retry within its turn budget instead
                        # of killing the episode as no_format (8% of
                        # base-model vstar episodes died on turn 1 to this,
                        # mostly max_tokens truncating the JSON mid-call).
                        messages.append({"role": "assistant", "content": response_message})
                        messages.append({"role": "user", "content": [
                            {"type": "text", "text": "<tool_response>"},
                            {"type": "text", "text": CODE_CALL_RETRY.format(reason=e)},
                            {"type": "text", "text": USER_PROMPT_CODE},
                            {"type": "text", "text": "</tool_response>"},
                        ]})
                        continue

                    stdout, figure_b64s, error = result
                    content: list[dict] = [{"type": "text", "text": "<tool_response>"}]
                    if error is not None:
                        content.append({"type": "text", "text": f"Error:\n{error}"})
                    else:
                        if stdout:
                            content.append({"type": "text", "text": stdout})
                        content.extend(
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
                            for b64 in figure_b64s
                        )
                        if not stdout and not figure_b64s:
                            content.append({"type": "text", "text": "(no output)"})
                    content.append({"type": "text", "text": USER_PROMPT_CODE})
                    content.append({"type": "text", "text": "</tool_response>"})
                    messages.append({"role": "assistant", "content": response_message})
                    messages.append({"role": "user", "content": content})
                    continue

                # No tool call -- expect a final answer. (Whether it is
                # well-formed is decided by the letter extraction below,
                # same contract as direct mode.)
                messages.append({"role": "assistant", "content": response_message})
                break
            else:
                # Tool budget exhausted with the model still calling the
                # tool (29% of base-model vstar episodes): fold a finalize
                # nudge into the last observation and take one tool-free
                # commit turn instead of scoring no_format outright.
                # messages[-1] is always the user tool_response here.
                messages[-1]["content"].append({"type": "text", "text": CODE_FINALIZE_NUDGE})
                resp = await self._client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    max_tokens=self.max_tokens,
                    stop=["<|im_end|>"],
                    extra_body=self._sampling_extra(),
                )
                num_turns += 1
                response_message = resp.choices[0].message.content or ""
                messages.append({"role": "assistant", "content": response_message})
        finally:
            # close() is synchronous ON PURPOSE: it needs no executor thread
            # (queue put + bounded join + terminate), so slots are always
            # released even when the default executor is saturated with
            # threads blocked in _acquire_slot. Routing close through
            # asyncio.to_thread deadlocks exactly then (closes queue behind
            # blocked acquirers; the slots they would free never release).
            sandbox.close()

        answer_span = extract_answer_span(response_message)
        if self.answer_kind == "free":
            if not answer_span.strip():
                status = "no_format"
            return SolveResult(
                pred_letter=None, raw_answer=answer_span, status=status,
                num_turns=num_turns, trace=messages, response=response_message,
            )
        letter = extract_mc_letter(answer_span)
        # Direct-mode parity: an extractable letter commits the sample even
        # without <answer> tags (the old "<answer>"-required gate marked
        # correct prose answers like "The correct answer is: (A)" no_format).
        if letter is None:
            status = "no_format"
        return SolveResult(
            pred_letter=letter, raw_answer=answer_span, status=status, num_turns=num_turns,
            trace=messages, response=response_message,
        )

    # --- pyvision mode -------------------------------------------------------------
    async def _force_commit_pyvision(
        self, messages: list[dict], question: str, prior_letter: str | None
    ) -> str:
        """Re-ask the original question directly and return the commit text.

        A passive nudge folded into the observation is ignored (the model
        emits another code block); a fresh user turn re-asking the question
        with best-guess license reliably produces a boxed letter.
        """
        nudge = (
            force_commit_nudge(question, prior_letter)
            if self.answer_kind == "mcq"
            else force_commit_nudge_free(question)
        )
        messages.append({"role": "user", "content": nudge})
        resp = await self._client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            stop=["<|im_end|>"],
            extra_body=self._sampling_extra(),
        )
        text = resp.choices[0].message.content or ""
        messages.append({"role": "assistant", "content": text})
        return text

    async def _solve_pyvision(
        self, image_data_url: str, pil_img: Image.Image, mcq_text: str
    ) -> SolveResult:
        """The pyvision regime over chat.completions — the training-integrated
        port of ``experimental/pyvision_harness.py:run_pyvision_episode``
        (single user message, ``<code>`` blocks stopped at ``</code>``,
        ``<interpreter>`` feedback with real ``image_clue_N`` injection, guard
        chain, force-commit with first-impression prior). Training rows baked
        by ``data.solver_rows`` mode ``pyvision`` match this turn-for-turn.

        ``self.pyvision_strict`` selects the reference-faithful regime: no
        grounding hint, no injection, no guards, no force-commit — the last
        generation stands when the budget caps the episode (usually
        ``no_format``; the reward prices it).
        """
        cleaned = mcq_text.replace(DIRECT_ANSWER_TAIL, "").strip()
        width, height = pil_img.size

        prior_letter: str | None = None
        if self.first_impression:
            # One cheap direct generation before tool use; surfaced only at
            # commit time as an anti-over-skepticism prior.
            prior_resp = await self._client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                    {"type": "text", "text": cleaned + FIRST_IMPRESSION_SUFFIX},
                ]}],
                temperature=0.0,
                max_tokens=16,
                stop=["<|im_end|>"],
            )
            prior_letter = parse_first_impression(prior_resp.choices[0].message.content or "")

        user_prompt = build_pyvision_user_prompt(
            cleaned, width, height, self.model,
            grounding_hint=not self.pyvision_strict,
        )
        messages: list[dict] = [{"role": "user", "content": [
            {"type": "text", "text": "<image_clue_0>"},
            {"type": "image_url", "image_url": {"url": image_data_url}},
            {"type": "text", "text": "</image_clue_0>\n\n"},
            {"type": "text", "text": user_prompt},
        ]}]

        session = PyvisionSession(
            pil_img,
            max_code_turns=(
                self.pyvision_trunc_turns
                if self.pyvision_trunc_turns is not None
                else self.max_tool_turns
            ),
            max_workers=self.sandbox_max_workers,
            strict_reference=self.pyvision_strict,
            official_reference=self.pyvision_official,
            max_images=self.pyvision_max_images,
            # Truncation needs the code-turn budget ACTIVE — under official
            # the image-count cap would replace it (image_cap=None auto).
            image_cap=False if self.pyvision_trunc_turns is not None else None,
            timeout=self.pyvision_timeout,
        )
        extract_block = (
            extract_code_block_official if self.pyvision_official else extract_code_block
        )

        def _abort(reason: str) -> SolveResult:
            return SolveResult(
                pred_letter=None, raw_answer="", status="abort", error=reason,
                num_turns=num_turns, trace=messages, response=final_text,
            )

        async def _generate() -> tuple[str, bool]:
            """One generation; official mode retries finish_reason=='length'
            up to 5x (vis_inference_demo_gpt.py:613-636), then aborts the
            episode (official returns None, None)."""
            attempts = 5 if self.pyvision_official else 1
            for _ in range(attempts):
                resp = await self._client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    max_tokens=self.max_tokens,
                    stop=["</code>", "<|im_end|>"],
                    extra_body=self._sampling_extra(),
                )
                text = resp.choices[0].message.content or ""
                if self.pyvision_official:
                    if resp.choices[0].finish_reason != "length":
                        return text, True
                else:
                    return text, True
            return "", False

        num_turns = 0
        final_text = ""
        # Hard generation cap. Official mode is capped by the IMAGE count, but
        # max_tool_turns ALSO bounds it (2*min(cap)+4, whichever is tighter) so
        # eval configs can limit turns explicitly (inter-round quick evals);
        # the official standalone protocol keeps both at 50 -> unchanged 104.
        max_gens = (
            (2 * min(self.pyvision_max_images, self.max_tool_turns) + 4)
            if self.pyvision_official else 2 * self.max_tool_turns + 4
        )
        try:
            while num_turns < max_gens:
                num_turns += 1
                text, ok = await _generate()
                if not ok:
                    return _abort("generation length retry exhausted (5x)")
                code = extract_block(text)
                if code is None:
                    # No-crop commit steer: answering after only full-image
                    # views means deciding on a DOWNSCALED figure — steer once.
                    steer = session.check_no_code()
                    if steer is not None:
                        messages.append({"role": "assistant", "content": text})
                        messages.append({"role": "user", "content": steer})
                        continue
                    final_text = text
                    messages.append({"role": "assistant", "content": text})
                    break

                # chat.completions trims the stop string; restore it so the
                # transcript matches the training-time wire format (slime
                # rollout keeps it via no_stop_trim).
                messages.append({"role": "assistant", "content": text + "</code>\n"})

                decision, message = session.check(code)
                if decision == STOP:
                    if self.pyvision_strict and self.pyvision_trunc_turns is None:
                        # Reference fidelity: no force-commit, ever — the
                        # episode ends and the LAST generation stands as the
                        # final response (a code turn, so extraction will
                        # report no_format; that is the honest outcome the
                        # reward/eval should price). The truncated arm is the
                        # exception: budget exhaustion is its DESIGN POINT,
                        # so it force-commits ("answer with what you have").
                        final_text = text
                        break
                    final_text = await self._force_commit_pyvision(
                        messages, cleaned, prior_letter
                    )
                    num_turns += 1
                    break
                if decision == STEER:
                    messages.append({"role": "user", "content": message})
                    continue

                stdout, pil_figs, error = await session.arun(code)
                parts = session.render_feedback(stdout, pil_figs, error)
                messages.append({"role": "user", "content": parts_to_http_content(parts)})
                if self.pyvision_official and session.image_cap and session.over_image_cap():
                    # Official --max_images cap: the episode is aborted
                    # (official returns None, None) and the runner retries it.
                    return _abort(
                        f"image cap reached ({session.image_clue_idx} >= "
                        f"{session.max_images} - 1)"
                    )
            if not final_text:
                if self.pyvision_official:
                    return _abort(f"generation safety cap ({max_gens})")
                if self.pyvision_strict and self.pyvision_trunc_turns is None:
                    # Generation cap hit without a commit: the reference keeps
                    # the last generation as the final response.
                    final_text = text
                else:
                    # Generation cap hit without a commit: force the answer.
                    final_text = await self._force_commit_pyvision(
                        messages, cleaned, prior_letter
                    )
                    num_turns += 1
        finally:
            session.close()

        answer_span = extract_answer_span(final_text)
        if self.answer_kind == "free":
            # Committed = an <answer> block or a boxed value somewhere in the
            # final generation (strict episodes ending on a code turn are
            # no_format, same contract as the mcq path).
            committed = "<answer>" in final_text or "\\boxed" in final_text
            return SolveResult(
                pred_letter=None, raw_answer=answer_span,
                status="success" if committed else "no_format",
                num_turns=num_turns, trace=messages, response=final_text,
            )
        letter = extract_mc_letter_boxed(answer_span, cleaned)
        status = "success" if letter is not None else "no_format"
        return SolveResult(
            pred_letter=letter, raw_answer=answer_span, status=status, num_turns=num_turns,
            trace=messages, response=final_text,
        )


__all__ = [
    "SolverClient",
    "SolveResult",
    "autodetect_served_model",
    "build_pyvision_user_prompt",
    "decode_image_data_url",
    "INSTRUCTION_PROMPT_SYSTEM_DIRECT",
    "USER_PROMPT_TOOL",
    "USER_PROMPT_DIRECT",
    "USER_PROMPT_DIRECT_FREE",
    "USER_PROMPT_CODE",
    "CODE_FINALIZE_NUDGE",
    "CODE_CALL_RETRY",
    "DIRECT_ANSWER_TAIL",
]
