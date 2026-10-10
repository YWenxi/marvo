"""Sandboxed, persistent Python execution for the ``code_interpreter`` tool.

Ported from ``references/pyvison-rl/safe_persis_shared_vis_python_exe.py``
(PyVision-RL) with these adaptations:

  * **Fixed figure bookkeeping** — the reference seeds ``_captured_figures``
    with ``base64(BytesIO(image.tobytes()))`` (raw pixel bytes, not a
    decodable image). Here the list starts empty and only ever holds PNGs the
    episode's own code produced via ``plt.show()``; the episode image is
    injected solely as the namespace variable ``image_clue_0`` (a PIL Image).
  * **Lazy headers** — no ``import matplotlib``/``numpy`` at worker start
    (~150 MB per process for nothing); the ``plt.show()`` capture shim
    imports matplotlib inside the function body, and the ``np``/``plt``
    names models use without importing are import-on-first-use proxies.
  * **Tolerance for the model's habitual mistakes** (each costs a tool turn
    if it errors): ``Image.open(image_clue_0)`` returns the image as-is,
    and the episode image is also written into the worker's private cwd as
    ``image.jpg`` / ``image.png`` / ``image_clue_0``.
  * **Restart-on-timeout** — the reference leaves a timed-out worker wedged
    behind the stuck ``exec`` forever. Here a timeout (or a dead process)
    kills and respawns the worker, and the caller is told the episode's
    variables were lost.
  * **Safety** — the reference's forbidden-call regex plus a retool-style
    import allowlist (``examples/retool/tool_sandbox.py``), and an
    ``RLIMIT_AS`` address-space cap in the child.
  * **Bounded concurrency** — a module-level semaphore caps live sandbox
    processes per host process (rollout workers run many episodes
    concurrently); ``run`` blocks on it.

One :class:`EpisodeSandbox` owns one worker process for one episode:
variables defined by earlier calls persist across turns (PyVision
semantics), and ``close()`` tears the process down.

The worker uses the ``spawn`` start method: rollout workers may hold a CUDA
context, and forking those can deadlock. The child's import chain
(``examples.marvo.tools.sandbox``) is intentionally light — no
torch, no slime. Spawn re-imports the parent's ``__main__`` in the child, so
any process that creates a sandbox must be launched from a module with an
``if __name__ == "__main__":`` guard (both v2 entrypoints and ray's worker
bootstrap have one); an unguarded script would re-execute in the child.
"""

from __future__ import annotations

import base64
import io
import multiprocessing
import os
import queue
import re
import resource
import threading
import traceback
from contextlib import redirect_stdout
from io import BytesIO
from typing import Any

from PIL import Image

# --- safety policy (checked in the child before every exec) --------------------
_FORBIDDEN_RE = re.compile(r"(\s|^)?(input|os\.system|subprocess)\(")
_IMPORT_RE = re.compile(r"^\s*(?:import|from)\s+([A-Za-z_]\w*)", re.MULTILINE)
_ALLOWED_IMPORTS = frozenset({
    "math", "random", "datetime", "collections", "itertools", "functools",
    "operator", "statistics", "decimal", "fractions", "re", "json", "copy",
    "io", "base64", "string", "textwrap",
    "numpy", "PIL", "matplotlib",
})

# Backstop address-space cap. NOT retool's 4GB: OpenBLAS spawns one thread per
# core by default and every thread stack reserves virtual address space, so a
# tight RLIMIT_AS makes pthread_create fail — which breaks numpy's import AND
# the multiprocessing.Queue feeder threads themselves. Thread counts are
# capped in the child instead (also right for CPU contention with many
# concurrent sandboxes), and this limit stays a generous runaway-allocation
# backstop.
_CHILD_MEMORY_LIMIT_BYTES = 16 * 1024 * 1024 * 1024  # RLIMIT_AS

# Thread-count caps, applied in the child BEFORE numpy/matplotlib can be
# imported (see above). Also keeps N concurrent sandboxes from oversubscribing
# the rollout host's cores.
_CHILD_THREAD_CAPS = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}

# Header exec'd into every fresh namespace. ``plt.show()`` in model code is
# rewritten to ``_internal_capture_plt_figure()``; matplotlib is imported
# lazily inside the shim so workers that never plot never pay for it.
#
# The rest of the header is TOLERANCE machinery, learned from eval traces of
# the base model (191-question vstar, round 0): the model forgets to import
# numpy/matplotlib (92 NameErrors), calls Image.open() on the already-open
# episode image (166 AttributeErrors), and guesses on-disk paths for it
# (91 FileNotFoundErrors). Each of those burns a tool turn on an error the
# harness can simply make succeed, so:
#   * ``np`` / ``plt`` are import-on-first-use module proxies (workers that
#     never touch them still never pay the import cost),
#   * ``PIL.Image.open`` is patched to return a PIL Image argument as-is,
#   * the episode image is written into the worker's private cwd (see
#     _fresh_namespace) under the names models guess.
_HEADER = """
_captured_figures = []

class _LazyModule:
    \"\"\"Import-on-first-attribute proxy for an allowlisted module.\"\"\"

    def __init__(self, name):
        self.__dict__["_name"] = name
        self.__dict__["_mod"] = None

    def _load(self):
        mod = self.__dict__["_mod"]
        if mod is None:
            if self._name.startswith("matplotlib"):
                import matplotlib
                matplotlib.use("Agg")
            import importlib
            mod = importlib.import_module(self._name)
            self.__dict__["_mod"] = mod
        return mod

    def __getattr__(self, item):
        return getattr(self._load(), item)

    def __repr__(self):
        return repr(self._load())


np = _LazyModule("numpy")
plt = _LazyModule("matplotlib.pyplot")

import PIL.Image as _PILImageModule

_orig_pil_open = _PILImageModule.open

def _lenient_pil_open(fp, *args, **kwargs):
    # Image.open(image_clue_0) is the single most common model mistake;
    # an already-open PIL Image is a valid "opened image", so return it.
    if isinstance(fp, _PILImageModule.Image):
        return fp
    return _orig_pil_open(fp, *args, **kwargs)

_PILImageModule.open = _lenient_pil_open

def _internal_capture_plt_figure():
    import io as _io
    import base64 as _b64
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    buf = _io.BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)
    _captured_figures.append(_b64.b64encode(buf.read()).decode("utf-8"))
    plt.close()
"""


def _check_code_safety(code: str, permissive: bool = False) -> None:
    """Raise RuntimeError on forbidden calls or non-allowlisted imports.

    ``permissive=True`` (official-protocol eval mode) applies ONLY the
    reference's forbidden-call regex (input/os.system/subprocess) — the
    released PyVision-RL-Eval harness has no import allowlist, so models
    trained under it freely ``import cv2``/``scipy``/etc.
    """
    if _FORBIDDEN_RE.search(code):
        raise RuntimeError("Forbidden function calls detected")
    if permissive:
        return
    for module in _IMPORT_RE.findall(code):
        if module not in _ALLOWED_IMPORTS:
            raise RuntimeError(f"Import of {module!r} is not allowed")


def _exec_code(ns: dict, code: str, permissive: bool = False) -> None:
    _check_code_safety(code, permissive)
    if "plt.show()" in code:
        code = code.replace("plt.show()", "_internal_capture_plt_figure()")
    exec(code, ns)  # noqa: S102 - the whole point of the sandbox


def _fresh_namespace(image: Image.Image | None) -> dict:
    ns: dict[str, Any] = {}
    exec(_HEADER, ns)  # noqa: S102 - trusted literal
    if image is not None:
        ns["image_clue_0"] = image
        # Models frequently guess an on-disk path for the episode image
        # ('image.jpg', or the literal string 'image_clue_0') despite the
        # prompts saying no files exist. Meeting them halfway is free: the
        # worker cwd is a private temp dir, and PIL sniffs magic bytes.
        try:
            rgb = image if image.mode == "RGB" else image.convert("RGB")
            buf = BytesIO()
            rgb.save(buf, format="JPEG", quality=95)
            jpeg = buf.getvalue()
            for name in ("image.jpg", "image_clue_0"):
                with open(name, "wb") as f:
                    f.write(jpeg)
            rgb.save("image.png")  # real PNG for extension-based readers
        except Exception:
            pass  # files are a courtesy; the namespace variable is the API
    return ns


def _worker_main(input_q, output_q) -> None:
    """Child-process loop: one namespace, serial task execution."""
    # The sandbox must NEVER touch a GPU: model-authored code that does
    # torch/CUDA work allocates VRAM on the serving GPUs and squeezes the
    # colocated engines into scheduler OOMs (measured 2026-09-18: four
    # sandbox workers held 5-7 GiB each on GPUs 0-3 during an eval fleet's
    # tirbench run; all four serve workers wedged at 23:21 -> 48k client
    # retries -> 71/1215 scored rows). The spawn child inherits the parent
    # env, so mask CUDA here, before any model code runs.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for var, val in _CHILD_THREAD_CAPS.items():
        os.environ.setdefault(var, val)
    try:
        resource.setrlimit(
            resource.RLIMIT_AS, (_CHILD_MEMORY_LIMIT_BYTES, -1),
        )
    except Exception:
        pass
    # Isolate the cwd: model code legitimately writes files (e.g.
    # crop.save("x.png")) and without this they land in the ROLLOUT process's
    # cwd — the repo root — as observed after the first training run.
    import tempfile
    workdir = tempfile.mkdtemp(prefix="rz2_sandbox_")
    os.chdir(workdir)
    ns: dict | None = None
    permissive = False
    while True:
        task = input_q.get()
        if task is None:
            import shutil
            shutil.rmtree(workdir, ignore_errors=True)
            return
        try:
            if task["type"] == "init":
                permissive = bool(task.get("permissive_imports"))
                ns = _fresh_namespace(task.get("image"))
                output_q.put({"status": "success"})
            elif task["type"] == "execute":
                if ns is None:
                    ns = _fresh_namespace(task.get("image"))
                code = task["code"]
                pre_figures = len(ns.get("_captured_figures", []))
                buf = io.StringIO()
                with redirect_stdout(buf):
                    _exec_code(ns, code, permissive)
                figures = ns.get("_captured_figures", [])[pre_figures:]
                output_q.put({
                    "status": "success",
                    "stdout": buf.getvalue(),
                    "figures": figures,
                })
        except Exception as e:  # noqa: BLE001 - reported back to the model
            output_q.put({
                "status": "error",
                "error": str(e),
                "traceback": traceback.format_exc(),
            })


# --- bounded pool of live worker processes --------------------------------------
# The cap bounds sandbox RSS on the host (each idle worker holds ~100-300 MB).
# It is sized so our known concurrency levels (64 eval workers, ~32 collect
# MCQs, rollout episodes) never wait in practice.
_DEFAULT_MAX_WORKERS = 64
_slots: threading.BoundedSemaphore | None = None
_slots_lock = threading.Lock()


class SandboxPoolBusy(RuntimeError):
    """No free sandbox process slot right now (non-blocking acquire failed).

    CRITICAL: acquisition is fail-fast, never blocking. A slot is held across
    a whole multi-turn episode, but every ``run()`` needs a thread from the
    caller's executor — if waiting for a slot blocked that thread, enough
    concurrent episodes would occupy every executor thread with acquirers
    while slot-holders starved waiting for a thread to run their next turn
    (the deadlock seen in the first vstar eval: 49 futex-blocked threads,
    zero progress). Async callers catch this and retry with ``asyncio.sleep``
    (event-loop wait, no thread held); sync callers surface it as error
    feedback.
    """


def _acquire_slot(max_workers: int) -> None:
    global _slots
    with _slots_lock:
        if _slots is None:
            _slots = threading.BoundedSemaphore(max_workers)
    if not _slots.acquire(blocking=False):
        raise SandboxPoolBusy(
            f"all {max_workers} sandbox process slots are in use"
        )


def prime_pool(max_workers: int) -> None:
    """Deterministically size the global slot pool BEFORE any episode starts.

    The pool is a first-writer-wins singleton (``_acquire_slot`` sizes it from
    whichever session acquires first), so a process mixing session types with
    different ``max_workers`` (collection: challenger generation + solver
    filter) would otherwise get a racy, too-small pool — sessions hitting
    :class:`SandboxPoolBusy` at construction are dropped, wasting generation.
    Call once at phase start with the pool the phase actually needs.
    """
    global _slots
    with _slots_lock:
        if _slots is None:
            _slots = threading.BoundedSemaphore(max_workers)


def _release_slot() -> None:
    if _slots is not None:
        _slots.release()


def _truncate_middle(s: str, max_chars: int) -> str:
    if len(s) <= max_chars:
        return s
    half = max_chars // 2
    return s[:half] + "\n...[truncated]...\n" + s[-half:]


def _decode_figure(b64_png: str, max_edge: int | None) -> Image.Image | None:
    """Decode one captured savefig PNG. ``max_edge=None`` keeps full
    resolution (strict-reference transport: the reference harness ships the
    raw savefig bytes with no thumbnail)."""
    try:
        img = Image.open(BytesIO(base64.b64decode(b64_png)))
        img.load()
    except Exception:
        return None
    if img.mode != "RGB":
        img = img.convert("RGB")
    if max_edge is not None and max(img.size) > max_edge:
        img.thumbnail((max_edge, max_edge))
    return img


def _strip_code_fences(code: str) -> str:
    """Unwrap a markdown-fenced code block (```python / ```py / ```).

    VLMs very commonly emit the ``code`` argument as a fenced block even when
    the tool spec says "the Python code to execute" (28/28 round-trips in the
    first vstar eval); raw fences are a SyntaxError. Only a leading fence
    line (and a closing one, if present) is stripped — fences mid-code are
    left alone.
    """
    s = code.strip()
    if not s.startswith("```"):
        return code
    lines = s.split("\n")[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines)


class EpisodeSandbox:
    """One persistent sandboxed Python process for one episode.

    ``run(code) -> {"stdout": str, "images": list[PIL.Image], "error": str | None}``
    never raises for *user-code* problems — syntax errors, exceptions,
    timeouts all come back as ``error`` text so the model can see what went
    wrong and fix its code. ``close()`` releases the process and its pool
    slot; it is idempotent and never raises.

    ``strict_reference=True`` makes the figure transport faithful to the
    reference PyVision-RL harness: no ``max_figures`` cap, no 1024px
    thumbnail, and the raw savefig PNG base64 is returned alongside the
    decoded PIL images (``figure_b64s``) so HTTP clients can put the
    reference's exact bytes on the wire instead of a lossy JPEG re-encode.

    ``official_errors=True`` (released-PyVision-RL-Eval protocol) changes the
    error/timeout/stdout text to the official executor's shapes: errors are
    ``str(e)`` only (no traceback), timeouts report ``Timeout Error``, and
    stdout is NOT pre-truncated (the official truncation happens at the
    400-char feedback layer in ``pyvision_code.truncate_ref``).
    ``permissive_imports=True`` drops the import allowlist (official sandbox
    blocks only input/os.system/subprocess).
    """

    def __init__(
        self,
        image: Image.Image | None = None,
        *,
        timeout: float = 30.0,
        max_output_chars: int = 2000,
        max_figures: int = 4,
        max_figure_edge: int = 1024,
        max_workers: int = _DEFAULT_MAX_WORKERS,
        strict_reference: bool = False,
        permissive_imports: bool = False,
        official_errors: bool = False,
    ) -> None:
        self.image = image
        self.timeout = timeout
        self.max_output_chars = max_output_chars
        self.max_figures = max_figures
        self.max_figure_edge = max_figure_edge
        self.max_workers = max_workers
        self.strict_reference = strict_reference
        self.permissive_imports = permissive_imports
        self.official_errors = official_errors
        self._ctx = multiprocessing.get_context("spawn")
        self._input_q = None
        self._output_q = None
        self._proc = None
        self._has_slot = False
        self._closed = False

    # --- worker lifecycle -----------------------------------------------------
    def _start_worker(self) -> None:
        if not self._has_slot:
            _acquire_slot(self.max_workers)
            self._has_slot = True
        self._input_q = self._ctx.Queue()
        self._output_q = self._ctx.Queue()
        self._proc = self._ctx.Process(
            target=_worker_main, args=(self._input_q, self._output_q),
        )
        self._proc.daemon = True
        self._proc.start()
        self._input_q.put({"type": "init", "image": self.image,
                           "permissive_imports": self.permissive_imports})
        # init is cheap; a wedged child here means something is deeply wrong.
        self._output_q.get(timeout=60)

    def _kill_worker(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)
            if proc.is_alive():
                proc.kill()

    def _restart_worker(self) -> None:
        self._kill_worker()
        self._start_worker()

    # --- execution -------------------------------------------------------------
    def run(self, code: str) -> dict:
        """Execute ``code`` in the episode's namespace; see class docstring.

        Raises :class:`SandboxPoolBusy` when no process slot is free —
        callers must handle it (async: retry with event-loop sleep; sync:
        surface as feedback). Everything else comes back as ``error`` text.
        """
        if self._closed:
            return {"stdout": "", "images": [], "error": "Sandbox is closed."}
        code = _strip_code_fences(code)
        if self._proc is None or not self._proc.is_alive():
            try:
                self._restart_worker()
            except SandboxPoolBusy:
                raise
            except Exception as e:  # noqa: BLE001
                return {"stdout": "", "images": [], "error": f"Sandbox failed to start: {e}"}
        self._input_q.put({"type": "execute", "code": code})
        try:
            result = self._output_q.get(timeout=self.timeout)
        except queue.Empty:
            # The child is wedged inside exec; kill it rather than queue
            # behind the stuck code forever (the reference's failure mode).
            try:
                self._restart_worker()
            except Exception:  # noqa: BLE001
                pass
            # Official protocol feeds back the bare "Timeout Error" report;
            # our restart-on-timeout mechanics stay (documented deviation:
            # the official worker wedges with its namespace intact-ish).
            msg = (
                "Timeout Error" if self.official_errors else
                f"Execution timed out after {self.timeout:.0f}s. The sandbox "
                "was restarted; previously defined variables were lost."
            )
            return {"stdout": "", "images": [], "error": msg}
        if result["status"] != "success":
            if self.official_errors:
                # Official executor: report = f"Error: {str(e)}" (no traceback;
                # the 400-char truncation happens at the feedback layer).
                detail = f"Error: {result.get('error', 'unknown error')}"
            else:
                detail = result.get("traceback") or result.get("error", "unknown error")
                detail = _truncate_middle(detail.strip(), self.max_output_chars)
            return {"stdout": "", "images": [], "error": detail}
        fig_b64s = result.get("figures", [])
        if not self.strict_reference:
            fig_b64s = fig_b64s[: self.max_figures]
        images = []
        kept_b64s = []
        max_edge = None if self.strict_reference else self.max_figure_edge
        for b64 in fig_b64s:
            img = _decode_figure(b64, max_edge)
            if img is not None:
                images.append(img)
                kept_b64s.append(b64)
        stdout = result.get("stdout", "").strip()
        if not self.official_errors:
            stdout = _truncate_middle(stdout, self.max_output_chars)
        return {
            "stdout": stdout,
            "images": images,
            "figure_b64s": kept_b64s,
            "error": None,
        }

    def close(self) -> None:
        """Terminate the worker and release its pool slot. Idempotent.

        Deliberately uses NO executor/thread pool: async callers under load
        must run this inline. A close routed through a saturated executor
        (threads blocked in ``_acquire_slot``) may never run, and the slots
        it would release never free — a pool-wide deadlock (observed with
        64 concurrent solves: 16 slots held, 49 threads futex-blocked).
        """
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc is not None and self._proc.is_alive():
                self._input_q.put(None)
                self._proc.join(timeout=5)
        except Exception:  # noqa: BLE001
            pass
        self._kill_worker()
        if self._has_slot:
            _release_slot()
            self._has_slot = False

    def __del__(self):  # best-effort; close() is the real contract
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


__all__ = ["EpisodeSandbox", "SandboxPoolBusy"]
import json
