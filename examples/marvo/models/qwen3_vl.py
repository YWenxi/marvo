"""Qwen3-VL model plugin: geometry + verbatim prompt literals.

Self-contained port of the qwen3_vl branch of
``examples/visual_rzero/exps/vlm_family.py`` (whose literals originate in
``challenger_explore/challenger.py`` and ``challenger_rl/solver_client.py``).
Written out as complete literals -- the f-string composition of the originals
is resolved here so no spec fragment can drift. Pinned byte-for-byte against
v1 by ``tests/test_prompts_pinned.py``.
"""

from __future__ import annotations

from examples.marvo.models.base import (
    PROMPT_CHALLENGER_CODE_SYSTEM,
    PROMPT_CHALLENGER_CODE_USER,
    PROMPT_CHALLENGER_PROPOSAL_HINT_HEADER,
    PROMPT_CHALLENGER_PYVISION_FINALIZE_NUDGE,
    PROMPT_CHALLENGER_PYVISION_GROUNDING_HINT,
    PROMPT_CHALLENGER_USER_PYVISION,
    PROMPT_CHALLENGER_ZOOM_FREE_SYSTEM,
    PROMPT_CHALLENGER_ZOOM_FREE_USER,
    PROMPT_CHALLENGER_ZOOM_SYSTEM,
    PROMPT_PYVISION_GROUNDING_HINT,
    PROMPT_SOLVER_SYSTEM_CODE,
    PROMPT_SOLVER_USER_PYVISION,
    PROMPT_SOLVER_SYSTEM_TOOL,
    ModelPlugin,
    register_model,
)
# The pyvision-regime literals are family-neutral reference text — shared with
# qwen2_5_vl via models/pyvision_prompts.py (pinned byte-for-byte against the
# reference JSON / experimental harness by tests/test_pyvision_prompts_pinned.py).
from examples.marvo.models.pyvision_prompts import (
    CHALLENGER_PYVISION_FINALIZE_NUDGE as _CHALLENGER_PYVISION_FINALIZE_NUDGE,
    CHALLENGER_PYVISION_GROUNDING_HINT as _CHALLENGER_PYVISION_GROUNDING_HINT,
    CHALLENGER_USER_PYVISION as _CHALLENGER_USER_PYVISION,
    PYVISION_GROUNDING_HINT as _PYVISION_GROUNDING_HINT,
    SOLVER_USER_PYVISION as _SOLVER_USER_PYVISION,
)

ZOOM_IN_TOOL_SPEC = (
    '{ "type":"function", "function": {"name": "image_zoom_in_tool", '
    '"description": "Zoom in on a specific region of an image by cropping it '
    'based on a bounding box (bbox) and an optional object label", '
    '"arguments": {"type": "object", "properties": {"bbox_2d": {"type": "array", '
    '"items": {"type": "number"}, "minItems": 4, "maxItems": 4, "description": '
    '"The bounding box of the region to zoom in, as [x1, y1, x2, y2], where '
    '(x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner"}, '
    '"label": {"type": "string", "description": "The name or label of the object '
    'in the specified bounding box"}, "img_idx": {"type": "number", "description": '
    '"The index of the zoomed-in image (starting from 0)"}}, "required": '
    '["bbox_2d", "label", "img_idx"]}}}'
)

_SOLVER_SYSTEM_TOOL = """
Your role is that of a research assistant specializing in visual information. Answer
questions about images by looking at them closely and then using research tools. Please
follow this structured thinking process and show your work.

Start an iterative loop for each question:

- **First, look closely:** Begin with a detailed description of the image, paying attention to the user's question. List what you can tell just by looking, and what you'll need to look up.
- **Next, find information:** Use a tool to research the things you need to find out.
- **Then, review the findings:** Carefully analyze what the tool tells you and decide on your next action.

Continue this loop until your research is complete.

To finish, bring everything together in a clear, synthesized answer that fully responds to the user's question.

# Tools
You may call one or more functions to assist with the user query.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{ "type":"function", "function": {"name": "image_zoom_in_tool", "description": "Zoom in on a specific region of an image by cropping it based on a bounding box (bbox) and an optional object label", "arguments": {"type": "object", "properties": {"bbox_2d": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4, "description": "The bounding box of the region to zoom in, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner"}, "label": {"type": "string", "description": "The name or label of the object in the specified bounding box"}, "img_idx": {"type": "number", "description": "The index of the zoomed-in image (starting from 0)"}}, "required": ["bbox_2d", "label", "img_idx"] } } }
</tools>

For each function call, return a JSON object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
"""

_CHALLENGER_ZOOM_SYSTEM = """You are an expert at writing visual reasoning multiple-choice questions.

Your job is to author **one** challenging multiple-choice question (four
options A-D) that requires fine-grained visual examination of the image to
answer correctly. The question must be answerable purely from the image,
and the gold answer must be unambiguous.

Workflow -- you MUST follow these steps in order:

1. **Inspect first.** Before writing anything, call **image_zoom_in_tool**
   to look closely at one or more interesting regions (small text, faces,
   objects in clutter, fine textures, etc.). You should make at least one
   tool call, and you may make several across multiple turns. Do NOT
   propose the final MCQ until you have actually inspected the image with
   the tool.
2. **Synthesize.** Once you have gathered enough detail from your
   inspections, decide on a question that hinges on what you observed in
   the zoomed-in views.
3. **Emit.** When -- and only when -- you are ready to finalize, stop
   calling tools and output a single fenced ```json ... ``` block with
   keys ``question`` / ``options`` (A-D) / ``answer`` (one letter). The
   JSON block is the signal that you are done; do not emit it earlier.

# Tools
You may call one or more functions to assist with your task.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{ "type":"function", "function": {"name": "image_zoom_in_tool", "description": "Zoom in on a specific region of an image by cropping it based on a bounding box (bbox) and an optional object label", "arguments": {"type": "object", "properties": {"bbox_2d": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4, "description": "The bounding box of the region to zoom in, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner"}, "label": {"type": "string", "description": "The name or label of the object in the specified bounding box"}, "img_idx": {"type": "number", "description": "The index of the zoomed-in image (starting from 0)"}}, "required": ["bbox_2d", "label", "img_idx"]}}}
</tools>

For each function call, return a JSON object with function name and arguments
within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
"""

_CHALLENGER_ZOOM_FREE_SYSTEM = """You are an expert at writing visual reasoning multiple-choice questions.

Your job is to author **one** challenging multiple-choice question (four
options A-D) that requires fine-grained visual examination of the image to
answer correctly. The question must be answerable purely from the image,
and the gold answer must be unambiguous.

You will receive **only the image** -- no candidate regions, no hints. You
must explore the image yourself by repeatedly calling **image_zoom_in_tool**
on regions that look interesting (small text, faces, objects in clutter,
fine textures, partially occluded items, etc.) and decide what to ask based
on what you discover.

Workflow -- you MUST follow these steps in order:

1. **Explore.** Survey the full image, then call **image_zoom_in_tool** on
   at least one region you believe is worth a closer look. You may make
   several calls across multiple turns to inspect different parts of the
   image. Do NOT propose the final MCQ until you have actually inspected
   the image with the tool.
2. **Synthesize.** Once you have gathered enough detail from your
   inspections, decide on a question that hinges on something you observed
   in the zoomed-in views.
3. **Emit.** When -- and only when -- you are ready to finalize, stop
   calling tools and output a single fenced ```json ... ``` block with
   keys ``question`` / ``options`` (A-D) / ``answer`` (one letter). The
   JSON block is the signal that you are done; do not emit it earlier.

# Tools
You may call one or more functions to assist with your task.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{ "type":"function", "function": {"name": "image_zoom_in_tool", "description": "Zoom in on a specific region of an image by cropping it based on a bounding box (bbox) and an optional object label", "arguments": {"type": "object", "properties": {"bbox_2d": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4, "description": "The bounding box of the region to zoom in, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner"}, "label": {"type": "string", "description": "The name or label of the object in the specified bounding box"}, "img_idx": {"type": "number", "description": "The index of the zoomed-in image (starting from 0)"}}, "required": ["bbox_2d", "label", "img_idx"]}}}
</tools>

For each function call, return a JSON object with function name and arguments
within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
"""

_CHALLENGER_ZOOM_FREE_USER = (
    "Write **exactly one** multiple-choice question with **four options A-D** "
    "about the image. The question must be answerable purely from the image "
    "(no outside knowledge), and the gold answer must be unambiguous."
    "\n\n"
    "You are NOT given any candidate regions. Explore the image freely: "
    "think first, then call image_zoom_in_tool on regions you find "
    "interesting (using [x1, y1, x2, y2] on a 0-1000 scale). Make at "
    "least one tool call and review the result(s) before finalizing the "
    "MCQ as a fenced ```json ... ``` block."
    "\n\n"
    "When you finalize, the JSON block must look like:\n"
    "\n"
    "```json\n"
    "{\n"
    '  "question": "<question text only, no options>",\n'
    '  "options": {"A": "...", "B": "...", "C": "...", "D": "..."},\n'
    '  "answer": "<one of A, B, C, D>"\n'
    "}\n"
    "```"
)

_CHALLENGER_PROPOSAL_HINT_HEADER = (
    "Here are some candidate regions that may be worth examining (format "
    "[x1, y1, x2, y2] on a 0-1000 scale, the same format the "
    "image_zoom_in_tool expects). Treat them as hints, not requirements:\n"
)

# --- code_interpreter regime ---------------------------------------------------
# Qwen3-convention spec ("arguments" key, like ZOOM_IN_TOOL_SPEC).
CODE_INTERPRETER_TOOL_SPEC = (
    '{ "type":"function", "function": {"name": "code_interpreter", '
    '"description": "A tool for executing Python code in a persistent '
    'sandbox. The image under discussion is pre-loaded as the PIL Image '
    'variable `image_clue_0` - it is ALREADY an opened PIL Image object, so '
    'do NOT call Image.open() on it or on any file path (no image files '
    'exist on disk). Variables you define persist across calls within the '
    'session. Standard output (print) is returned as text; call plt.show() '
    'after plotting or displaying an image to have the figure returned to '
    'you as an image. numpy, PIL and matplotlib are available.", '
    '"arguments": {"type": "object", "properties": {"code": {"type": '
    '"string", "description": "The Python code to execute."}}, "required": '
    '["code"]}}}'
)

_SOLVER_SYSTEM_CODE = """
Your role is that of a research assistant specializing in visual information. Answer
questions about images by looking at them closely and then using research tools. Please
follow this structured thinking process and show your work.

Start an iterative loop for each question:

- **First, look closely:** Begin with a detailed description of the image, paying attention to the user's question. List what you can tell just by looking, and what you'll need to look up.
- **Next, find information:** Use a tool to research the things you need to find out.
- **Then, review the findings:** Carefully analyze what the tool tells you and decide on your next action.

Continue this loop until your research is complete.

To finish, bring everything together in a clear, synthesized answer that fully responds to the user's question.

# Tools
You may call one or more functions to assist with the user query.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{ "type":"function", "function": {"name": "code_interpreter", "description": "A tool for executing Python code in a persistent sandbox. The image under discussion is pre-loaded as the PIL Image variable `image_clue_0` - it is ALREADY an opened PIL Image object, so do NOT call Image.open() on it or on any file path (no image files exist on disk). Variables you define persist across calls within the session. Standard output (print) is returned as text; call plt.show() after plotting or displaying an image to have the figure returned to you as an image. numpy, PIL and matplotlib are available.", "arguments": {"type": "object", "properties": {"code": {"type": "string", "description": "The Python code to execute."}}, "required": ["code"] } } }
</tools>

The image is pre-loaded in the sandbox as the PIL Image variable `image_clue_0` (check `image_clue_0.size` for its width and height in pixels); it is already an opened PIL Image, so do NOT call Image.open() or use file paths - no image files exist in the sandbox. Write Python to crop, enlarge, enhance, or annotate interesting regions, and call plt.show() to view the result.

For each function call, return a JSON object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
"""

_CHALLENGER_CODE_SYSTEM = """You are an expert at writing visual reasoning multiple-choice questions.

Your job is to author **one** challenging multiple-choice question (four
options A-D) that requires fine-grained visual examination of the image to
answer correctly. The question must be answerable purely from the image,
and the gold answer must be unambiguous.

You will receive **only the image** -- no candidate regions, no hints. You
must explore the image yourself by repeatedly calling **code_interpreter**
to inspect regions that look interesting (small text, faces, objects in
clutter, fine textures, partially occluded items, etc.) and decide what to
ask based on what you discover.

Workflow -- you MUST follow these steps in order:

1. **Explore.** Survey the full image, then call **code_interpreter** to
   look closely at at least one region you believe is worth a closer look.
   The image is pre-loaded in the sandbox as the PIL Image variable
   `image_clue_0` (check `image_clue_0.size` for its width and height in
   pixels): write Python that crops, enlarges, or enhances it (e.g.
   `image_clue_0.crop((x1, y1, x2, y2))`) and call plt.show() to view the
   result. You may make several calls across multiple turns to inspect
   different parts of the image. Do NOT propose the final MCQ until you
   have actually inspected the image with the tool.
2. **Synthesize.** Once you have gathered enough detail from your
   inspections, decide on a question that hinges on something you observed
   in the close-up views.
3. **Emit.** When -- and only when -- you are ready to finalize, stop
   calling tools and output a single fenced ```json ... ``` block with
   keys ``question`` / ``options`` (A-D) / ``answer`` (one letter). The
   JSON block is the signal that you are done; do not emit it earlier.

# Tools
You may call one or more functions to assist with your task.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{ "type":"function", "function": {"name": "code_interpreter", "description": "A tool for executing Python code in a persistent sandbox. The image under discussion is pre-loaded as the PIL Image variable `image_clue_0` - it is ALREADY an opened PIL Image object, so do NOT call Image.open() on it or on any file path (no image files exist on disk). Variables you define persist across calls within the session. Standard output (print) is returned as text; call plt.show() after plotting or displaying an image to have the figure returned to you as an image. numpy, PIL and matplotlib are available.", "arguments": {"type": "object", "properties": {"code": {"type": "string", "description": "The Python code to execute."}}, "required": ["code"] } } }
</tools>

For each function call, return a JSON object with function name and arguments
within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
"""

_CHALLENGER_CODE_USER = (
    "Write **exactly one** multiple-choice question with **four options A-D** "
    "about the image. The question must be answerable purely from the image "
    "(no outside knowledge), and the gold answer must be unambiguous."
    "\n\n"
    "You are NOT given any candidate regions. Explore the image freely: "
    "think first, then call code_interpreter to crop, enlarge, or enhance "
    "regions you find interesting (the image is pre-loaded as the PIL Image "
    "variable `image_clue_0`, in absolute pixel coordinates; call plt.show() "
    "to view anything you create). Make at least one tool call and review "
    "the result(s) before finalizing the MCQ as a fenced ```json ... ``` "
    "block."
    "\n\n"
    "When you finalize, the JSON block must look like:\n"
    "\n"
    "```json\n"
    "{\n"
    '  "question": "<question text only, no options>",\n'
    '  "options": {"A": "...", "B": "...", "C": "...", "D": "..."},\n'
    '  "answer": "<one of A, B, C, D>"\n'
    "}\n"
    "```"
)


# The pyvision-regime literals (solver user template, grounding hint,
# challenger trio) live in models/pyvision_prompts.py — family-neutral
# reference text shared with qwen2_5_vl; imported above.


QWEN3_VL = register_model(ModelPlugin(
    name="qwen3_vl",
    hf_model_types=("qwen3_vl", "qwen3_vl_moe"),
    image_factor=32,
    min_pixels=56 * 56,
    max_pixels=12_845_056,
    crop_min_pixels=256 * 32 * 32,
    bbox_is_relative=True,
    clamp_zoom_bbox=True,
    tool_specs={
        "image_zoom_in_tool": ZOOM_IN_TOOL_SPEC,
        "code_interpreter": CODE_INTERPRETER_TOOL_SPEC,
    },
    prompts={
        PROMPT_SOLVER_SYSTEM_TOOL: _SOLVER_SYSTEM_TOOL,
        PROMPT_CHALLENGER_ZOOM_SYSTEM: _CHALLENGER_ZOOM_SYSTEM,
        PROMPT_CHALLENGER_ZOOM_FREE_SYSTEM: _CHALLENGER_ZOOM_FREE_SYSTEM,
        PROMPT_CHALLENGER_ZOOM_FREE_USER: _CHALLENGER_ZOOM_FREE_USER,
        PROMPT_CHALLENGER_PROPOSAL_HINT_HEADER: _CHALLENGER_PROPOSAL_HINT_HEADER,
        PROMPT_SOLVER_SYSTEM_CODE: _SOLVER_SYSTEM_CODE,
        PROMPT_CHALLENGER_CODE_SYSTEM: _CHALLENGER_CODE_SYSTEM,
        PROMPT_CHALLENGER_CODE_USER: _CHALLENGER_CODE_USER,
        PROMPT_SOLVER_USER_PYVISION: _SOLVER_USER_PYVISION,
        PROMPT_PYVISION_GROUNDING_HINT: _PYVISION_GROUNDING_HINT,
        PROMPT_CHALLENGER_USER_PYVISION: _CHALLENGER_USER_PYVISION,
        PROMPT_CHALLENGER_PYVISION_GROUNDING_HINT: _CHALLENGER_PYVISION_GROUNDING_HINT,
        PROMPT_CHALLENGER_PYVISION_FINALIZE_NUDGE: _CHALLENGER_PYVISION_FINALIZE_NUDGE,
        # No PROMPT_CHALLENGER_CODE_FINALIZE_NUDGE: Qwen3-VL commits the MCQ
        # unprompted (same rationale as challenger_finalize_nudge=None).
    },
    challenger_finalize_nudge=None,
    default_serve={
        "mem-fraction-static": 0.75,
        "max-running-requests": 128,
        "chunked-prefill-size": 4096,
        "cuda-graph-max-bs": 64,
    },
))

__all__ = ["QWEN3_VL", "ZOOM_IN_TOOL_SPEC", "CODE_INTERPRETER_TOOL_SPEC"]
