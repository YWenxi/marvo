"""Family-neutral pyvision-regime prompt literals (reference PyVision-RL wire).

The pyvision regime's prompts are NOT model-family specific — they are the
reference PyVision-RL wire format (``references/pyvison-rl/``), shared by the
``qwen3_vl`` and ``qwen2_5_vl`` plugins so the two families serve byte-identical
text and cannot drift:

* ``SOLVER_USER_PYVISION`` — the reference ``vistool_with_img_info_v2``
  template (references/pyvison-rl/prompt_template_vis.json) with its
  ``{query}``/``{width}``/``{height}`` placeholders and doubled braces intact
  (used with ``.format()``). Pinned BYTE-FOR-BYTE against the JSON by
  tests/test_pyvision_prompts_pinned.py.
* ``PYVISION_GROUNDING_HINT`` — the experimental harness's grid-display
  scaffold (experimental/pyvision_harness.py GROUNDING_HINT); pinned against
  it. Appended UNLESS the run is strict-reference (then the model sees the
  verbatim template only).
* The challenger trio — the same wire conventions re-pointed at MCQ AUTHORING
  (fenced-json finalize contract instead of ``<answer>\boxed``). New literals
  (2026-08-26) — NOT reference-verbatim; pinned by
  tests/test_pyvision_challenger.py.

Raw strings: keep the backslashes literal.
"""

SOLVER_USER_PYVISION = r"""You are an agent - please keep going until the user’s query is completely resolved, before ending your turn and yielding back to the user. Only terminate your turn when you are sure that the problem is solved. 

Solve the following problem step by step. You now have the ability to selectively write executable Python code to enhance your reasoning process. The Python code will be executed by an external sandbox. 

You MUST plan extensively before each function call, and reflect extensively on the outcomes of the previous function calls. DO NOT do this entire process by making function calls only, as this can impair your ability to solve the problem and think insightfully.

For all the provided images, in order, the i-th image has already been read into the global variable `image_clue_i` using the PIL.Image.open() function. When writing Python code, you can directly use these variables without needing to read them again.

Since you are dealing with the vision-related question answering task, you MUST use the python tool (e.g., matplotlib library) to analyze or transform images whenever it could improve your understanding or aid your reasoning. This includes but is not limited to zooming in, rotating, adjusting contrast, computing statistics, or isolating features. 

Note that when you use matplotlib to visualize data or further process images, you need to use plt.show() to display these images; there is no need to save them. Do not use image processing libraries like cv2 or PIL. If you want to check the value of a variable, you MUST use print() to check it.

The output (wrapped in `<interpreter>output_str</interpreter>`) can be returned to aid your reasoning and help you arrive at the final answer. The Python code should be complete scripts, including necessary imports. 
Each code snippet is wrapped with `<code>
```python
code snippet
```
</code>`.
The last part of your response should be in the following format:
<answer>
\boxed{{'The final answer goes here.'}}
</answer>

*image resolution:*

Image Width: {width}; Image Height: {height}

*user question:*
Answer the following Problem with an image provided and put the answer in the format of \boxed{{answer}}

{query}

Remember to place the final answer in the last part using the format: 
<answer>
\boxed{{'The final answer goes here.'}}
</answer>"""

PYVISION_GROUNDING_HINT = r"""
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

CHALLENGER_USER_PYVISION = r"""You are an agent - please keep going until the user’s query is completely resolved, before ending your turn and yielding back to the user. Only terminate your turn when you are sure that the problem is solved.

Your task: author **exactly one** challenging multiple-choice question (four options A-D) about the image. The question must require fine-grained visual examination of the image to answer correctly, must be answerable purely from the image (no outside knowledge), and the gold answer must be unambiguous.

You now have the ability to selectively write executable Python code to enhance your inspection of the image. The Python code will be executed by an external sandbox.

You MUST plan extensively before each function call, and reflect extensively on the outcomes of the previous function calls. DO NOT do this entire process by making function calls only, as this can impair your ability to explore the image and think insightfully.

For all the provided images, in order, the i-th image has already been read into the global variable `image_clue_i` using the PIL.Image.open() function. When writing Python code, you can directly use these variables without needing to read them again.

You MUST use the python tool (e.g., matplotlib library) to inspect the image before authoring the question — zoom into at least one region that looks interesting (small text, faces, objects in clutter, fine textures, partially occluded items, etc.) and base the question on something you observed in the close-up views. This includes but is not limited to zooming in, rotating, adjusting contrast, computing statistics, or isolating features.

Note that when you use matplotlib to visualize data or further process images, you need to use plt.show() to display these images; there is no need to save them. Do not use image processing libraries like cv2 or PIL. If you want to check the value of a variable, you MUST use print() to check it.

The output (wrapped in `<interpreter>output_str</interpreter>`) can be returned to aid your inspection. The Python code should be complete scripts, including necessary imports.
Each code snippet is wrapped with `<code>
```python
code snippet
```
</code>`.

*image resolution:*

Image Width: {width}; Image Height: {height}

*your task:*
Explore the image with code first; do NOT propose the final MCQ until you have inspected at least one cropped region with the tool. When — and only when — you are ready to finalize, stop writing code and output a single fenced ```json ... ``` block with keys "question" (question text only, no options), "options" (A-D), "answer" (one letter):

```json
{{
  "question": "<question text only, no options>",
  "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
  "answer": "<one of A, B, C, D>"
}}
```

The JSON block is the signal that you are done; do not emit it earlier."""

CHALLENGER_PYVISION_GROUNDING_HINT = r"""
When you need to look closely at something in the image, follow this workflow:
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
Never re-display a view you have already seen; every display should either be a grid overview or a NEW crop."""

CHALLENGER_PYVISION_FINALIZE_NUDGE = (
    "Stop — do NOT write any more code. Based on everything you have observed "
    "so far, author the MCQ now.\n\n"
    "Output a single fenced ```json ... ``` block with keys \"question\" "
    "(question text only, no options), \"options\" (A-D), \"answer\" (one "
    "letter) — and nothing after it. If you are unsure about any detail, base "
    "the question on whatever you saw most clearly in your inspections."
)

__all__ = [
    "SOLVER_USER_PYVISION",
    "PYVISION_GROUNDING_HINT",
    "CHALLENGER_USER_PYVISION",
    "CHALLENGER_PYVISION_GROUNDING_HINT",
    "CHALLENGER_PYVISION_FINALIZE_NUDGE",
]
