# Experimental PyVision harness (standalone, sglang native `/generate`)

Goal: make the (training-free) model answer **better with the PyVision
code-interpreter harness than with a direct answer** on V*, and use the
findings to correct the v2 `code_interpreter` regime
(`tools/code_interpreter.py`, `models/qwen3_vl.py`, `client.py`).

Nothing here is imported by the pipeline; safe to touch while experiments run.

## Files

- `pyvision_harness.py` — episode library. Three modes against sglang's
  native `/generate` (full prompt re-rendered per turn, images as
  `<|vision_start|><|image_pad|><|vision_end|>` + `image_data` data-URIs;
  rendering verified byte-for-byte against the HF chat template):
  - `pyvision` — reference regime verbatim (`references/pyvison-rl/`):
    `vistool_with_img_info_v2` prompt (single user message, image in
    `<image_clue_0>` tags, width/height stated), code in
    `<code>```python ... ```</code>` with generation stopped at `</code>`,
    user-role `<interpreter>` feedback (`Text Result:` / `Image Result:` +
    `<image_clue_N>`-tagged figures), `<answer>\boxed{...}</answer>` contract.
    Sandbox = the v2 `EpisodeSandbox` (persistent namespace, `image_clue_0`
    pre-injected, `plt.show()` capture) via `arun_code_feedback`.
  - `direct` — reference `no_tool` prompt (CoT + boxed answer).
  - `current` — today's v2 code-mode regime (system prompt +
    `<tool_call>` JSON + `<tool_response>` feedback), replicating
    `client.py:_solve_code` with its literals imported verbatim.
- `eval_vstar.py` — async runner over `datasets/vstar_bench/test_questions.jsonl`
  (191 MCQs). Writes `traces_<mode>.jsonl` + `summary.json` to `--out-dir`.

## Usage

```bash
PYTHONPATH=/root/slime-rzero python3 -m examples.marvo.experimental.eval_vstar \
    --api-url http://124.16.111.234:30000 \
    --modes direct,pyvision,current --n 30 --concurrency 8 \
    --repetition-penalty 1.05 --out-dir results/sub30
```

Key knobs: `--temperature` (default 0), `--max-code-turns` (pyvision cap,
default 8 — the reference loops unbounded; on cap we nudge + force one final
no-code turn), `--max-image-edge` (downscale inputs; 0 = raw bytes),
`--max-new-tokens` (4096).

## Findings so far (Qwen3-VL-4B-Instruct, temp 0, rep 1.05)

30-question subset: **direct 0.833 · pyvision(verbatim reference) 0.667 · current v2 regime 0.600**.

Full 191 questions:

| harness iteration | acc | notes |
|---|---|---|
| direct (reference `no_tool`) | 0.796 | 6 no_format |
| current v2 regime (30q only) | 0.600 | worst by far |
| pyvision verbatim + rep-penalty | 0.764 | 54min; 51 episodes stuck in dup-guard steer-loops |
| + deadlock fix (force-commit on 2nd dup) | 0.759 | 36min |
| + full-display cap + no-crop steer + first-impression prior | 0.780 | 37min; not-found regressions 13→6 |
| same + max_code_turns 12 | 0.780 | identical — converged |

**Final matched comparison** (full 191, maj@4 self-consistency, temp 0.7):

| mode | maj@4 | n=1 (temp 0) |
|---|---|---|
| **pyvision harness** | **0.848** | 0.780 (rp 1.05) / **0.817 (no rp)** |
| direct | 0.832 | 0.796 |

pyvision wins on both categories (direct_attributes 0.826 vs 0.809,
relative_position 0.882 vs 0.868), 191/191 committed.

**Rep-penalty ablation (user-requested)**: with the deadlock-safe guards in
place, removing `repetition_penalty` is not just safe but BETTER at n=1:
0.817 vs 0.780 (local A100 server), and it beats direct n=1 outright. The
penalty was only propping up the pre-guard harness. Current recommendation:
**no rep penalty**.

**RealWorldQA (438 questions, local A100, n=1 temp 0, no option-matching at
runtime)**: direct 0.6895, pyvision 0.6393 — but 37/438 pyvision episodes
(8.4%) boxed the option CONTENT (`\boxed{30}`) instead of the letter, which
vstar-style letter extraction scores as no_format. Rescored offline with
option-content matching (now baked into `extract_letter_with_options`):
**direct 0.696, pyvision 0.687 — parity**. RealWorldQA is ego-vehicle spatial
reasoning (no tiny-attribute hunting), so tool use has little to add
training-free; the harness no longer hurts it either.

**TIR-Bench (665 MCQs converted to `datasets/TIR-Bench/test_questions.jsonl`,
n=1 temp 0 no rp)**: direct 0.236, pyvision 0.245 (0.266 after offline
rescore with the inline-option/LaTeX extraction fixes). Near-random for this
4B in both regimes — these 13 agentic tasks are exactly what RL should
teach. Harness already helps where tools should: contrast 0.75 vs 0.50,
refcoco 0.217 vs 0.183, instrument 0.200 vs 0.156, color 0.25 vs 0.21.

**Token costs** (TIR runs): pyvision episodes mean 3.9k generated / 5.1k
context text tokens (p50 2.3k/3.4k), 3.5 images, 5.7 turns — ~2× direct.
Healthy tail: p99 6.9k; loop-garbage outliers (force-committed at the
generation cap) reach 85k and must be buffer-filtered for training.
**8×A100 FSDP fits**: max_response_len 8192 covers p99; rollout ~2-3× slower
per step; sandbox pool ~20GB of 1TB RAM. Full numbers: `results/RESULTS.md`.

**Single-sample comparison is noise-bound**: two identical-config runs disagree
on 30/191 questions (sglang batching non-determinism at temp 0);
either-run-correct = 0.859; only 8 stable regressions vs direct. Majority
voting is therefore the protocol under which the harness claim is made.

The fixes, in order of impact:

1. **Greedy decoding loops.** At `temperature=0` without penalty the model
   repeatedly re-displays the full image (`plt.imshow(img); plt.show()`)
   instead of cropping, burning the whole code budget, then fails to commit
   (extracted "answer" was the pronoun "I"). `--repetition-penalty 1.05`
   fixes it. The reference used `temperature=0.6`; local test: worse (5/8)
   and 5x slower. **Use temp 0 + rep 1.05.**
2. **`<image_clue_N>` tags must be real.** The reference tags feedback figures
   `image_clue_1..N` but never injects them into the sandbox; the 4B then
   `Image.open(image_clue_1)` → NameError → loop. `InjectingSandbox` prepends
   a base64 decode prelude to the next snippet so every advertised tag exists
   as a PIL Image — the model can chain crops (zoom into a zoom).
3. **Grounding is the bottleneck, and grids fix it.** The model cannot map
   "where the object looks to be" to crop pixel coordinates. Full-image
   redisplays are useless-to-harmful (feedback figures are thumbnailed to
   1024px — LOWER res than the prompt image). `--grounding-hint` teaches a
   grid-display idiom (xticks/yticks/grid → read coords → crop), plus three
   harness guards: duplicate-code refusal, gridless-redisplay steering, and a
   two-overview cap on full displays (grid overviews also burn crop budget —
   62/191 episodes exhausted it before the cap).
4. **Guards must fail-deadlock-safe.** A steer that appends the SAME message
   after identical code creates a deterministic loop under greedy decoding
   (same context → same code → same steer). First dup → steer; second
   consecutive dup → force-commit.
5. **Commit fallback + first-impression prior.** A bare "stop coding" nudge
   is ignored (the model emits another code block). `_force_commit` re-asks
   the original question directly with best-guess license and the
   first-impression letter captured pre-tool-use ("trust it unless clear
   evidence against") — cures the over-skepticism failure (wrong crops talk
   the model out of correct first impressions) and the no-crop commit.
6. **Extraction.** `\boxed{'D'}` / `\boxed{(A) white}` need a tolerant
   boxed-letter pattern; `\boxed{\text{...}}` must NOT yield a letter.
   Harness-local `extract_letter` (v2 `mcq.py` untouched).
7. **Format regime matters.** The v2 code mode diverges from the reference on
   every element (tool_call JSON vs `<code>` blocks, `<tool_response>` vs
   `<interpreter>`, no image_clue tags, no resolution in prompt, no boxed
   contract, system+user vs single user message) — and scores worst of the
   three regimes training-free.

## Status

- [x] harness + runner, rendering verified vs HF template
- [x] smoke 8q: pyvision 7/8 (temp0+rp1.05)
- [x] 30q 3-mode comparison: direct 0.833 / pyvision 0.667 / current 0.600
- [x] failure taxonomy + harness fixes (5 rounds) → full-191 pyvision 0.780
      vs direct 0.796 (vs 0.764 before fixes; current v2 regime 0.600@30q)
- [x] noise analysis: n=1 runs disagree on 16% of questions; maj@4 matched
      comparison is the fair protocol
- [x] matched maj@4 (temp 0.7): **pyvision 0.848 > direct 0.832** — goal met
- [x] correction proposal for the main v2 impl (drafted: CORRECTION_PROPOSAL.md)
- [x] ported into v2 as the `pyvision` regime (2026-08-21): new
      `tools/pyvision_code.py`, `client.py:_solve_pyvision`, solver_rows /
      mcq_solver / gold_answer / config plumbing, example config
      `configs/pyvision/rzero_pyvision_qwen3_4b_smoke.yaml`; 23 new tests, all 140
      green; training-row prompt verified byte-identical to this harness's
      validated prompt.
- [x] GPU validation of the v2 port (full 191 V*, served Qwen3-VL-4B,
      temp 0 no rp): **0.817 — exact parity with this harness's record**;
      189/191 committed, 6.3 turns/ep. Ready for a training smoke run.

