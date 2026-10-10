# Correcting the v2 `code_interpreter` regime — proposal

Evidence: `experimental/` harness on V* (Qwen3-VL-4B-Instruct), full 191 questions.

| regime | n=1 (temp 0) | maj@4 (temp 0.7) |
|---|---|---|
| direct (reference `no_tool`) | 0.796 | 0.832 |
| pyvision reference verbatim + rep-penalty | 0.764 | — |
| **pyvision + all harness fixes** | 0.780 | **0.848** |
| current v2 `<tool_call>` regime (30q only) | 0.600 | — |

Under the matched self-consistency protocol the corrected pyvision harness
beats direct (0.848 vs 0.832; wins both categories); at n=1 it is at parity
(0.780 vs 0.796, run noise ±0.02 — two identical runs disagree on 16% of
questions). The current v2 code mode is the worst regime by a wide margin.
The gap is entirely the interaction regime — the v2 `EpisodeSandbox`
executor is already a faithful port. The harness-level fixes below close it.

## 1. Adopt the PyVision wire format for code mode

Replace, for the Solver's code mode:

- system prompt `_SOLVER_SYSTEM_CODE` + `USER_PROMPT_CODE`
  (`models/qwen3_vl.py:192-220`, `client.py:60-63`)
- `<tool_call>{json}</tool_call>` calls parsed by
  `CodeInterpreterTool.parse_calls` / `parse_first_call_lenient`
- `<tool_response>` feedback blocks (`tools/code_interpreter.py:172-181`,
  `client.py:369-394`, `agents/engine.py` observation rendering)

with the reference regime (`references/pyvison-rl/`):

- single user message, no system message: `vistool_with_img_info_v2` filled
  with `{query}`/`{width}`/`{height}`; image wrapped in
  `<image_clue_0>…</image_clue_0>` text tags
- code in `<code>```python … ```</code>` blocks; generation stops at
  `</code>`; extraction = `split("```python")[-1].split("```")[0]`
- feedback as a user-role `<interpreter>` message:
  `<interpreter>\nText Result:\n{stdout}\nImage Result:\n<image_clue_N>fig</image_clue_N>…</interpreter>`
  (errors: `<interpreter>Error:\n…</interpreter>`); figures tagged with a
  running `image_clue_N` index; stdout head/tail-truncated to 400 chars
- final answer `<answer>\boxed{…}</answer>`; tolerate `\boxed{'D'}` /
  `\boxed{(A) white}` in letter extraction (`mcq.extract_mc_letter`'s boxed
  pattern only matches a bare letter — extend it or pre-normalize)

Touch points: `models/base.py` prompt keys, `models/qwen3_vl.py` /
`models/qwen2_5_vl.py` literals (pinned by `tests/test_code_prompts_pinned.py`
— update pins deliberately), `tools/code_interpreter.py` parsing + feedback
rendering, `client.py:_solve_code`, `agents/engine.py` terminal/stop logic
(`</code>` stop token) and observation encoding, `agents/mcq_solver.py`
hooks, `data/solver_rows.py` training-row prompts.

**Training alignment caveat:** whatever regime eval uses, Solver training
rows must bake the same one (`data/solver_rows.py`) — the round-trip
consistency rule from the v2 refactor applies. This is a regime migration,
not an eval-only patch: existing code-mode checkpoints won't match the new
format.

## 2. Make `<image_clue_N>` real (sandbox injection)

The reference tags feedback figures `image_clue_1..N` but never injects them;
the 4B trusts the tags and NameErrors in a loop (top failure class). Fix:
after each execution, inject returned figures into the episode namespace as
`image_clue_{N}` PIL Images. In v2 terms this is a new `EpisodeSandbox`
operation (e.g. an `inject` task type on the worker) or the experimental
harness's zero-touch variant (base64 decode prelude prepended to the next
snippet — see `experimental/pyvision_harness.py:InjectingSandbox`). The
prelude variant needs no sandbox changes and is proven; a native `inject` is
cleaner long-term. Side benefit: the model can chain crops (zoom into a
zoom), which the traces show it immediately exploits.

## 3. Grounding scaffold for training-free use

The dominant residual failure is coordinate grounding: the model can't turn
"the object is over there" into crop pixels, and full-image redisplays are
harmful (feedback figures are thumbnailed to 1024px — lower res than the
prompt image — so small objects vanish). Four cheap mechanisms:

- **Grid idiom in the prompt** (`GROUNDING_HINT` in the experimental
  harness): display with `xticks/yticks/grid`, read coordinates, then crop.
- **Duplicate-code guard, deadlock-safe**: identical code twice → steer once;
  a second CONSECUTIVE duplicate means greedy decoding is stuck (same
  context → same code → same steer → same code…, observed at 12-17
  consecutive steers per episode) → force-commit. Never steer the same way
  twice.
- **Gridless-redisplay guard**: allow one overview; steer any later
  full-image display that neither crops nor grids.
- **Full-display cap**: even GRID overviews burn the budget crops need
  (62/191 episodes exhausted 8 executions pre-cap). Allow two overviews,
  then steer.

For RL training these guards also double as data-quality machinery: episodes
that loop on identical code are exactly the trajectories you don't want in
the buffer, and the steer messages teach recovery.

## 4. Commit fallback + first-impression prior + decoding

- On code-budget exhaustion, don't append a passive nudge (the model emits
  another code block); re-ask the original question directly with best-guess
  license ("the object IS in the image"). v2's existing `CODE_FINALIZE_NUDGE`
  (`client.py:67-72`) should adopt this wording.
- **First-impression prior**: one cheap direct generation before tool use;
  surface the letter only at commit time ("trust it unless clear evidence
  against"). Wrong crops otherwise talk the model out of correct first
  impressions (13 of 25 n=1 regressions had "object not found" language;
  6 after the prior).
- Decode with `temperature=0 + repetition_penalty=1.05` for eval. Greedy
  without the penalty loops; the reference's `temperature=0.6` was both less
  accurate and ~5x slower.
- **Self-consistency is where the harness wins**: single-sample V* is
  noise-bound (identical temp-0 runs disagree on 16% of questions via sglang
  batching non-determinism). Tool-use gains concentrate in the
  majority-vote regime: pyvision maj@4 0.848 vs direct maj@4 0.832.

## Suggested rollout order

1. Land the wire-format migration (§1) + injection (§2) together — they
   define the new training regime. Update pinned prompt tests.
2. Add the guards + commit fallback (§3 guards, §4) to
   `client.py`/`agents/engine.py`.
3. Re-run round-0 evals; expect code mode ≥ direct on V* training-free,
   versus 0.600 vs 0.833 today.
