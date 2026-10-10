# Integrating the pyvision regime: patch v2 in place, or fork a `visual_rzero_v3`?

Research note, 2026-08-21. Companion to `CORRECTION_PROPOSAL.md` (what to
change) — this file is about *where* the change should live. No code written.

## Verdict

**Patch v2 in place, additively, as a new regime (`code_pyvision`) alongside
the existing `code` mode. Do NOT fork a v3 directory.**

The delta the experimental harness proved out is an *interaction regime*, not
an architecture — and regime variation is exactly what the v2 plugin design
(registries, per-mode prompt baking, mode dispatch) was built to absorb. A v3
fork would copy the orchestrator, resume/sentinel machinery, eval phase,
viewers, and the 59+ pinning tests (~5k lines) to change ~6 files' worth of
behavior, and every future fix would land twice. The v1→v2 fork was justified
by an architectural change (monolith scripts → plugin registries); no such
change is on the table here.

## The regime delta (experimental harness vs `tools/code_interpreter.py` today)

| element | v2 `code` mode now | proven pyvision regime |
|---|---|---|
| prompt shape | system `_SOLVER_SYSTEM_CODE` + user | single user message, no system (`vistool_with_img_info_v2` with `{query}/{width}/{height}`) |
| image in prompt | plain `<image>` | wrapped in `<image_clue_0>…</image_clue_0>` text tags |
| code call | `<tool_call>{json}</tool_call>` | `<code>```python … ```</code>`, generation stopped at `</code>` |
| feedback | `<tool_response>…</tool_response>` | user-role `<interpreter>` with `Text Result:` / `Image Result:` + `<image_clue_N>`-tagged figures |
| answer contract | `<answer>(X)</answer>` | `<answer>\boxed{X}</answer>` (tolerant boxed extraction) |
| feedback figures | shown but NOT re-injected | injected as real `image_clue_N` PIL vars (chained zooms) |
| loop control | passive `CODE_FINALIZE_NUDGE` (ignored) | dup-code / gridless-redisplay / full-display guards + force-commit re-ask |
| commit aid | none | first-impression prior surfaced at commit |
| eval decoding | temp 0 + rep 1.05 | temp 0, NO rep penalty (0.817 vs 0.780) |

Measured consequence (V*, full 191, Qwen3-VL-4B): v2 regime 0.600@30q;
pyvision harness 0.817 n=1 / 0.848 maj@4 vs direct 0.796/0.832.

## How the delta maps onto v2 extension points (all additive)

1. **New tool** `tools/pyvision_code.py` (~300 lines): the `Tool` interface
   (`parse_calls` / `execute` / `render_blocks`) fits the pyvision turn
   exactly — parse `<code>` blocks, execute via `EpisodeSandbox` **unchanged**,
   render `<interpreter>` blocks. The image_clue_N injection uses the
   experimental harness's proven zero-touch variant (base64 prelude prepended
   to the next snippet), so `tools/sandbox.py` needs no new operation.
2. **New prompt keys** in `models/base.py` + verbatim literals in
   `models/qwen3_vl.py` (copied from `references/pyvison-rl/`, per the
   verbatim-prompt rule). New pin test file; existing pins untouched.
3. **`data/solver_rows.py`**: one `code_pyvision` branch baking
   single-user-message rows (no system), image placeholder wrapped in
   `<image_clue_0>` tags, width/height filled at collect time (collect.py
   already decodes the image).
4. **`agents/mcq_solver.py`**: one mode branch — `is_terminal` on `<answer>`,
   per-episode stop string `</code>` (engine already copies sampling_params
   per episode and slime passes `stop` through to sglang `/generate`; no
   slime change), no per-turn reminder.
5. **Guards**: the one place the engine needs a small additive extension —
   a per-episode hook consulted between parse and execute (steer / stop).
   For *training*, 2nd-consecutive-dup can simply end the episode (loop
   trajectories are buffer garbage anyway); the full force-commit re-ask
   matters for the HTTP path (6).
6. **`client.py`**: `_solve_code_pyvision` (~150 lines) mirroring the
   experimental episode loop including guards + force-commit + first-
   impression prior. This path serves reward scoring, the difficulty filter,
   and eval — fidelity here is what makes training/eval consistent.
7. **`mcq.py`**: tolerant boxed-letter extraction (`\boxed{'D'}`,
   `\boxed{(A) white}`). Strictly-better extraction; keep it minimal (per
   the "don't over-combat extraction" call).
8. **`config.py`**: extend mode enums (`code_pyvision`,
   `code_pyvision_both`, eval `modes`, `reward_solver_primary_mode`).

Estimate: ~800 new lines, ~120 modified, **zero behavioral change to existing
modes** — safe even with a live experiment, because nothing the running
configs reference is edited (a crash-resume re-imports the package, so this
matters).

## What tips toward v3 (and isn't true today)

A fork would be right if we were also: dropping the zoom/direct regimes,
changing the slime integration itself (token-in/token-out rollout, different
buffer schema), or restructuring the parquet rows. None of that is proposed.
If a later need is real (e.g. native `/generate` for the HTTP path for perf),
that is still in-place evolution.

Keeping both regimes in one tree is also worth money: the old `code` mode
stays reproducible (two existing code-mode runs), and old-vs-new A/B runs
share one orchestrator, one eval phase, one viewer stack.

## Open items to decide at implementation time

- Challenger `tool_code_free` variant: leave on the `<tool_call>` regime
  initially (different task, working, acc_margin runs depend on it); migrate
  later under the same pattern if desired.
- Buffer filter for generation-cap episodes (loop garbage reaches 85k
  tokens): engine already marks them `TRUNCATED`; confirm slime drops or
  downweights truncated samples, else add an explicit filter.
- Stdout feedback budget: reference uses 400 chars head/tail, v2 sandbox
  caps at 2000 — pick one and pin it (fidelity argues 400).
- Training-time rollout sampling stays temp 1.0 (GRPO); "no rep penalty" is
  an eval/decoding decision for the served Solver paths.
