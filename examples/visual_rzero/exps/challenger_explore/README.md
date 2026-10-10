## Pipeline

The Challenger pipeline is composed of three pluggable steps, each registered in
its own module:

1. **Proposer** (`regional_propose.py`) — image → list of `(x1, y1, x2, y2)`
   bboxes. Register a candidate with `@register_proposer("name")`.
2. **Filter** (`regional_propose.py`) — `(image, bboxes) → bboxes`. Register
   with `@register_filter("name")`.
3. **Challenger** (`challenger.py`) — `(image, bboxes) → MCQs in V* schema`.
   Register with `@register_challenger("name")`. Seeded variants:
   - `naive` — one VLM call from the image alone (proposals not surfaced).
   - `naive_proposal_in_prompt` — one VLM call, bboxes listed in the prompt.
   - `tool_zoom_in` — multi-turn loop where the VLM can call
     `image_zoom_in_tool` (Qwen3-VL spec) to inspect regions before writing
     the MCQ. Proposals are surfaced as 0-1000 relative-scale hints.
   - `tool_zoom_in_sample` — same multi-turn loop, but each roll randomly
     samples `sample_k` (default 4) bboxes from the filter output before
     handing them to the model. Pairs naturally with a high-recall
     proposer/filter (e.g. `selective_search` `top_n=128` + `info_intensity`).
   - `tool_zoom_in_free` — same multi-turn loop, but no external proposals
     are surfaced at all; the VLM explores the image freely via
     `image_zoom_in_tool` and proposes the MCQ from what it finds. Pairs
     with the `noop` proposer to skip selective search entirely.
   - `tool_zoom_in_solution` — `tool_zoom_in_sample` extended with a
     region-grounded `solution_path` field on every emitted MCQ. The
     challenger must finalize with an ordered list of
     `{bbox_2d (0-1000), label, observation}` steps describing how a
     Solver should walk the regions to reach the gold answer. Pairs with
     `selective_search` + `info_intensity` (recall-heavy) so each roll
     gets a varied bbox-hint subsample to ground the path in.

   Proposer variants (`regional_propose.py`):
   - `selective_search` — OpenCV ximgproc Selective Search.
   - `noop` — emits no bboxes; pairs with `tool_zoom_in_free`.

   Filter variants (`regional_propose.py`):
   - `passthrough` — no-op.
   - `info_intensity` — keeps mid-sized, edge-rich, textured boxes and runs
     NMS by area; mirrors the `info_intensity` pipeline in
     `selective_search_with_filters.ipynb`.

   Either way the driver still saves the bboxes on the record so the viewer
   can overlay them.

Each module exposes a registry (`PROPOSERS`, `FILTERS`, `CHALLENGERS`) and the
`run_challenger.py` driver selects them by name on the CLI. End-to-end:
images → MCQ JSONL → `eval_solver.py` → `compute_metrics.py`.

### Quickstart (every image in `examples/visual_rzero/exps/figs/`)

```bash
# 1. Serve the model (port 30000)
bash examples/visual_rzero/scripts/serve_qwen3_vl.sh

# 2. Generate MCQs, evaluate Solver, compute metrics. Pick a script:
#    naive / naive_proposal_in_prompt one-shot variants:
bash examples/visual_rzero/exps/challenger_explore/scripts/run_naive_e2e.bash
#    tool_zoom_in multi-turn variant (image_zoom_in_tool loop):
bash examples/visual_rzero/exps/challenger_explore/scripts/run_tool_zoom_in_e2e.bash
#    info_intensity filter + per-roll random subsample of 4 + tool_zoom_in:
bash examples/visual_rzero/exps/challenger_explore/scripts/run_info_intensity_sample_e2e.bash
#    no proposer/filter -- VLM explores the image freely with image_zoom_in_tool:
bash examples/visual_rzero/exps/challenger_explore/scripts/run_tool_zoom_in_free_e2e.bash
#    info_intensity filter + per-roll random subsample of 4 + tool_zoom_in
#    where the challenger also emits a region-grounded solution_path:
bash examples/visual_rzero/exps/challenger_explore/scripts/run_tool_zoom_in_solution_e2e.bash
```

To swap a candidate, edit `proposer=` / `filter=` / `challenger=` (and their
`*_kwargs`) at the top of the script — no Python changes required. Edit
`n_rolls=` to roll the challenger N times per image; each roll is a fresh
VLM call so set `temperature > 0` for diversity. Each script writes to its
own `results/e2e_<flavor>/<run_name>/` so the viewer's run picker shows
runs side-by-side.

### Viewer

Inspect a run interactively — overview table (one row per generated MCQ
with all metrics, sortable), image with proposals (red) and (when
present) the challenger's `solution_path` regions (lime, numbered in
step order) overlaid, MCQ + gold, per-question metrics row, full
Challenger trajectory (the conversation that generated the MCQ,
including failure modes), and full per-sample Solver trajectories for
tool & direct modes. A second "Failed
trajectories" view in the sidebar surfaces challenger calls that bailed
*without* producing an MCQ (parse errors, max-turn no-MCQ, etc.) — same
image + full conversation rendering as the success path:

```bash
streamlit run examples/visual_rzero/exps/challenger_explore/viewer.py
```

The viewer auto-discovers any subdir of `results/` containing
`mcq_questions.jsonl` and joins the matching `<model_name>/` solver
responses + metrics by `question_id`.

### Adding a new candidate

```python
# challenger_explore/challenger.py
@register_challenger("my_new_idea")
class MyNewChallenger(BaseChallenger):
    def __init__(self, api_url: str, api_key: str = "EMPTY",
                 eval_model_name: str | None = None, **my_kwargs): ...

    def generate(self, image, image_rel_path, proposals) -> list[dict]:
        # return zero or more {"image", "text", "label"} records
        ...
```

Then set `challenger=my_new_idea` in `run_naive_e2e.bash` and rerun. The driver
auto-injects `api_url` / `api_key` / `eval_model_name` into challenger kwargs.

## Metrics

To evaluate the Challenger's generated questions, we deploy a vlm model and answer the questions $n$ times with tool and $n$ times without tool. We compute 

- `acc-margin@n`: accuracy margin in $n$-shots.
    $$
    \text{acc-margin@}n = \frac{1}{n} \sum_{i=1}^n \left( \text{acc}^{tool}_i - \text{acc}^{direct}_i \right)
    $$
- `uncertainty`, designed in R-Zero paper.
    > **Uncertainty Reward.**
    To guide the Challenger toward producing challenging yet solvable questions, we first define an uncertainty score. For a generated question $x$, we query the current Solver $S_\phi$ for $m$ responses $\left\{y_1, \ldots, y_m\right\}$. The most frequent response is treated as the pseudo-label $\tilde{y}(x)$, and we compute the Solver's empirical accuracy as $\hat{p}\left(x ; S_\phi\right)=\frac{1}{m} \sum_{j=1}^m \mathbb{1}\left\{y_j=\tilde{y}(x)\right\}$. The uncertainty reward is then defined as:
    $$
    r_{\text {uncertainty }}(x ; \phi)=1-2\left|\hat{p}\left(x ; S_\phi\right)-\frac{1}{2}\right|
    $$
    This function incentivizes questions where the Solver is maximally uncertain (accuracy approaches $50 \%$ ). We provide a theoretical motivation for this reward function in Appendix F.
    - Derive from this design, we consider the following metrics:
        - `uncertainty-tool@n`: uncertainty in $n$-shots.
            $$
            \text{uncertainty-tool} =  r_{\text {uncertainty }}(x; \phi^{\text{tool}})
            $$
        - `uncertainty-direct@n`: uncertainty in $n$-shots.
            $$
            \text{uncertainty-direct} = r_{\text {uncertainty }}(x; \phi^{\text{direct}})
            $$
        - `uncertainty-margin@n`: margin between uncertainty-tool@n and uncertainty-direct@n.
            $$
            \text{uncertainty-margin} = \text{uncertainty-tool} - \text{uncertainty-direct}
            $$

## Reference for Inference
- Thinking With Images Inference
    - [Qwen3-VL style](../../eval/vstar/eval_vstar_think_with_images_qwen3_vl.py)
    - [Qwen2.5-VL style](../../eval/vstar/eval_vstar_think_with_images_qwen2_5_vl.py)
- Direct Answer Inference for [both series](../../eval/vstar/eval_vstar_direct_qwenvl.py) of Qwen-VL

## Notes
- Currently we only consider challenger generating multiple choice questions.
    - Input: An image and a few regional proposals (bounding boxes).
    - Output: A multimodal multiple choice question and answer.