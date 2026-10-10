"""Streamlit viewer for Challenger runs.

Browse generated MCQs, regional proposals, per-question metrics, and the full
per-sample Solver trajectories side-by-side with the source image.

Launch from the repo root::

    streamlit run examples/visual_rzero/exps/challenger_explore/viewer.py

Run discovery: any subdirectory of ``challenger_explore/results/`` that
contains ``mcq_questions.jsonl`` is listed. If a sibling ``<model_name>/``
directory holds ``solver_responses_{tool,direct}.jsonl`` and the metrics
files, the viewer joins them by ``question_id``.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

# challenger_explore/viewer.py -> challenger_explore -> exps -> visual_rzero
# -> examples -> <repo root>
EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[3]
RESULTS_DIR = EXP_DIR / "results"

# Mirrors compute_metrics.py:_strip_chain_of_thought / extract_mc_letter so the
# viewer agrees with the saved metrics. Keep duplicated; importing
# compute_metrics is cheap but re-typing avoids the path-import dance under
# `streamlit run`.
import re
import string

_VALID_LETTERS = set(string.ascii_uppercase[:8])


def _strip_cot(text: str) -> str:
    if not text:
        return ""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[-1]
    return text


def _extract_letter(response: str) -> str | None:
    if not response:
        return None
    text = _strip_cot(response)
    patterns = [
        r"(?:answer|option|choice)\s*(?:is|:)?\s*([A-Z])",
        r"([A-Z])\s*(?:is\s*(?:the)?\s*correct)",
        r"final\s*(?:answer|option)\s*(?:is|:)?\s*([A-Z])",
    ]
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m and m.group(1).upper() in _VALID_LETTERS:
            return m.group(1).upper()
    for letter in reversed(re.findall(r"\b([A-Z])\b", text)):
        if letter.upper() in _VALID_LETTERS:
            return letter.upper()
    return None


# --- IO -----------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def load_jsonl(path: str) -> list[dict]:
    out: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


@st.cache_data(show_spinner=False)
def find_runs(results_dir: str) -> list[str]:
    base = Path(results_dir)
    if not base.exists():
        return []
    runs = sorted({str(p.parent) for p in base.rglob("mcq_questions.jsonl")})
    return runs


def find_responses_dir(run_dir: Path) -> Path | None:
    for sub in sorted(run_dir.iterdir()):
        if sub.is_dir() and (sub / "solver_responses_tool.jsonl").exists():
            return sub
        if sub.is_dir() and (sub / "solver_responses_direct.jsonl").exists():
            return sub
    return None


def resolve_image_root(meta: dict, override: str) -> Path:
    raw = override or meta.get("image_root", "")
    p = Path(raw)
    if not p.is_absolute():
        p = (REPO_ROOT / p).resolve()
    return p


# --- rendering ----------------------------------------------------------------


def draw_proposals(image: Image.Image, proposals: list, color="red", width=3) -> Image.Image:
    if not proposals:
        return image
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    for box in proposals:
        if len(box) != 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in box]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
    return img


def draw_solution_path(
    image: Image.Image, steps: list, color="lime", width=3
) -> Image.Image:
    """Overlay solution_path bboxes (0-1000 scale) numbered in step order."""
    if not steps:
        return image
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size
    for i, step in enumerate(steps):
        bbox = step.get("bbox_2d") if isinstance(step, dict) else None
        if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
            continue
        rel_x1, rel_y1, rel_x2, rel_y2 = bbox
        x1 = int(round(rel_x1 / 1000.0 * w))
        y1 = int(round(rel_y1 / 1000.0 * h))
        x2 = int(round(rel_x2 / 1000.0 * w))
        y2 = int(round(rel_y2 / 1000.0 * h))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
        draw.text((x1 + 4, y1 + 4), str(i + 1), fill=color)
    return img


def render_message(msg: dict) -> None:
    role = msg.get("role", "?")
    content = msg.get("content", "")
    if role == "system":
        with st.expander("system"):
            st.code((content if isinstance(content, str) else str(content))[:5000], language="text")
        return
    if isinstance(content, list):
        parts: list[str] = []
        for c in content:
            t = c.get("type") if isinstance(c, dict) else None
            if t == "image_url":
                parts.append("_[image]_")
            elif t == "text":
                parts.append(c.get("text", ""))
        content = "\n\n".join(parts)
    with st.chat_message(role if role in ("user", "assistant") else "assistant"):
        st.markdown(content if isinstance(content, str) else str(content))


def render_responses(records: list[dict], gold: str) -> None:
    if not records:
        st.info("No responses for this question.")
        return
    records = sorted(records, key=lambda r: r.get("sample_idx", 0))
    for r in records:
        extracted = _extract_letter(r.get("pred_ans") or "")
        if gold and extracted is not None:
            badge = "✓" if extracted == gold else "✗"
        else:
            badge = "—"
        n_assistant = sum(
            1 for m in (r.get("pred_output") or []) if m.get("role") == "assistant"
        )
        n_tool_calls = max(0, n_assistant - 1)  # all but the final assistant turn
        header = (
            f"sample {r.get('sample_idx', '?')}  |  {badge} extracted={extracted}  "
            f"|  status={r.get('status')}  |  assistant turns={n_assistant}"
        )
        if n_tool_calls > 0:
            header += f"  |  tool calls≈{n_tool_calls}"
        with st.expander(header):
            pred = (r.get("pred_ans") or "").strip()
            st.markdown("**pred_ans:**")
            st.code(pred[:2000] if pred else "(empty)", language="text")
            for msg in r.get("pred_output") or []:
                render_message(msg)


# --- failures view ------------------------------------------------------------


def _render_failures_view(failures: list[dict], image_root: Path) -> None:
    """Browse challenger trajectories that did not produce an MCQ.

    Each failure shows the source image (with proposals overlaid when
    available) plus the full conversation that led to the failure, so the
    parse error / max-turn bail / tool-loop misuse is visible turn by turn.
    """
    st.subheader(f"Failed Trajectories  ({len(failures)})")

    # --- overview table ------------------------------------------------------
    rows = []
    for t in failures:
        msgs = t.get("messages") or []
        n_assistant = sum(1 for m in msgs if m.get("role") == "assistant")
        rows.append({
            "image": t.get("image", ""),
            "roll": t.get("roll_idx", 0),
            "status": t.get("status", ""),
            "n_props": len(t.get("proposals") or []),
            "asst_turns": n_assistant,
            "error": (t.get("error") or "")[:120],
        })
    df = pd.DataFrame(rows)
    with st.expander("Overview", expanded=True):
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=False,
            height=min(420, 36 + 35 * max(1, len(df))),
        )

    # --- selector ------------------------------------------------------------
    st.sidebar.header("Failure")
    statuses = sorted({t.get("status", "") for t in failures})
    status_filter = st.sidebar.multiselect(
        "Status", statuses, default=statuses,
    )
    filtered = [t for t in failures if t.get("status", "") in set(status_filter)]
    if not filtered:
        st.warning("No failures match the filter.")
        return

    options = [
        f"[{i+1}/{len(filtered)}]  {t.get('image', '?')}  |  roll {t.get('roll_idx', 0)}  |  {t.get('status', '?')}"
        for i, t in enumerate(filtered)
    ]
    idx = st.sidebar.selectbox(
        "Failed trajectory", range(len(filtered)), format_func=lambda i: options[i]
    )
    t = filtered[idx]

    # --- main panel ----------------------------------------------------------
    col_img, col_info = st.columns([1, 1])

    with col_img:
        img_rel = t.get("image", "")
        img_path = image_root / img_rel
        if img_path.exists():
            try:
                image = Image.open(img_path)
                image.load()
            except Exception as e:
                st.error(f"failed to open image: {e}")
                image = None
            if image is not None:
                proposals = t.get("proposals") or []
                show_boxes = (
                    st.checkbox("Show proposals", value=True, disabled=not proposals)
                    if proposals
                    else False
                )
                if show_boxes:
                    image = draw_proposals(image, proposals)
                st.image(
                    image,
                    caption=f"{img_rel}  ({image.size[0]}×{image.size[1]})",
                    use_container_width=True,
                )
        else:
            st.warning(f"image not found: `{img_path}`")

    with col_info:
        st.subheader("Failure")
        st.markdown(f"**Image:** `{img_rel}`")
        st.markdown(f"**Roll:** `{t.get('roll_idx', 0)}`")
        st.markdown(f"**Status:** `{t.get('status', '?')}`")
        st.markdown(f"**Challenger:** `{t.get('challenger', '?')}`")
        if t.get("error"):
            st.warning(t["error"])
        proposals = t.get("proposals") or []
        if proposals:
            with st.expander(f"Proposals ({len(proposals)})"):
                for i, b in enumerate(proposals):
                    st.text(f"{i}: {tuple(b)}")

    # --- trajectory ----------------------------------------------------------
    st.subheader("Challenger Trajectory")
    msgs = t.get("messages") or []
    if msgs:
        for msg in msgs:
            render_message(msg)
    else:
        st.caption(
            "no messages recorded -- this failure happened before the chat "
            "loop started (e.g. image_open_error or proposer_error)."
        )


# --- main ---------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="Challenger Viewer", layout="wide")
    st.title("Challenger Viewer")

    runs = find_runs(str(RESULTS_DIR))
    if not runs:
        st.error(f"No runs with `mcq_questions.jsonl` found under `{RESULTS_DIR}`.")
        st.caption("Generate one with `bash scripts/run_naive_e2e.bash`.")
        return

    rel_runs = [str(Path(r).relative_to(RESULTS_DIR)) for r in runs]

    st.sidebar.header("Run")
    selected_rel = st.sidebar.selectbox("Run directory", rel_runs, index=len(rel_runs) - 1)
    run_dir = RESULTS_DIR / selected_rel

    meta_path = run_dir / "run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if meta:
        with st.sidebar.expander("run_meta.json", expanded=False):
            st.json(meta)

    image_root_override = st.sidebar.text_input(
        "Image root override (blank = use run_meta.json)",
        value="",
        help="Leave blank to use the value from run_meta.json. Relative paths "
             "resolve against the repo root.",
    )
    image_root = resolve_image_root(meta, image_root_override)
    st.sidebar.caption(f"image_root: `{image_root}`")

    questions = load_jsonl(str(run_dir / "mcq_questions.jsonl"))
    if not questions:
        st.warning("`mcq_questions.jsonl` is empty.")
        return

    # Challenger trajectories (sidecar; absent in older runs).
    traj_path = run_dir / "challenger_trajectories.jsonl"
    traj_by_qid: dict[str, dict] = {}
    traj_by_image: dict[str, dict] = {}
    failed_trajectories: list[dict] = []
    if traj_path.exists():
        for entry in load_jsonl(str(traj_path)):
            traj_by_image[entry.get("image", "")] = entry
            for qid in entry.get("question_ids") or []:
                traj_by_qid[qid] = entry
            if entry.get("status") != "success":
                failed_trajectories.append(entry)
        st.sidebar.caption(
            f"trajectories: {len(traj_by_image)} ({len(failed_trajectories)} non-success)"
        )

    responses_dir = find_responses_dir(run_dir)
    tool_by_qid: dict[str, list[dict]] = {}
    direct_by_qid: dict[str, list[dict]] = {}
    per_q_metrics: dict[str, dict] = {}
    aggregate: dict | None = None

    if responses_dir is not None:
        st.sidebar.caption(f"responses dir: `{responses_dir.name}/`")

        def _by_qid(records: list[dict]) -> dict[str, list[dict]]:
            d: dict[str, list[dict]] = defaultdict(list)
            for r in records:
                d[r["question_id"]].append(r)
            return d

        tool_path = responses_dir / "solver_responses_tool.jsonl"
        direct_path = responses_dir / "solver_responses_direct.jsonl"
        if tool_path.exists():
            tool_by_qid = _by_qid(load_jsonl(str(tool_path)))
        if direct_path.exists():
            direct_by_qid = _by_qid(load_jsonl(str(direct_path)))

        pq_path = responses_dir / "per_question_metrics.jsonl"
        if pq_path.exists():
            per_q_metrics = {r["question_id"]: r for r in load_jsonl(str(pq_path))}
        agg_path = responses_dir / "aggregate_metrics.json"
        if agg_path.exists():
            aggregate = json.loads(agg_path.read_text())
    else:
        st.sidebar.info("No solver responses yet — run `eval_solver.py` to populate.")

    if aggregate:
        with st.sidebar.expander("aggregate_metrics.json", expanded=False):
            st.json(aggregate)

    # --- view mode -----------------------------------------------------------
    st.sidebar.header("View")
    view_options = ["Questions"]
    if failed_trajectories:
        view_options.append(f"Failed trajectories ({len(failed_trajectories)})")
    view_mode = st.sidebar.radio(
        "Mode",
        view_options,
        index=0,
        help="Switch to inspect challenger calls that failed without producing an MCQ.",
        label_visibility="collapsed",
    )

    if view_mode.startswith("Failed"):
        _render_failures_view(failed_trajectories, image_root)
        return

    # --- filter / sort -------------------------------------------------------
    st.sidebar.header("Question")
    categories = sorted({q.get("category", "") for q in questions})
    cat_filter = st.sidebar.multiselect(
        "Category", categories, default=categories,
    )
    sort_by = st.sidebar.selectbox(
        "Sort by",
        [
            "qid",
            "uncertainty_margin (desc)",
            "uncertainty_tool (desc)",
            "acc_margin (desc)",
            "acc_margin (asc)",
        ],
    )

    filtered = [q for q in questions if q.get("category", "") in set(cat_filter)]

    def _m(q: dict, key: str, default: float = 0.0) -> float:
        return float(per_q_metrics.get(q["question_id"], {}).get(key, default))

    if sort_by == "uncertainty_margin (desc)":
        filtered.sort(key=lambda q: _m(q, "uncertainty_margin_at_n"), reverse=True)
    elif sort_by == "uncertainty_tool (desc)":
        filtered.sort(key=lambda q: _m(q, "uncertainty_tool_at_n"), reverse=True)
    elif sort_by == "acc_margin (desc)":
        filtered.sort(key=lambda q: _m(q, "acc_margin_at_n"), reverse=True)
    elif sort_by == "acc_margin (asc)":
        filtered.sort(key=lambda q: _m(q, "acc_margin_at_n"))

    if not filtered:
        st.warning("No questions match the filter.")
        return

    options = [
        f"[{i+1}/{len(filtered)}]  {q['question_id'][:8]}  |  roll {q.get('roll_idx', 0)}  |  {q['image']}"
        for i, q in enumerate(filtered)
    ]
    idx = st.sidebar.selectbox(
        "Question", range(len(filtered)), format_func=lambda i: options[i]
    )
    q = filtered[idx]

    # --- overview table ------------------------------------------------------
    overview_rows = []
    for qq in filtered:
        qid = qq["question_id"]
        pq = per_q_metrics.get(qid, {})
        traj = traj_by_qid.get(qid) or traj_by_image.get(qq["image"], {})
        overview_rows.append({
            "qid": qid[:10],
            "roll": qq.get("roll_idx", 0),
            "image": qq["image"],
            "label": qq.get("label", ""),
            "n_props": len(qq.get("proposals") or []),
            "status": traj.get("status", ""),
            "acc_tool": pq.get("acc_tool_at_n"),
            "acc_direct": pq.get("acc_direct_at_n"),
            "acc_margin": pq.get("acc_margin_at_n"),
            "unc_tool": pq.get("uncertainty_tool_at_n"),
            "unc_direct": pq.get("uncertainty_direct_at_n"),
            "unc_margin": pq.get("uncertainty_margin_at_n"),
        })
    overview_df = pd.DataFrame(overview_rows)

    with st.expander(f"Overview  ({len(filtered)} questions)", expanded=True):
        col_cfg = {
            "acc_tool":     st.column_config.NumberColumn(format="%.3f"),
            "acc_direct":   st.column_config.NumberColumn(format="%.3f"),
            "acc_margin":   st.column_config.NumberColumn(format="%+.3f"),
            "unc_tool":     st.column_config.NumberColumn(format="%.3f"),
            "unc_direct":   st.column_config.NumberColumn(format="%.3f"),
            "unc_margin":   st.column_config.NumberColumn(format="%+.3f"),
        }
        st.dataframe(
            overview_df,
            use_container_width=True,
            hide_index=False,
            column_config=col_cfg,
            height=min(420, 36 + 35 * max(1, len(overview_df))),
        )
        st.caption(
            "Click a column header to sort. Use the sidebar 'Question' selector "
            "to drill into a row (the row index here matches it)."
        )

    # --- main panel ----------------------------------------------------------
    col_img, col_q = st.columns([1, 1])

    with col_img:
        img_path = image_root / q["image"]
        if img_path.exists():
            try:
                image = Image.open(img_path)
                image.load()
            except Exception as e:
                st.error(f"failed to open image: {e}")
                image = None
            if image is not None:
                proposals = q.get("proposals") or []
                solution_path = q.get("solution_path") or []
                show_boxes = (
                    st.checkbox("Show proposals", value=True, disabled=not proposals)
                    if proposals
                    else False
                )
                show_solution = (
                    st.checkbox("Show solution path", value=True, disabled=not solution_path)
                    if solution_path
                    else False
                )
                if show_boxes:
                    image = draw_proposals(image, proposals)
                if show_solution:
                    image = draw_solution_path(image, solution_path)
                st.image(image, caption=f"{q['image']}  ({image.size[0]}×{image.size[1]})", use_container_width=True)
        else:
            st.warning(f"image not found: `{img_path}`")

    with col_q:
        st.subheader("Question")
        st.markdown(q["text"])
        st.markdown(f"**Gold label:** `{q.get('label', '?')}`")
        st.markdown(f"**Category:** `{q.get('category', '?')}`")
        st.markdown(f"**qid:** `{q['question_id']}`")
        proposals = q.get("proposals") or []
        if proposals:
            with st.expander(f"Proposals ({len(proposals)})"):
                for i, b in enumerate(proposals):
                    st.text(f"{i}: {tuple(b)}")
        solution_path = q.get("solution_path") or []
        if solution_path:
            with st.expander(f"Solution path ({len(solution_path)} steps)", expanded=True):
                for i, step in enumerate(solution_path):
                    bbox = step.get("bbox_2d") or []
                    label = step.get("label") or ""
                    obs = step.get("observation") or ""
                    head = f"**Step {i + 1}**"
                    if label:
                        head += f" — *{label}*"
                    st.markdown(head)
                    if bbox:
                        st.caption(f"bbox_2d (0-1000): {tuple(bbox)}")
                    if obs:
                        st.markdown(obs)

    # --- per-question metrics ------------------------------------------------
    pq = per_q_metrics.get(q["question_id"])
    if pq:
        st.subheader("Metrics")
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("acc_tool", f"{pq['acc_tool_at_n']:.3f}")
        c2.metric("acc_direct", f"{pq['acc_direct_at_n']:.3f}")
        c3.metric("acc_margin", f"{pq['acc_margin_at_n']:+.3f}")
        c4.metric("unc_tool", f"{pq['uncertainty_tool_at_n']:.3f}")
        c5.metric("unc_direct", f"{pq['uncertainty_direct_at_n']:.3f}")
        c6.metric("unc_margin", f"{pq['uncertainty_margin_at_n']:+.3f}")

    # --- challenger trajectory ----------------------------------------------
    traj = traj_by_qid.get(q["question_id"]) or traj_by_image.get(q["image"])
    if traj:
        status = traj.get("status", "?")
        st.subheader(f"Challenger Trajectory  ({status})")
        if traj.get("error"):
            st.warning(f"error: {traj['error']}")
        msgs = traj.get("messages") or []
        if msgs:
            for msg in msgs:
                render_message(msg)
        else:
            st.caption("no messages recorded")

    # --- solver responses ----------------------------------------------------
    if responses_dir is not None:
        st.subheader("Solver Responses")
        gold = (q.get("label") or "").strip().upper()
        tab_tool, tab_direct = st.tabs(
            [
                f"Tool ({len(tool_by_qid.get(q['question_id'], []))})",
                f"Direct ({len(direct_by_qid.get(q['question_id'], []))})",
            ]
        )
        with tab_tool:
            render_responses(tool_by_qid.get(q["question_id"], []), gold)
        with tab_direct:
            render_responses(direct_by_qid.get(q["question_id"], []), gold)


if __name__ == "__main__":
    main()
