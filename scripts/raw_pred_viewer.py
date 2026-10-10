"""Streamlit viewer for raw_predictions_*.jsonl eval files — browse traces one by one.

Usage:
    streamlit run scripts/raw_pred_viewer.py -- \
        checkpoints/rzero-v2-qwen2_5_7b-sft-pyvision-official-acc-margin-3r-pyvisionpool/data/eval/round_0/vstar/raw_predictions_pyvision.jsonl

If a sibling predictions_*.jsonl (scored, with `extracted`/`correct`) exists next
to the raw file, it is merged in automatically.
"""

import json
import os
import re
import sys

import streamlit as st

DEFAULT_PATH = (
    "checkpoints/rzero-v2-qwen2_5_7b-sft-pyvision-official-acc-margin-3r-pyvisionpool"
    "/data/eval/round_0/vstar/raw_predictions_pyvision.jsonl"
)


@st.cache_data(show_spinner=False)
def load_rows(path: str) -> list[dict]:
    rows = [json.loads(l) for l in open(path) if l.strip()]
    # merge scored sibling (predictions_*.jsonl) for extracted/correct
    scored_path = os.path.join(os.path.dirname(path), os.path.basename(path).replace("raw_", ""))
    scored = {}
    if os.path.exists(scored_path):
        for l in open(scored_path):
            r = json.loads(l)
            scored[(str(r["question_id"]), r["sample_idx"])] = r
    for r in rows:
        s = scored.get((str(r["question_id"]), r.get("sample_idx", 0)))
        if s:
            r["extracted"] = s.get("extracted")
            r["correct"] = s.get("correct")
        else:
            r["extracted"] = extract_answer(r)
            r["correct"] = score(r)
    return rows


def extract_answer(row: dict):
    """Fallback extraction when no scored sibling: boxed content -> option letter."""
    span = row.get("answer_span") or ""
    m = re.search(r"boxed\{['\"]?([^}'\"]+)['\"]?\}", span)
    if not m:
        m = re.search(r"boxed\{(.+?)\}", span)
    if not m:
        return None
    val = m.group(1).strip().strip("'\"")
    if re.fullmatch(r"[A-Z]", val):
        return val
    # match option text from prompt: "(A) left"
    for letter, text in re.findall(r"\(([A-Z])\)\s*([^\n]+)", row.get("prompt", "")):
        if text.strip().lower() == val.lower():
            return letter
    return val  # non-letter answer (open-ended)


def score(row: dict):
    ext = row.get("extracted")
    if ext is None:
        return 0.0
    return 1.0 if str(ext).strip().upper() == str(row.get("gold", "")).strip().upper() else 0.0


def main():
    st.set_page_config(page_title="Raw predictions viewer", layout="wide")
    st.title("Raw predictions viewer")

    cli_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH
    path = st.sidebar.text_input("JSONL path", cli_path)
    if not os.path.exists(path):
        st.error(f"not found: {path}")
        st.stop()

    rows = load_rows(path)

    # ---- sidebar filters ----
    cats = sorted({r.get("meta", {}).get("category", "?") for r in rows})
    statuses = sorted({r.get("status", "?") for r in rows})
    cat_sel = st.sidebar.multiselect("category", cats, default=cats)
    status_sel = st.sidebar.multiselect("status", statuses, default=statuses)
    corr_sel = st.sidebar.radio("correctness", ["all", "correct", "wrong"], index=0)
    q_search = st.sidebar.text_input("question_id contains", "")

    def keep(r):
        if r.get("meta", {}).get("category", "?") not in cat_sel:
            return False
        if r.get("status", "?") not in status_sel:
            return False
        c = r.get("correct") or 0.0
        if corr_sel == "correct" and c < 1:
            return False
        if corr_sel == "wrong" and c >= 1:
            return False
        if q_search and q_search not in str(r.get("question_id", "")):
            return False
        return True

    idxs = [i for i, r in enumerate(rows) if keep(r)]
    n_correct = sum(1 for i in idxs if (rows[i].get("correct") or 0) >= 1)
    st.sidebar.markdown(
        f"**{len(idxs)} / {len(rows)} rows** — acc: "
        f"**{n_correct / len(idxs):.3f}**" if idxs else "**0 rows**"
    )
    if not idxs:
        st.warning("no rows match the filters")
        st.stop()

    # ---- navigation ----
    if "pos" not in st.session_state:
        st.session_state.pos = 0
    st.session_state.pos = min(st.session_state.pos, len(idxs) - 1)

    col_prev, col_next, col_jump, col_info = st.columns([1, 1, 2, 4])
    if col_prev.button("← prev"):
        st.session_state.pos = max(0, st.session_state.pos - 1)
    if col_next.button("next →"):
        st.session_state.pos = min(len(idxs) - 1, st.session_state.pos + 1)
    jump = col_jump.number_input(
        "go to (filtered position)", 1, len(idxs), st.session_state.pos + 1, label_visibility="collapsed"
    )
    st.session_state.pos = jump - 1

    i = idxs[st.session_state.pos]
    r = rows[i]
    correct = (r.get("correct") or 0.0) >= 1
    col_info.markdown(
        f"row **{i}** · qid **{r['question_id']}** · sample {r.get('sample_idx', 0)} · "
        f"turns **{r.get('num_turns', '?')}** · "
        + ("✅ correct" if correct else "❌ wrong")
    )

    # ---- record ----
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("gold", r.get("gold"))
    m2.metric("extracted", r.get("extracted"))
    m3.metric("status", r.get("status"))
    m4.metric("category", r.get("meta", {}).get("category", "?"))
    if r.get("error"):
        st.error(f"error: {r['error']}")

    left, right = st.columns([1, 2])
    with left:
        st.subheader("Prompt")
        st.text(r.get("prompt", ""))
        st.subheader("Answer span")
        st.code(r.get("answer_span") or "(none)")
        with st.expander("raw record JSON"):
            st.json(r)
    with right:
        st.subheader("Response (final turn)")
        st.markdown(r.get("response", ""))


if __name__ == "__main__":
    main()
