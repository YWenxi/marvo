#!/usr/bin/env python3
"""
Solver Training Dataset Viewer.

A Streamlit-based web viewer for inspecting solver training parquet data.
Default data directory: checkpoints/rzero/data/solver

Usage:
    streamlit run solver_data_viewer.py
    streamlit run solver_data_viewer.py -- --data_dir /path/to/data
"""

import argparse
import sys
import re
from pathlib import Path

import pandas as pd
import streamlit as st

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Solver Training Data Viewer",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CLI args (Streamlit-compatible) ──────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Solver Training Dataset Viewer")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="checkpoints/rzero/data/solver",
        help="Path to the solver data directory",
    )
    argv = sys.argv[1:] if len(sys.argv) > 1 else []
    known, _ = parser.parse_known_args(argv)
    return known


args = parse_args()
DATA_DIR = Path(args.data_dir)

# ── CSS ──────────────────────────────────────────────────────────────────────
def inject_css():
    st.markdown("""
    <style>
    .msg-system { background: linear-gradient(135deg, #eef2ff, #e0e7ff);
                  border-left: 4px solid #6366f1; padding: 1rem; margin: 0.5rem 0;
                  border-radius: 0 6px 6px 0; font-size: 14px; }
    .msg-user   { background: linear-gradient(135deg, #f0fdf4, #dcfce7);
                  border-left: 4px solid #22c55e; padding: 1rem; margin: 0.5rem 0;
                  border-radius: 0 6px 6px 0; font-size: 14px; }
    .msg-assist { background: linear-gradient(135deg, #fffbeb, #fef3c7);
                  border-left: 4px solid #f59e0b; padding: 1rem; margin: 0.5rem 0;
                  border-radius: 0 6px 6px 0; font-size: 14px; }
    .msg-tool   { background: linear-gradient(135deg, #faf5ff, #f3e8ff);
                  border-left: 4px solid #a855f7; padding: 1rem; margin: 0.5rem 0;
                  border-radius: 0 6px 6px 0; font-size: 14px; }
    .metric-box { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px;
                  padding: 0.75rem 1rem; text-align: center; }
    .metric-box .value { font-size: 24px; font-weight: 700; color: #1e293b; }
    .metric-box .label { font-size: 11px; color: #64748b; text-transform: uppercase;
                         letter-spacing: 0.05em; }
    .gold-label { display: inline-block; background: #fef2f2; color: #dc2626;
                  border: 2px solid #dc2626; border-radius: 6px;
                  padding: 0.25rem 0.75rem; font-weight: 700; font-size: 18px; }
    .mcq-prompt { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px;
                  padding: 1rem; margin: 0.5rem 0; font-size: 14px; white-space: pre-wrap; }
    .search-hit { background: #fef08a; padding: 0 2px; border-radius: 2px; }
    </style>
    """, unsafe_allow_html=True)


# ── Cached data loading ──────────────────────────────────────────────────────
@st.cache_data(ttl=60)
def list_parquet_files(data_dir: str) -> list[str]:
    p = Path(data_dir)
    if not p.exists():
        return []
    files = sorted(p.glob("*.parquet"), key=lambda f: f.stat().st_mtime, reverse=True)
    return [f.name for f in files]


@st.cache_data(ttl=60)
def load_parquet(data_dir: str, filename: str) -> pd.DataFrame:
    path = Path(data_dir) / filename
    return pd.read_parquet(path)


# ── Render helpers ───────────────────────────────────────────────────────────
def highlight_search(text: str, query: str) -> str:
    """Wrap search matches in a highlight span."""
    if not query:
        return text
    # Escape HTML in text first, then add highlights
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    pattern = re.compile(re.escape(query), re.IGNORECASE)
    return pattern.sub(lambda m: f'<span class="search-hit">{m.group()}</span>', text)


def render_messages(messages: list[dict], search_query: str = ""):
    """Render chat messages with role-based styling and optional search highlights."""
    ROLE_CLASS = {
        "system": "msg-system",
        "user": "msg-user",
        "assistant": "msg-assist",
        "tool": "msg-tool",
    }
    ROLE_ICON = {
        "system": "🤖",
        "user": "👤",
        "assistant": "🤖",
        "tool": "🔧",
    }

    for i, msg in enumerate(messages):
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        css_class = ROLE_CLASS.get(role, "msg-system")
        icon = ROLE_ICON.get(role, "📋")

        # For system messages, collapse if very long
        is_system = (role == "system")

        if is_system:
            with st.expander(f"{icon} **{role.title()}** — System prompt ({len(content):,} chars)", expanded=False):
                if search_query:
                    highlighted = highlight_search(content, search_query)
                    st.markdown(f'<div class="{css_class}">{highlighted}</div>', unsafe_allow_html=True)
                else:
                    st.text_area("System prompt", content, height=250, key=f"sys_{i}",
                                 label_visibility="collapsed")
        else:
            st.markdown(f'**{icon} {role.title()}**')
            if search_query:
                highlighted = highlight_search(content, search_query)
                st.markdown(f'<div class="{css_class}">{highlighted}</div>', unsafe_allow_html=True)
            else:
                # Render as markdown for user/assistant (which may have structured content)
                st.markdown(content)


def render_images(images: list):
    """Render images from base64 data URLs."""
    if not images:
        st.caption("No images in this example.")
        return

    n = len(images)
    cols = st.columns(min(n, 2))
    for i, img in enumerate(images):
        col = cols[i % 2] if n > 1 else cols[0]
        with col:
            with st.container(border=True):
                if isinstance(img, dict):
                    for key in img:
                        val = img[key]
                        if isinstance(val, str) and val.startswith("data:image"):
                            st.image(val, use_container_width=True)
                            break
                elif isinstance(img, str) and img.startswith("data:image"):
                    st.image(img, use_container_width=True)
                elif isinstance(img, str):
                    st.text(f"Image ref: {img[:100]}...")
                else:
                    st.text(f"Unknown format: {type(img)}")
                st.caption(f"Image {i + 1}/{n}")


def render_metadata(metadata: dict):
    """Render metadata with special handling for known fields."""
    if not metadata:
        st.caption("No metadata.")
        return

    # Prominent display for key fields
    gold_label = metadata.get("gold_label")
    mcq_text = metadata.get("mcq_text")
    solver_margin = metadata.get("solver_margin")
    mode = metadata.get("mode")

    if gold_label or solver_margin is not None or mode:
        mode_color = {"tool": "#7c3aed", "direct": "#059669"}.get(mode, "#1e293b")
        mode_bg = {"tool": "#f5f3ff", "direct": "#ecfdf5"}.get(mode, "#f8fafc")

        cols = st.columns(4)
        if gold_label:
            with cols[0]:
                st.markdown(f'<div class="metric-box"><div class="label">Gold Label</div><div class="value" style="color:#dc2626;">{gold_label}</div></div>', unsafe_allow_html=True)
        if solver_margin is not None:
            with cols[1]:
                st.markdown(f'<div class="metric-box"><div class="label">Solver Margin</div><div class="value">{solver_margin:.4f}</div></div>', unsafe_allow_html=True)
        if mode:
            with cols[2]:
                st.markdown(f'<div class="metric-box" style="background:{mode_bg};border-color:{mode_color};"><div class="label">Mode</div><div class="value" style="font-size:16px;color:{mode_color};">{mode}</div></div>', unsafe_allow_html=True)
        # Empty 4th col for balance
        with cols[3]:
            pass

    if mcq_text:
        st.markdown("**MCQ Prompt**")
        st.markdown(f'<div class="mcq-prompt">{mcq_text}</div>', unsafe_allow_html=True)

    # Full metadata table (excluding large fields)
    with st.expander("All metadata fields", expanded=False):
        rows = []
        for k, v in metadata.items():
            v_str = str(v)
            if k.endswith("_data_url") or (isinstance(v, str) and v.startswith("data:image")):
                v_str = f"[base64 image data, {len(v)} chars]"
            elif len(v_str) > 500:
                v_str = v_str[:500] + "…"
            rows.append({"Key": k, "Value": v_str})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ── Sidebar ──────────────────────────────────────────────────────────────────
def build_sidebar(df: pd.DataFrame, filename: str) -> tuple:
    """Build sidebar filters. Returns (row_index_in_full_df, filtered_count, filtered_indices)."""
    st.sidebar.title("📁 Data Browser")

    st.sidebar.caption(f"**File:** {filename}")
    st.sidebar.caption(f"**Rows:** {len(df):,}")

    # Category filter
    categories = sorted(df["category"].dropna().unique().tolist())
    selected_cat = st.sidebar.selectbox("Category", ["All"] + categories, index=0)

    # Mode filter (tool vs direct)
    modes = set()
    for i in range(len(df)):
        meta = df.iloc[i]["metadata"]
        if isinstance(meta, dict) and meta.get("mode"):
            modes.add(meta["mode"])
    mode_options = ["All"] + sorted(modes)
    selected_mode = st.sidebar.selectbox("Mode", mode_options, index=0)

    # Build filtered index list (category filter)
    if selected_cat == "All":
        filtered_idx = list(range(len(df)))
    else:
        filtered_idx = df[df["category"] == selected_cat].index.tolist()

    # Apply mode filter on top of category filter
    if selected_mode != "All":
        filtered_idx = [
            i for i in filtered_idx
            if isinstance(df.iloc[i]["metadata"], dict)
            and df.iloc[i]["metadata"].get("mode") == selected_mode
        ]

    # Text search within messages
    search_query = st.sidebar.text_input("🔍 Search messages", placeholder="Type to filter...")
    if search_query:
        matching = []
        for idx in filtered_idx:
            for msg in df.iloc[idx]["messages"]:
                if search_query.lower() in msg.get("content", "").lower():
                    matching.append(idx)
                    break
        filtered_idx = matching

    st.sidebar.caption(f"**Showing:** {len(filtered_idx):,} examples")

    if not filtered_idx:
        st.sidebar.warning("No examples match filters.")
        return -1, 0, [], ""

    # Init session state
    if "viewer_idx" not in st.session_state:
        st.session_state.viewer_idx = 0

    # Navigation buttons
    col1, col2, col3 = st.sidebar.columns([1, 2, 1])
    with col1:
        if st.button("◀", use_container_width=True, key="prev_btn", help="Previous example"):
            st.session_state.viewer_idx = max(0, st.session_state.viewer_idx - 1)
    with col3:
        if st.button("▶", use_container_width=True, key="next_btn", help="Next example"):
            st.session_state.viewer_idx = min(len(filtered_idx) - 1, st.session_state.viewer_idx + 1)

    # Clamp
    st.session_state.viewer_idx = max(0, min(st.session_state.viewer_idx, len(filtered_idx) - 1))

    # Slider
    pos = st.sidebar.slider(
        "Example", 0, len(filtered_idx) - 1, st.session_state.viewer_idx,
        key="pos_slider"
    )
    st.session_state.viewer_idx = pos

    # Jump to
    jump = st.sidebar.number_input(
        "Jump to row", min_value=0, max_value=len(filtered_idx) - 1, value=pos
    )
    if jump != pos:
        st.session_state.viewer_idx = jump
        pos = jump

    # Category distribution
    with st.sidebar.expander("📊 Distribution"):
        dist = df["category"].value_counts()
        for cat, count in dist.items():
            st.text(f"{cat}: {count}")

    # Keyboard shortcuts hint
    with st.sidebar.expander("⌨️ Keyboard shortcuts"):
        st.markdown("""
        | Key | Action |
        |-----|--------|
        | `←` | Previous |
        | `→` | Next |
        | `f` | Focus search |
        """)

    return filtered_idx[pos], len(filtered_idx), filtered_idx, search_query


# ── Overview table ───────────────────────────────────────────────────────────
def render_overview(df: pd.DataFrame, filtered_indices: list[int], selected_idx: int):
    """Render a scrollable table of examples with metadata summary."""
    with st.expander("📋 Examples Overview (click to jump)", expanded=False):
        rows = []
        for i, idx in enumerate(filtered_indices[:200]):  # limit for perf
            row = df.iloc[idx]
            meta = row["metadata"]
            gold = meta.get("gold_label", "?") if isinstance(meta, dict) else "?"
            margin = meta.get("solver_margin", None) if isinstance(meta, dict) else None
            mode = meta.get("mode", "?") if isinstance(meta, dict) else "?"
            n_msgs = len(row["messages"])
            n_imgs = len(row["images"])
            rows.append({
                "#": i,
                "Row": idx,
                "Category": row["category"],
                "Mode": mode,
                "Gold": gold,
                "Margin": f"{margin:.4f}" if isinstance(margin, float) else ("—" if margin is None else str(margin)),
                "Msgs": n_msgs,
                "Imgs": n_imgs,
            })

        overview_df = pd.DataFrame(rows)
        # Highlight current row
        st.dataframe(
            overview_df,
            use_container_width=True,
            hide_index=True,
            height=350,
            column_config={
                "#": st.column_config.NumberColumn(width="small"),
                "Row": st.column_config.NumberColumn(width="small"),
            }
        )

        # Click on a row number in the table to jump (via number input)
        jump_via_table = st.number_input(
            "Jump to example # from table", min_value=0,
            max_value=len(filtered_indices) - 1, step=1, key="table_jump"
        )
        if st.button("Go", key="table_go"):
            st.session_state.viewer_idx = int(jump_via_table)
            st.rerun()


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    inject_css()

    st.title("🔬 Solver Training Data Viewer")
    st.caption(f"Data directory: `{DATA_DIR.resolve()}`")

    # List files
    files = list_parquet_files(str(DATA_DIR))
    if not files:
        st.error(f"No .parquet files found in `{DATA_DIR.resolve()}`.")
        st.info(
            "Expected files like `solver_train.parquet`, `round_1.parquet`, etc.\n\n"
            "Point to a different directory:\n"
            "```bash\nstreamlit run solver_data_viewer.py -- --data_dir /path/to/data\n```"
        )
        return

    # Top bar: file selector + file size
    col_file, col_size = st.columns([3, 1])
    with col_file:
        selected_file = st.selectbox("Parquet file", files, key="file_selector")
    with col_size:
        fsize = (DATA_DIR / selected_file).stat().st_size
        st.caption(f"Size: {fsize / (1024*1024):.1f} MB")

    # Load data
    with st.spinner(f"Loading {selected_file}..."):
        df = load_parquet(str(DATA_DIR), selected_file)

    # Sidebar
    row_idx, total, filtered_idx, search_query = build_sidebar(df, selected_file)

    if row_idx < 0:
        st.info("Select a category to view examples.")
        return

    # Overview table
    render_overview(df, filtered_idx, row_idx)

    # ── Main content ────────────────────────────────────────────────────────
    row = df.iloc[row_idx]

    # Status bar
    mode_label = row["metadata"].get("mode", "") if isinstance(row["metadata"], dict) else ""
    mode_badge = f" | Mode: **`{mode_label}`**" if mode_label else ""
    st.caption(f"**Example {st.session_state.viewer_idx + 1}** of {total} | "
               f"Row #{row_idx} in `{selected_file}` | "
               f"Category: `{row['category']}`{mode_badge}")

    # ── Split layout: images left, messages right ───────────────────────────
    left, right = st.columns([1, 2])

    with left:
        st.subheader("🖼️ Image")
        render_images(row["images"])

        st.markdown("---")
        st.subheader("📋 Key Info")
        render_metadata(row["metadata"])

    with right:
        st.subheader("💬 Messages")

        # Search highlight bar
        if search_query:
            st.info(f"🔍 Highlighting matches for: **{search_query}**")

        render_messages(row["messages"], search_query)

        # Raw data
        with st.expander("🔍 Raw data (JSON)", expanded=False):
            st.json({
                "row_index": row_idx,
                "category": row["category"],
                "num_messages": len(row["messages"]),
                "num_images": len(row["images"]),
                "metadata_keys": (list(row["metadata"].keys())
                                  if isinstance(row["metadata"], dict)
                                  else str(type(row["metadata"]))),
            })
            tabs = st.tabs(["Messages JSON", "Metadata JSON"])
            with tabs[0]:
                st.json(row["messages"])
            with tabs[1]:
                st.json(row["metadata"])

    # ── Bottom navigation ───────────────────────────────────────────────────
    st.divider()
    bc1, bc2, bc3, bc4, bc5 = st.columns([1, 1, 2, 1, 1])
    with bc1:
        if st.button("⏮ First", use_container_width=True):
            st.session_state.viewer_idx = 0
            st.rerun()
    with bc2:
        if st.button("◀ Prev", use_container_width=True):
            st.session_state.viewer_idx = max(0, st.session_state.viewer_idx - 1)
            st.rerun()
    with bc3:
        st.caption(f"Example {st.session_state.viewer_idx + 1} / {total}")
    with bc4:
        if st.button("Next ▶", use_container_width=True):
            st.session_state.viewer_idx = min(total - 1, st.session_state.viewer_idx + 1)
            st.rerun()
    with bc5:
        if st.button("Last ⏭", use_container_width=True):
            st.session_state.viewer_idx = total - 1
            st.rerun()


if __name__ == "__main__":
    main()
