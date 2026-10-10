#!/usr/bin/env python3
"""
Probe Question Viewer (cross-round).

The R-Zero collect step probes the Challenger on a FIXED set of images every
round (PROBE_IMAGES_JSONL = the full pool, PROBE_OUTPUT = data/probe/round_<r>.jsonl),
so the same image gets a freshly proposed MCQ each round. This viewer lines those
proposals up side by side: pick an image, see the question each round's Challenger
asked about it, the gold answer, and how the Solver difficulty metrics
(pass_rate / uncertainty / margin) evolved across rounds.

Each probe record: {image_path, mcq_text, gold_label, pass_rate, uncertainty,
margin, n_committed, n_no_format}.

Usage:
    streamlit run probe_viewer.py
    streamlit run probe_viewer.py -- \
        --probe_dir checkpoints/rzero-square-acc-margin-cotrain/data/probe \
        --image_root /root/slime-rzero/datasets/rzero_train_v0
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Probe Question Viewer",
    page_icon="🔭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CLI args (Streamlit-compatible) ──────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe Question Viewer")
    parser.add_argument(
        "--probe_dir",
        type=str,
        default="checkpoints/rzero-square-acc-margin-cotrain/data/probe",
        help="Directory with round_<r>.jsonl probe files",
    )
    parser.add_argument(
        "--image_root",
        type=str,
        default="/root/slime-rzero/datasets/rzero_train_v0",
        help="Root that relative image_path entries resolve against",
    )
    argv = sys.argv[1:] if len(sys.argv) > 1 else []
    known, _ = parser.parse_known_args(argv)
    return known


args = parse_args()
PROBE_DIR = Path(args.probe_dir)
IMAGE_ROOT = Path(args.image_root)

# ── CSS ──────────────────────────────────────────────────────────────────────
def inject_css():
    st.markdown("""
    <style>
    .round-card { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px;
                  padding: 0.75rem 1rem; margin: 0.4rem 0; font-size: 14px; }
    .round-card.same-q { border-left: 4px solid #94a3b8; }
    .round-card.new-q  { border-left: 4px solid #6366f1; }
    .mcq-stem { font-weight: 600; color: #1e293b; margin-bottom: 0.4rem; }
    .mcq-opt { padding: 0.1rem 0.4rem; border-radius: 4px; margin: 0.1rem 0; }
    .mcq-opt.gold { background: #dcfce7; border: 1px solid #22c55e; font-weight: 600; }
    .metric-box { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px;
                  padding: 0.6rem 0.8rem; text-align: center; }
    .metric-box .value { font-size: 20px; font-weight: 700; color: #1e293b; }
    .metric-box .label { font-size: 10px; color: #64748b; text-transform: uppercase;
                         letter-spacing: 0.05em; }
    </style>
    """, unsafe_allow_html=True)


# ── Cached data loading ──────────────────────────────────────────────────────
@st.cache_data(ttl=60)
def load_probes(probe_dir: str) -> pd.DataFrame:
    """Load every round_<r>.jsonl into one long dataframe (round column added)."""
    import json

    rows = []
    for f in sorted(Path(probe_dir).glob("round_*.jsonl")):
        m = re.fullmatch(r"round_(\d+)\.jsonl", f.name)
        if not m:
            continue
        rnd = int(m.group(1))
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            rec["round"] = rnd
            rows.append(rec)
    return pd.DataFrame(rows)


# ── MCQ text parsing ─────────────────────────────────────────────────────────
OPT_RE = re.compile(r"^\(([A-Z])\)\s*(.*)$")


def parse_mcq(mcq_text: str) -> tuple[str, list[tuple[str, str]]]:
    """Split 'stem\\n(A) ...\\n(B) ...' into (stem, [(letter, text), ...]).

    Falls back to (full text, []) when the text isn't in the expected shape.
    """
    lines = [l for l in mcq_text.splitlines()]
    stem_lines, options = [], []
    for line in lines:
        m = OPT_RE.match(line.strip())
        if m and not options and stem_lines is not None:
            options.append((m.group(1), m.group(2)))
        elif m and options:
            options.append((m.group(1), m.group(2)))
        elif not options:
            stem_lines.append(line)
        else:
            # Continuation of the previous option (wrapped line)
            letter, text = options[-1]
            options[-1] = (letter, text + " " + line.strip())
    stem = "\n".join(stem_lines).strip()
    if not options:
        return mcq_text, []
    return stem, options


def stem_of(mcq_text: str) -> str:
    return parse_mcq(mcq_text)[0]


# ── Render helpers ───────────────────────────────────────────────────────────
def pass_rate_color(p: float) -> str:
    """Green = Solver always right (easy), red = always wrong (hard/broken)."""
    if p >= 0.75:
        return "#16a34a"
    if p >= 0.4:
        return "#d97706"
    return "#dc2626"


def render_metric_box(label: str, value: str, color: str = "#1e293b"):
    st.markdown(
        f'<div class="metric-box"><div class="label">{label}</div>'
        f'<div class="value" style="color:{color};">{value}</div></div>',
        unsafe_allow_html=True,
    )


def render_round_card(rec: pd.Series, same_as_prev: bool | None):
    """One round's proposal for the current image."""
    rnd = int(rec["round"])
    gold = rec.get("gold_label", "?")
    stem, options = parse_mcq(rec["mcq_text"])

    if same_as_prev is None:
        badge, cls = "", "round-card"
    elif same_as_prev:
        badge, cls = ' <span style="color:#94a3b8;font-size:11px;">(same question as previous round)</span>', "round-card same-q"
    else:
        badge, cls = ' <span style="color:#6366f1;font-size:11px;">(new question)</span>', "round-card new-q"

    st.markdown(f"**Round {rnd}**{badge}")
    opts_html = ""
    if options:
        for letter, text in options:
            css = "mcq-opt gold" if letter == gold else "mcq-opt"
            opts_html += f'<div class="{css}">({letter}) {text}</div>'
        body = f'<div class="mcq-stem">{stem}</div>{opts_html}'
    else:
        body = f'<div class="mcq-stem">{stem}</div>'
    st.markdown(f'<div class="{cls}">{body}</div>', unsafe_allow_html=True)

    cols = st.columns(5)
    with cols[0]:
        render_metric_box("Gold", str(gold), "#dc2626")
    with cols[1]:
        p = rec.get("pass_rate")
        render_metric_box("Pass rate", f"{p:.3f}" if pd.notna(p) else "—",
                          pass_rate_color(p) if pd.notna(p) else "#1e293b")
    with cols[2]:
        u = rec.get("uncertainty")
        render_metric_box("Uncertainty", f"{u:.3f}" if pd.notna(u) else "—")
    with cols[3]:
        m = rec.get("margin")
        render_metric_box("Margin", f"{m:.3f}" if pd.notna(m) else "—")
    with cols[4]:
        nc = rec.get("n_committed")
        nf = rec.get("n_no_format")
        render_metric_box("Committed / no-fmt",
                          f"{int(nc) if pd.notna(nc) else '—'} / {int(nf) if pd.notna(nf) else '—'}")


# ── Sidebar ──────────────────────────────────────────────────────────────────
def build_sidebar(df: pd.DataFrame) -> tuple[str, list[int]]:
    st.sidebar.title("🔭 Probe Browser")

    images = sorted(df["image_path"].unique().tolist())
    rounds = sorted(df["round"].unique().tolist())
    st.sidebar.caption(f"**Images:** {len(images)}  |  **Rounds:** {rounds}")

    sel_rounds = st.sidebar.multiselect("Rounds shown", rounds, default=rounds)
    if not sel_rounds:
        sel_rounds = rounds

    # Sort images by a cross-round aggregate so the interesting ones surface first
    sort_key = st.sidebar.selectbox(
        "Order images by",
        ["mean pass_rate (hardest first)", "mean pass_rate (easiest first)",
         "mean uncertainty (highest first)", "mean margin (lowest first)",
         "image path"],
        index=0,
    )
    stats = df.groupby("image_path").agg(
        mean_pr=("pass_rate", "mean"), mean_u=("uncertainty", "mean"),
        mean_m=("margin", "mean"))
    if sort_key == "mean pass_rate (hardest first)":
        ordered = stats.sort_values("mean_pr").index.tolist()
    elif sort_key == "mean pass_rate (easiest first)":
        ordered = stats.sort_values("mean_pr", ascending=False).index.tolist()
    elif sort_key == "mean uncertainty (highest first)":
        ordered = stats.sort_values("mean_u", ascending=False).index.tolist()
    elif sort_key == "mean margin (lowest first)":
        ordered = stats.sort_values("mean_m").index.tolist()
    else:
        ordered = images

    labels = []
    for img in ordered:
        s = stats.loc[img]
        labels.append(f"{Path(img).name}  (pr={s['mean_pr']:.2f} u={s['mean_u']:.2f})")
    choice = st.sidebar.radio("Image", list(range(len(ordered))),
                              format_func=lambda i: labels[i])
    return ordered[choice], sorted(sel_rounds)


# ── Overview ─────────────────────────────────────────────────────────────────
def render_overview(df: pd.DataFrame):
    with st.expander("📊 Cross-round summary (all probe images)", expanded=False):
        per_round = df.groupby("round").agg(
            n=("image_path", "count"),
            mean_pass_rate=("pass_rate", "mean"),
            mean_uncertainty=("uncertainty", "mean"),
            mean_margin=("margin", "mean"),
            n_no_format=("n_no_format", "sum"),
        ).round(4)
        st.dataframe(per_round, use_container_width=True)

        st.markdown("**Per-image means (sorted by pass_rate):**")
        per_img = df.groupby("image_path").agg(
            mean_pass_rate=("pass_rate", "mean"),
            mean_uncertainty=("uncertainty", "mean"),
            mean_margin=("margin", "mean"),
            rounds=("round", "count"),
        ).round(4).sort_values("mean_pass_rate")
        st.dataframe(per_img, use_container_width=True, height=300)

        # How often does the Challenger re-ask the same question next round?
        repeats = 0
        total = 0
        for img, g in df.sort_values("round").groupby("image_path"):
            stems = [stem_of(t) for t in g["mcq_text"]]
            for a, b in zip(stems, stems[1:]):
                total += 1
                repeats += (a == b)
        if total:
            st.caption(
                f"Question repeats across consecutive rounds: **{repeats}/{total}** "
                f"({repeats / total:.0%}) of consecutive-round proposals keep the "
                "exact same question stem.")


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    inject_css()

    st.title("🔭 Probe Question Viewer")
    st.caption(f"Probe dir: `{PROBE_DIR.resolve()}`  |  Image root: `{IMAGE_ROOT.resolve()}`")

    if not PROBE_DIR.exists():
        st.error(f"Probe dir not found: `{PROBE_DIR.resolve()}`")
        return
    df = load_probes(str(PROBE_DIR))
    if df.empty:
        st.error(f"No round_*.jsonl files found in `{PROBE_DIR.resolve()}`.")
        return

    image_path, sel_rounds = build_sidebar(df)
    render_overview(df)

    sub = df[df["image_path"] == image_path].sort_values("round")
    sub = sub[sub["round"].isin(sel_rounds)]

    # ── Layout: image left, rounds right ─────────────────────────────────────
    left, right = st.columns([1, 2])

    with left:
        st.subheader("🖼️ Image")
        full = IMAGE_ROOT / image_path
        if full.exists():
            st.image(str(full), use_container_width=True)
            st.caption(f"`{image_path}`")
        else:
            st.warning(f"Image not found: `{full}`")

        st.markdown("---")
        st.subheader("📈 Difficulty trend")
        trend = sub.set_index("round")[["pass_rate", "uncertainty", "margin"]]
        if not trend.empty:
            st.line_chart(trend)

    with right:
        st.subheader("🃏 Proposed MCQ per round")
        if sub.empty:
            st.info("No probe records for this image in the selected rounds.")
            return
        prev_stem = None
        for _, rec in sub.iterrows():
            stem = stem_of(rec["mcq_text"])
            same = None if prev_stem is None else (stem == prev_stem)
            render_round_card(rec, same)
            prev_stem = stem

        with st.expander("🔍 Raw records (JSON)", expanded=False):
            st.json(sub.drop(columns=["round"]).to_dict(orient="records"))


if __name__ == "__main__":
    main()
