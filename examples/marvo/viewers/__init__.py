"""HTML viewers for the intermediate outputs a v2 run drops in its ckpt_root.

Each viewer assembles a payload from the on-disk artifacts, embeds it in a
single self-contained HTML file (works over both http and file://), and
optionally serves it — same usage pattern as ``tools/rollout_token_viewer.py``:

    python3 -m examples.marvo.viewers.eval_viewer <ckpt_root>
    python3 -m examples.marvo.viewers.collection_viewer <ckpt_root>
    python3 -m examples.marvo.viewers.parquet_viewer <parquet_path>
    python3 -m examples.marvo.viewers.probe_viewer <ckpt_root> [<ckpt_root> ...]
"""
