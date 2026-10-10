"""Shared helpers for the v2 checkpoint viewers.

The viewers all follow the same shape: build a JSON payload from ckpt_root
artifacts, embed it in a single self-contained HTML file (so it works over
file:// too), and optionally serve the file over a local static server.
"""

from __future__ import annotations

import base64
import functools
import io
import json
import socketserver
from http.server import SimpleHTTPRequestHandler
from pathlib import Path
from typing import Any

DEFAULT_IMAGE_MAX_EDGE = 448


def read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def load_resolved_config(ckpt_root: str | Path) -> dict[str, Any]:
    """Read the run's resolved config snapshot (empty dict if unavailable)."""
    cfg_path = Path(ckpt_root) / "snapshots" / "latest" / "resolved_config.json"
    if not cfg_path.exists():
        return {}
    try:
        return json.loads(cfg_path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def find_benchmark(cfg: dict[str, Any], name: str | None) -> dict[str, Any] | None:
    """Pick a benchmark entry {name, questions, image_root} from the resolved config."""
    benchmarks = (cfg.get("eval") or {}).get("benchmarks") or []
    if name is None:
        return benchmarks[0] if benchmarks else None
    for b in benchmarks:
        if b.get("name") == name:
            return b
    return None


# --------------------------------------------------------------------------- #
# Image thumbnails
# --------------------------------------------------------------------------- #
def _encode_thumb(image, max_edge: int) -> dict[str, Any]:
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    orig_w, orig_h = image.size
    longest = max(orig_w, orig_h) or 1
    if max_edge and longest > max_edge:
        scale = max_edge / longest
        image = image.resize((max(1, round(orig_w * scale)), max(1, round(orig_h * scale))))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=80)
    return {
        "data_url": "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"),
        "width": orig_w,
        "height": orig_h,
    }


def thumb_from_file(path: str | Path, max_edge: int = DEFAULT_IMAGE_MAX_EDGE) -> dict[str, Any] | None:
    from PIL import Image

    try:
        with Image.open(path) as img:
            return _encode_thumb(img, max_edge)
    except (OSError, ValueError):
        return None


def thumb_from_data_url(data_url: str, max_edge: int = DEFAULT_IMAGE_MAX_EDGE) -> dict[str, Any] | None:
    from PIL import Image

    try:
        raw = base64.b64decode(data_url.split(",", 1)[1])
        with Image.open(io.BytesIO(raw)) as img:
            return _encode_thumb(img, max_edge)
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# HTML writer + server
# --------------------------------------------------------------------------- #
def embed_payload(payload: dict[str, Any]) -> str:
    """Serialize a payload for inline <script> embedding (</script>-safe)."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def write_viewer(out_path: str | Path, title: str, payload: dict[str, Any], template: str) -> Path:
    out_path = Path(out_path)
    html = template.replace("__TITLE__", title).replace("__DATA__", embed_payload(payload))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return


def serve_file(html_path: str | Path, port: int) -> None:
    html_path = Path(html_path)
    handler = functools.partial(_QuietHandler, directory=str(html_path.parent))
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("0.0.0.0", port), handler) as httpd:
        print(f"Serving http://127.0.0.1:{port}/{html_path.name}")
        print("Press Ctrl+C to stop.")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


# --------------------------------------------------------------------------- #
# Shared CSS (same palette as tools/rollout_token_viewer.py)
# --------------------------------------------------------------------------- #
BASE_CSS = """
    :root {
      --bg: #f4f1ea;
      --panel: #fffaf2;
      --ink: #22201c;
      --muted: #6f675d;
      --line: #d8cebf;
      --accent: #b5502a;
      --good: #2c6b2c;
      --good-bg: #d8efd2;
      --bad: #9a2c1f;
      --bad-bg: #f3d4cf;
      --neutral-bg: #efe6d4;
    }
    * { box-sizing: border-box; }
    html, body { height: 100%; margin: 0; }
    body {
      font-family: "IBM Plex Sans", system-ui, sans-serif;
      color: var(--ink);
      background: radial-gradient(circle at top left, #fffdf8 0, #f6efe2 34%, #f1e8da 100%);
    }
    .panel {
      background: rgba(255, 250, 242, 0.94);
      border: 1px solid var(--line);
      border-radius: 12px;
      box-shadow: 0 8px 30px rgba(73, 52, 23, 0.07);
      min-height: 0;
    }
    .chip {
      font-size: 11px;
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 2px 9px;
      background: rgba(255,255,255,0.7);
      color: var(--muted);
    }
    .chip b { color: var(--ink); }
    .badge {
      font-size: 11px; font-weight: 700; border-radius: 6px; padding: 2px 7px;
      display: inline-block;
    }
    .badge-good { background: var(--good-bg); color: var(--good); }
    .badge-bad { background: var(--bad-bg); color: var(--bad); }
    .badge-neutral { background: var(--neutral-bg); color: #7a6f59; }
    table.stats { border-collapse: collapse; font-size: 12.5px; }
    table.stats th, table.stats td {
      border: 1px solid var(--line); padding: 4px 10px; text-align: right;
      font-variant-numeric: tabular-nums;
    }
    table.stats th { background: #fbf5ea; color: var(--muted); font-size: 11px; }
    table.stats td:first-child, table.stats th:first-child { text-align: left; }
    input[type=text], select {
      border: 1px solid var(--line); border-radius: 8px; padding: 6px 8px;
      font: inherit; background: white;
    }
    pre.resp {
      white-space: pre-wrap; word-break: break-word;
      font-family: "IBM Plex Mono", ui-monospace, Menlo, monospace;
      font-size: 12px; line-height: 1.5;
      background: rgba(255,255,255,0.6);
      border: 1px solid var(--line); border-radius: 8px;
      padding: 8px; margin: 6px 0 0; max-height: 320px; overflow: auto;
    }
    img.thumb { border-radius: 6px; border: 1px solid var(--line); display: block; }
"""
