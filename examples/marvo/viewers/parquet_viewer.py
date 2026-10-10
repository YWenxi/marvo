"""Parquet viewer: browse a training-data parquet's rows (messages + images).

Works for any v2 training parquet — e.g. the challenger prompt parquet
(``data/challenger_<variant>_round_N.parquet``) or the solver rows parquet
(``data/solver/round_N.parquet``). Renders each row's message thread with
role tags, embedded images, and the metadata struct.

Usage:
    python3 -m examples.marvo.viewers.parquet_viewer <parquet_path> \
        [--no-serve] [--port 9903]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from examples.marvo.viewers.common import (
    BASE_CSS,
    DEFAULT_IMAGE_MAX_EDGE,
    serve_file,
    thumb_from_data_url,
    thumb_from_file,
    write_viewer,
)

_META_SKIP = {"image_data_url"}  # rendered as images, not text
_META_MAX = 800


def _image_ref_to_thumb(ref: Any, parquet_dir: Path, max_edge: int) -> dict[str, Any] | None:
    if not isinstance(ref, str):
        return None
    if ref.startswith("data:"):
        return thumb_from_data_url(ref, max_edge)
    path = Path(ref)
    if not path.is_absolute():
        path = parquet_dir / path
    return thumb_from_file(path, max_edge)


def _clean_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, value in meta.items():
        if key in _META_SKIP or value is None:
            continue
        if isinstance(value, list) and not value:
            continue
        text = str(value)
        out[key] = text if len(text) <= _META_MAX else text[:_META_MAX] + f"...<{len(text)}>"
    return out


def build_parquet_payload(
    parquet_path: str | Path,
    image_max_edge: int = DEFAULT_IMAGE_MAX_EDGE,
    max_rows: int | None = None,
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    parquet_path = Path(parquet_path)
    if not parquet_path.exists():
        raise SystemExit(f"parquet not found: {parquet_path}")
    table = pq.read_table(parquet_path)
    records = table.to_pylist()
    if max_rows is not None:
        records = records[:max_rows]

    rows: list[dict[str, Any]] = []
    for i, record in enumerate(records):
        meta = record.get("metadata") or {}
        images = []
        for ref in record.get("images") or []:
            thumb = _image_ref_to_thumb(ref, parquet_path.parent, image_max_edge)
            if thumb:
                images.append(thumb)
        messages = [
            {"role": m.get("role"), "content": m.get("content")}
            for m in record.get("messages") or []
        ]
        rows.append(
            {
                "idx": i,
                "category": record.get("category"),
                "messages": messages,
                "images": images,
                "metadata": _clean_metadata(meta),
            }
        )
    return {
        "kind": "parquet",
        "parquet_path": str(parquet_path),
        "num_rows": len(rows),
        "columns": [f.name for f in table.schema],
        "rows": rows,
    }


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>__TITLE__</title>
  <style>__BASE_CSS__
    body { overflow: hidden; }
    .app { height: 100vh; display: grid; grid-template-columns: 300px minmax(0, 1fr); gap: 12px; padding: 14px; }
    .sidebar { display: flex; flex-direction: column; overflow: hidden; }
    .sidebar h1 { font-size: 14px; margin: 0; padding: 12px 12px 4px; }
    .sidebar .sub { color: var(--muted); font-size: 11px; padding: 0 12px 8px; word-break: break-all; }
    .sidebar .search { padding: 0 12px 8px; }
    .sidebar input { width: 100%; }
    .row-list { overflow: auto; flex: 1 1 auto; padding: 0 8px 8px; }
    .row-item {
      border: 1px solid var(--line); border-radius: 8px; padding: 6px 9px; margin: 4px 0;
      cursor: pointer; background: rgba(255,255,255,0.6); font-size: 12px;
    }
    .row-item:hover { background: rgba(255,255,255,0.95); }
    .row-item.active { border-color: var(--accent); background: #fff4ec; }
    .row-item .rid { font-weight: 700; }
    .row-item .cat { color: var(--muted); font-size: 11px; }
    .row-item .snippet { color: var(--muted); font-size: 11px; margin-top: 2px;
      overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .main { overflow: auto; padding: 14px; }
    .msg {
      border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; margin: 8px 0;
      background: rgba(255,255,255,0.55);
    }
    .msg .role { font-weight: 700; font-size: 12px; color: var(--accent); text-transform: uppercase; }
    .msg .content { white-space: pre-wrap; word-break: break-word; font-size: 12.5px;
      line-height: 1.5; font-family: "IBM Plex Mono", ui-monospace, Menlo, monospace; margin-top: 4px; }
    .imgs { display: flex; gap: 10px; flex-wrap: wrap; margin: 8px 0; }
    .imgs img { max-width: 300px; max-height: 210px; }
    table.meta { border-collapse: collapse; font-size: 12px; margin-top: 6px; }
    table.meta td { border: 1px solid var(--line); padding: 3px 8px; vertical-align: top; }
    table.meta td:first-child { color: var(--muted); font-weight: 700; white-space: nowrap; }
    .empty { padding: 40px; text-align: center; color: var(--muted); }
  </style>
</head>
<body>
  <div class="app">
    <div class="panel sidebar">
      <h1 id="title">parquet viewer</h1>
      <div class="sub" id="subtitle"></div>
      <div class="search"><input type="text" id="search" placeholder="search rows (text / metadata)"></div>
      <div class="row-list" id="rowList"></div>
    </div>
    <div class="panel main" id="main"><div class="empty">select a row on the left</div></div>
  </div>

  <script>
    const DATA = __DATA__;
    const el = id => document.getElementById(id);
    const esc = v => `${v ?? ''}`.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
    let selected = null;

    function haystack(r) {
      return (r.messages.map(m => m.content).join(' ') + ' ' + Object.values(r.metadata).join(' ')
        + ' ' + (r.category ?? '')).toLowerCase();
    }
    function renderList() {
      const q = el('search').value.trim().toLowerCase();
      const shown = DATA.rows.filter(r => !q || haystack(r).includes(q));
      el('rowList').innerHTML = shown.map(r => {
        const first = (r.messages.find(m => m.role === 'user') || r.messages[0] || {}).content || '';
        return `<div class="row-item${selected === r.idx ? ' active' : ''}" data-idx="${r.idx}">
          <span class="rid">row ${r.idx}</span> <span class="cat">${esc(r.category ?? '')}</span>
          <div class="snippet">${esc(first.slice(0, 120))}</div>
        </div>`;
      }).join('') || '<div class="empty">no rows match</div>';
      for (const node of el('rowList').querySelectorAll('.row-item')) {
        node.addEventListener('click', () => { selected = Number(node.dataset.idx); renderList(); renderMain(); });
      }
    }
    function renderMain() {
      const r = DATA.rows.find(x => x.idx === selected);
      if (!r) { el('main').innerHTML = '<div class="empty">select a row on the left</div>'; return; }
      let html = `<div class="imgs">${r.images.map(im =>
        `<img class="thumb" src="${im.data_url}" title="${im.width}×${im.height}">`).join('')}</div>`;
      for (const m of r.messages) {
        html += `<div class="msg"><div class="role">${esc(m.role ?? '')}</div>
          <div class="content">${esc(m.content ?? '')}</div></div>`;
      }
      const meta = Object.entries(r.metadata);
      if (meta.length) {
        html += `<h2 style="font-size:13px;color:var(--accent)">metadata</h2><table class="meta">`
          + meta.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${esc(v)}</td></tr>`).join('') + '</table>';
      }
      el('main').innerHTML = html;
    }
    function boot() {
      el('title').textContent = DATA.parquet_path.split('/').pop();
      el('subtitle').textContent = `${DATA.num_rows} rows · cols: ${DATA.columns.join(', ')}`;
      el('search').addEventListener('input', renderList);
      renderList();
      if (DATA.rows.length) { selected = DATA.rows[0].idx; renderList(); renderMain(); }
    }
    boot();
  </script>
</body>
</html>
""".replace("__BASE_CSS__", BASE_CSS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parquet_path", help="Training parquet to browse")
    parser.add_argument("--image-max-edge", type=int, default=DEFAULT_IMAGE_MAX_EDGE)
    parser.add_argument("--max-rows", type=int, default=None, help="Cap rows embedded in the HTML")
    parser.add_argument("--out", default=None, help="Output HTML path (default: <parquet>.viewer.html)")
    parser.add_argument("--serve", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--port", type=int, default=9903)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = build_parquet_payload(args.parquet_path, image_max_edge=args.image_max_edge, max_rows=args.max_rows)
    parquet_path = Path(args.parquet_path)
    out = Path(args.out) if args.out else parquet_path.with_suffix(".viewer.html")
    write_viewer(out, f"{parquet_path.name} viewer", payload, HTML_TEMPLATE)
    print(f"html: {out}")
    print(f"rows: {payload['num_rows']}")
    if args.serve:
        serve_file(out, args.port)


if __name__ == "__main__":
    main()
