"""Collection viewer: browse MCQ collection outputs per round.

Consumes, per round under a run's ckpt_root:
  * ``data/metrics/round_N.json``   — generation/filter stats + pass-rate histogram
  * ``data/solver/round_N.parquet`` — the kept MCQs as solver training rows
                                      (tool/direct modes, images embedded)
  * ``data/probe/round_N.jsonl``    — fixed-image probe MCQs (tracked across rounds)

Usage:
    python3 -m examples.marvo.viewers.collection_viewer <ckpt_root> \
        [--round 1] [--no-serve] [--port 9902]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from examples.marvo.viewers.common import (
    BASE_CSS,
    DEFAULT_IMAGE_MAX_EDGE,
    load_resolved_config,
    read_jsonl,
    serve_file,
    thumb_from_data_url,
    thumb_from_file,
    write_viewer,
)


def discover_rounds(ckpt_root: Path) -> list[int]:
    rounds = []
    for path in sorted((ckpt_root / "data" / "metrics").glob("round_*.json")):
        stem = path.stem[6:]
        if stem.isdigit():
            rounds.append(int(stem))
    return rounds


def _load_solver_rows(parquet_path: Path, image_max_edge: int) -> list[dict[str, Any]]:
    if not parquet_path.exists():
        return []
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path)
    rows: list[dict[str, Any]] = []
    for record in table.to_pylist():
        meta = record.get("metadata") or {}
        rows.append(
            {
                "mode": meta.get("mode"),
                "mcq_text": meta.get("mcq_text"),
                "gold": meta.get("gold_label"),
                "pass_rate": meta.get("solver_pass_rate"),
                "uncertainty": meta.get("solver_uncertainty"),
                "margin": meta.get("solver_margin"),
                "category": record.get("category"),
                "image": thumb_from_data_url(meta["image_data_url"], image_max_edge)
                if meta.get("image_data_url")
                else None,
            }
        )
    return rows


def _load_probe(probe_path: Path, image_root: Path | None, image_max_edge: int) -> list[dict[str, Any]]:
    out = []
    for rec in read_jsonl(probe_path):
        image = None
        if image_root is not None and rec.get("image_path"):
            image = thumb_from_file(image_root / rec["image_path"], image_max_edge)
        out.append(
            {
                "image_path": rec.get("image_path"),
                "mcq_text": rec.get("mcq_text"),
                "gold": rec.get("gold_label"),
                "pass_rate": rec.get("pass_rate"),
                "uncertainty": rec.get("uncertainty"),
                "margin": rec.get("margin"),
                "n_committed": rec.get("n_committed"),
                "n_no_format": rec.get("n_no_format"),
                "image": image,
            }
        )
    return out


def build_collection_payload(
    ckpt_root: str | Path,
    rounds: list[int] | None = None,
    image_max_edge: int = DEFAULT_IMAGE_MAX_EDGE,
) -> dict[str, Any]:
    ckpt_root = Path(ckpt_root)
    cfg = load_resolved_config(ckpt_root)
    image_root = (cfg.get("data") or {}).get("image_root")
    image_root = Path(image_root) if image_root else None

    if rounds is None:
        rounds = discover_rounds(ckpt_root)
    if not rounds:
        raise SystemExit(f"No data/metrics/round_*.json under {ckpt_root}")

    out_rounds: list[dict[str, Any]] = []
    for r in rounds:
        metrics_path = ckpt_root / "data" / "metrics" / f"round_{r}.json"
        metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
        metrics.pop("per_mcq", None)  # redundant with the histograms; keeps payload small
        out_rounds.append(
            {
                "round": r,
                "metrics": metrics,
                "rows": _load_solver_rows(ckpt_root / "data" / "solver" / f"round_{r}.parquet", image_max_edge),
                "probe": _load_probe(ckpt_root / "data" / "probe" / f"round_{r}.jsonl", image_root, image_max_edge),
            }
        )
    return {"kind": "collection", "ckpt_root": str(ckpt_root), "rounds": out_rounds}


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>__TITLE__</title>
  <style>__BASE_CSS__
    body { overflow: hidden; }
    .app { height: 100vh; display: flex; flex-direction: column; gap: 12px; padding: 14px; }
    .topbar { padding: 12px 14px; display: flex; gap: 14px; align-items: center; flex-wrap: wrap; }
    .topbar h1 { font-size: 15px; margin: 0; }
    .tabs { display: flex; gap: 6px; }
    .tab {
      border: 1px solid var(--line); border-radius: 8px; padding: 5px 12px; cursor: pointer;
      background: rgba(255,255,255,0.6); font-size: 12.5px; font-weight: 700;
    }
    .tab.active { border-color: var(--accent); background: #fff4ec; color: var(--accent); }
    .content { flex: 1 1 auto; overflow: auto; padding: 14px; }
    .section { margin-bottom: 22px; }
    .section h2 { font-size: 13px; margin: 0 0 8px; color: var(--accent); }
    .cards { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 10px; }
    .card {
      border: 1px solid var(--line); border-radius: 10px; padding: 8px 14px;
      background: rgba(255,255,255,0.6); font-size: 12px; color: var(--muted);
    }
    .card b { display: block; font-size: 17px; color: var(--ink); }
    .hist { display: flex; align-items: flex-end; gap: 6px; height: 110px; margin-top: 6px; }
    .hist .bar { flex: 0 0 90px; display: flex; flex-direction: column; align-items: center; gap: 3px; height: 100%; justify-content: flex-end; }
    .hist .fill { width: 100%; border-radius: 5px 5px 0 0; background: #2f6d9b; position: relative; }
    .hist .fill.kept { background: var(--good); }
    .hist .n { font-size: 11px; font-weight: 700; }
    .hist .lbl { font-size: 10.5px; color: var(--muted); }
    .hist-wrap { display: flex; gap: 26px; flex-wrap: wrap; }
    .hist-title { font-size: 12px; color: var(--muted); font-weight: 700; }
    .filters { display: flex; gap: 8px; margin-bottom: 8px; flex-wrap: wrap; align-items: center; font-size: 12px; color: var(--muted); }
    .row-card {
      display: grid; grid-template-columns: auto minmax(0,1fr); gap: 14px;
      border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; margin: 8px 0;
      background: rgba(255,255,255,0.55);
    }
    .row-card img { max-width: 240px; max-height: 170px; }
    .mcq-text { white-space: pre-wrap; font-size: 13px; line-height: 1.5; margin: 6px 0; }
    .empty { padding: 40px; text-align: center; color: var(--muted); }
  </style>
</head>
<body>
  <div class="app">
    <div class="panel topbar">
      <h1>collection viewer</h1>
      <div class="tabs" id="tabs"></div>
      <span class="chip" id="runChip"></span>
    </div>
    <div class="panel content" id="content"></div>
  </div>

  <script>
    const DATA = __DATA__;
    const el = id => document.getElementById(id);
    const esc = v => `${v ?? ''}`.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
    const pct = v => v == null ? '—' : (v * 100).toFixed(1) + '%';
    let cur = 0;

    function histBlock(title, stats, keptBand) {
      const hist = (stats && stats.pass_rate_hist) || {};
      const order = ['=0', '(0,0.25)', '[0.25,0.75]', '(0.75,1)', '=1'];
      const max = Math.max(1, ...order.map(k => hist[k] || 0));
      return `<div><div class="hist-title">${esc(title)} (n=${stats?.n ?? 0}, mean pass ${pct(stats?.mean_pass_rate)}, mean margin ${stats?.mean_margin == null ? '—' : stats.mean_margin.toFixed(3)})</div>
        <div class="hist">` + order.map(k => {
          const n = hist[k] || 0;
          const inBand = keptBand && k === '[0.25,0.75]';
          return `<div class="bar"><span class="n">${n}</span>
            <div class="fill${inBand ? ' kept' : ''}" style="height:${Math.round(n / max * 78)}px" title="${esc(k)}: ${n}"></div>
            <span class="lbl">${esc(k)}</span></div>`;
        }).join('') + '</div></div>';
    }

    function renderMetrics(rd) {
      const m = rd.metrics || {};
      const band = m.difficulty_band || [];
      return `<div class="cards">
        <div class="card"><b>${m.n_generated ?? '—'}</b>generated</div>
        <div class="card"><b>${m.n_kept ?? '—'}</b>kept MCQs</div>
        <div class="card"><b>${pct(m.yield)}</b>yield</div>
        <div class="card"><b>${m.filter_k ?? '—'}</b>filter k</div>
        <div class="card"><b>[${band.join(', ')}]</b>difficulty band</div>
        <div class="card"><b>${rd.rows.length}</b>training rows</div>
      </div>
      <div class="hist-wrap">
        ${histBlock('all generated', m.all_generated, true)}
        ${histBlock('kept', m.kept, false)}
      </div>`;
    }

    function rowCard(r, i, showMode) {
      return `<div class="row-card">
        <div>${r.image ? `<img class="thumb" src="${r.image.data_url}">` : ''}</div>
        <div>
          <span class="chip">#${i}</span>
          ${showMode ? `<span class="chip">mode <b>${esc(r.mode ?? '')}</b></span>` : ''}
          <span class="chip">gold <b>${esc(r.gold ?? '')}</b></span>
          <span class="chip">pass <b>${pct(r.pass_rate)}</b></span>
          <span class="chip">margin <b>${r.margin == null ? '—' : r.margin.toFixed(3)}</b></span>
          ${r.n_no_format ? `<span class="badge badge-bad">no_format ×${r.n_no_format}</span>` : ''}
          ${r.image_path ? `<span class="chip">${esc(r.image_path)}</span>` : ''}
          <div class="mcq-text">${esc(r.mcq_text ?? '')}</div>
        </div>
      </div>`;
    }

    function renderRows(rd) {
      if (!rd.rows.length) return '<div class="empty">no solver parquet for this round</div>';
      return `<div class="filters">
          mode <select id="modeF"><option value="">both</option><option>tool</option><option>direct</option></select>
          pass-rate <select id="bandF">
            <option value="">all</option><option value="lo">&lt; 0.25</option>
            <option value="band">in band [0.25, 0.75]</option><option value="hi">&gt; 0.75</option>
          </select>
          <input type="text" id="rowSearch" placeholder="search MCQ text" size="30">
          <span id="rowCount"></span>
        </div><div id="rows"></div>`;
    }

    function applyRowFilters(rd) {
      const mode = el('modeF')?.value ?? '';
      const band = el('bandF')?.value ?? '';
      const q = (el('rowSearch')?.value ?? '').trim().toLowerCase();
      const shown = rd.rows.filter(r => {
        if (mode && r.mode !== mode) return false;
        if (band === 'lo' && !(r.pass_rate < 0.25)) return false;
        if (band === 'band' && !(r.pass_rate >= 0.25 && r.pass_rate <= 0.75)) return false;
        if (band === 'hi' && !(r.pass_rate > 0.75)) return false;
        if (q && !(r.mcq_text ?? '').toLowerCase().includes(q)) return false;
        return true;
      });
      el('rowCount').textContent = `${shown.length} / ${rd.rows.length} rows`;
      el('rows').innerHTML = shown.map((r, i) => rowCard(r, i, true)).join('');
    }

    function renderProbe() {
      const roundsWithProbe = DATA.rounds.filter(rd => rd.probe.length);
      if (!roundsWithProbe.length) return '';
      let html = '<div class="section"><h2>fixed-image probe (same images each round — watch the questions evolve)</h2>';
      const byImage = {};
      for (const rd of roundsWithProbe) {
        for (const p of rd.probe) {
          (byImage[p.image_path] = byImage[p.image_path] || {image: p.image, rounds: {}}).rounds[rd.round] = p;
        }
      }
      for (const [img, info] of Object.entries(byImage)) {
        html += `<div class="row-card"><div>${info.image ? `<img class="thumb" src="${info.image.data_url}">` : ''}</div>
          <div><span class="chip">${esc(img)}</span>`;
        for (const rd of roundsWithProbe) {
          const p = info.rounds[rd.round];
          if (!p) continue;
          html += `<div style="margin-top:6px"><span class="round-tag badge badge-neutral">round ${rd.round}</span>
            <span class="chip">gold <b>${esc(p.gold ?? '')}</b></span>
            <span class="chip">pass <b>${pct(p.pass_rate)}</b></span>
            <span class="chip">margin <b>${p.margin == null ? '—' : p.margin.toFixed(3)}</b></span>
            <div class="mcq-text">${esc(p.mcq_text ?? '')}</div></div>`;
        }
        html += '</div></div>';
      }
      return html + '</div>';
    }

    function render() {
      const rd = DATA.rounds[cur];
      el('content').innerHTML =
        `<div class="section"><h2>round ${rd.round} — generation &amp; filtering</h2>${renderMetrics(rd)}</div>`
        + `<div class="section"><h2>round ${rd.round} — solver training rows (kept MCQs, tool+direct)</h2>${renderRows(rd)}</div>`
        + renderProbe();
      for (const id of ['modeF', 'bandF', 'rowSearch']) {
        if (el(id)) el(id).addEventListener('input', () => applyRowFilters(rd));
      }
      if (el('rows')) applyRowFilters(rd);
    }

    function boot() {
      el('runChip').textContent = DATA.ckpt_root.split('/').pop();
      el('tabs').innerHTML = DATA.rounds.map((rd, i) =>
        `<div class="tab${i === cur ? ' active' : ''}" data-i="${i}">round ${rd.round}</div>`).join('');
      for (const node of el('tabs').querySelectorAll('.tab')) {
        node.addEventListener('click', () => {
          cur = Number(node.dataset.i);
          for (const t of el('tabs').querySelectorAll('.tab')) t.classList.toggle('active', Number(t.dataset.i) === cur);
          render();
        });
      }
      render();
    }
    boot();
  </script>
</body>
</html>
""".replace("__BASE_CSS__", BASE_CSS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ckpt_root", help="Run ckpt_root containing data/metrics|solver|probe")
    parser.add_argument("--round", dest="rounds", type=int, action="append", default=None,
                        help="Round to include (repeatable; default: all discovered)")
    parser.add_argument("--image-max-edge", type=int, default=DEFAULT_IMAGE_MAX_EDGE)
    parser.add_argument("--out", default=None, help="Output HTML path (default: <ckpt_root>/data/collection_viewer.html)")
    parser.add_argument("--serve", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--port", type=int, default=9902)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = build_collection_payload(args.ckpt_root, rounds=args.rounds, image_max_edge=args.image_max_edge)
    out = Path(args.out) if args.out else Path(args.ckpt_root) / "data" / "collection_viewer.html"
    write_viewer(out, "collection viewer", payload, HTML_TEMPLATE)
    print(f"html: {out}")
    for rd in payload["rounds"]:
        print(f"round {rd['round']}: {len(rd['rows'])} rows, {len(rd['probe'])} probe MCQs")
    if args.serve:
        serve_file(out, args.port)


if __name__ == "__main__":
    main()
