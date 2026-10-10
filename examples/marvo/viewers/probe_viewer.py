"""Probe viewer: how a fixed batch of images' questions evolve across rounds.

Consumes, per round under a run's ckpt_root:
  * ``data/probe/round_N.jsonl`` — fixed-image probe MCQs (one per image,
    no difficulty filter — see ``data/collect.py:_run_probe``)

Layout: one row per probe image, one column per round; each cell is the MCQ
the Challenger wrote for that image in that round, with pass-rate/gold stats
and an optional word diff against the previous round. Star rows to build a
paper-figure shortlist (persisted in localStorage), then flip to a chrome-
less "paper view" of just the starred rows, or copy the starred image paths.

Accepts multiple ckpt_roots (one tab per run) so runs can be compared:

    python3 -m examples.marvo.viewers.probe_viewer \
        <ckpt_root> [<ckpt_root> ...] [--image-max-edge 640] [--port 9903]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from examples.marvo.viewers.common import (
    BASE_CSS,
    DEFAULT_IMAGE_MAX_EDGE,
    load_resolved_config,
    read_jsonl,
    serve_file,
    thumb_from_file,
    write_viewer,
)

PROBE_IMAGE_MAX_EDGE = 640  # paper picking wants readable images


def discover_probe_rounds(ckpt_root: Path) -> list[int]:
    rounds = []
    probe_dir = ckpt_root / "data" / "probe"
    if probe_dir.exists():
        for path in sorted(probe_dir.glob("round_*.jsonl")):
            stem = path.stem[6:]
            if stem.isdigit():
                rounds.append(int(stem))
    return rounds


def _probe_image_root(ckpt_root: Path) -> Path | None:
    """image_root for a run: v2 resolved-config JSON first, then the v1-era
    ``snapshots/latest/config.yaml`` (older runs have no JSON snapshot)."""
    cfg = load_resolved_config(ckpt_root)
    image_root = (cfg.get("data") or {}).get("image_root")
    if image_root:
        return Path(image_root)
    yaml_path = ckpt_root / "snapshots" / "latest" / "config.yaml"
    if yaml_path.exists():
        import yaml

        try:
            cfg_yaml = yaml.safe_load(yaml_path.read_text()) or {}
        except yaml.YAMLError:
            return None
        image_root = cfg_yaml.get("image_root") or (cfg_yaml.get("data") or {}).get("image_root")
        if image_root:
            return Path(image_root)
    return None


def build_run_payload(ckpt_root: Path, image_max_edge: int) -> dict[str, Any]:
    image_root = _probe_image_root(ckpt_root)

    rounds = discover_probe_rounds(ckpt_root)
    if not rounds:
        raise SystemExit(f"No data/probe/round_*.jsonl under {ckpt_root}")

    # Group by image, preserving first-appearance order (the probe batch order).
    images: dict[str, dict[str, Any]] = {}
    for r in rounds:
        for rec in read_jsonl(ckpt_root / "data" / "probe" / f"round_{r}.jsonl"):
            image_path = rec.get("image_path")
            if not image_path:
                continue
            entry = images.setdefault(image_path, {"image_path": image_path, "cells": {}})
            entry["cells"][str(r)] = {
                "mcq_text": rec.get("mcq_text"),
                "gold": rec.get("gold_label"),
                "challenger": rec.get("challenger_label"),
                "pass_rate": rec.get("pass_rate"),
                "uncertainty": rec.get("uncertainty"),
                "margin": rec.get("margin"),
                "n_committed": rec.get("n_committed"),
                "n_no_format": rec.get("n_no_format"),
            }
    for entry in images.values():
        entry["image"] = (
            thumb_from_file(image_root / entry["image_path"], image_max_edge)
            if image_root is not None
            else None
        )
    return {
        "name": ckpt_root.name,
        "ckpt_root": str(ckpt_root),
        "image_root": str(image_root) if image_root else None,
        "rounds": rounds,
        "images": list(images.values()),
    }


def build_probe_payload(
    ckpt_roots: list[str | Path], image_max_edge: int = PROBE_IMAGE_MAX_EDGE
) -> dict[str, Any]:
    runs = [build_run_payload(Path(root), image_max_edge) for root in ckpt_roots]
    return {"kind": "probe", "runs": runs}


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>__TITLE__</title>
  <style>__BASE_CSS__
    body { overflow: hidden; }
    .app { height: 100vh; display: flex; flex-direction: column; gap: 10px; padding: 12px; }
    .topbar {
      flex: 0 0 auto; /* never shrink: wrapped tabs must not spill over the table */
      padding: 8px 12px; display: flex; flex-direction: column; gap: 6px;
    }
    .topbar h1 { font-size: 14px; margin: 0; }
    .bar-row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
    .tabs {
      display: flex; gap: 4px; flex-wrap: wrap;
      max-height: 84px; overflow-y: auto; /* many runs: scrollable strip, capped height */
    }
    .tab {
      border: 1px solid var(--line); border-radius: 7px; padding: 2px 8px; cursor: pointer;
      background: rgba(255,255,255,0.6); font-size: 11px; font-weight: 700; max-width: 240px;
      overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 0 0 auto;
    }
    .tab.active { border-color: var(--accent); background: #fff4ec; color: var(--accent); }
    .btn {
      border: 1px solid var(--line); border-radius: 8px; padding: 5px 11px; cursor: pointer;
      background: rgba(255,255,255,0.7); font: inherit; font-size: 12px; font-weight: 700;
    }
    .btn.on { border-color: var(--accent); background: #fff4ec; color: var(--accent); }
    .btn:hover { border-color: var(--accent); }
    .content { flex: 1 1 auto; overflow: auto; padding: 12px; }
    table.grid { border-collapse: separate; border-spacing: 0; width: max-content; min-width: 100%; }
    table.grid th, table.grid td {
      border-bottom: 1px solid var(--line); border-right: 1px solid var(--line);
      padding: 8px 10px; vertical-align: top; text-align: left;
    }
    table.grid thead th {
      position: sticky; top: 0; z-index: 3; background: #fbf5ea; font-size: 11.5px;
      color: var(--muted); border-top: 1px solid var(--line);
    }
    table.grid th:first-child, table.grid td:first-child {
      border-left: 1px solid var(--line);
    }
    .col-img { position: sticky; left: 0; z-index: 2; background: var(--panel); width: 300px; min-width: 300px; }
    thead .col-img { z-index: 4; background: #fbf5ea; }
    .round-col { min-width: 280px; max-width: 380px; }
    .imgbox img { max-width: 270px; max-height: 210px; }
    .imgpath { font-size: 10.5px; color: var(--muted); word-break: break-all; margin-top: 5px; }
    .star { cursor: pointer; font-size: 17px; color: #c9bda9; user-select: none; }
    .star.on { color: #e0962a; }
    .spark { display: flex; align-items: flex-end; gap: 3px; height: 26px; margin-top: 6px; }
    .spark .sb { width: 16px; border-radius: 2px 2px 0 0; }
    .spark .sl { font-size: 9px; color: var(--muted); text-align: center; width: 16px; }
    .spark-col { display: flex; flex-direction: column; align-items: center; gap: 1px; }
    .mcq-text { white-space: pre-wrap; font-size: 12.5px; line-height: 1.5; margin: 5px 0 0; }
    .cell-head { display: flex; gap: 5px; flex-wrap: wrap; align-items: center; }
    .pass-chip { font-size: 11px; font-weight: 700; border-radius: 6px; padding: 1px 7px; color: white; }
    .empty-cell { color: var(--muted); font-size: 11.5px; }
    .diff-del { background: var(--bad-bg); color: var(--bad); text-decoration: line-through; border-radius: 3px; }
    .diff-ins { background: var(--good-bg); color: var(--good); border-radius: 3px; }
    .rowdim td { opacity: 0.38; }
    .toast {
      position: fixed; bottom: 16px; left: 50%; transform: translateX(-50%);
      background: var(--ink); color: var(--panel); border-radius: 8px; padding: 7px 14px;
      font-size: 12.5px; opacity: 0; transition: opacity .25s; pointer-events: none; z-index: 9;
    }
    /* paper view: no chrome, just the starred rows */
    body.paper { background: white; }
    body.paper .topbar, body.paper .star, body.paper .spark, body.paper .imgpath,
    body.paper .filters-line { display: none; }
    body.paper .app { padding: 0; gap: 0; }
    body.paper .content { border: none; box-shadow: none; border-radius: 0; background: white; }
    body.paper table.grid th, body.paper table.grid td { border-color: #bbb; }
    body.paper .col-img { background: white; }
    body.paper thead th { background: #eee; }
  </style>
</head>
<body>
  <div class="app">
    <div class="panel topbar">
      <div class="bar-row">
        <h1>probe viewer</h1>
        <button class="btn" id="diffBtn" title="word-diff each round's question against the previous round">diff</button>
        <button class="btn" id="starBtn" title="show starred rows only">★ starred (<span id="starN">0</span>)</button>
        <select id="sortSel" title="row order">
          <option value="batch">batch order</option>
          <option value="var">pass-rate variance ↓</option>
          <option value="delta">pass Δ first→last ↓</option>
          <option value="last">last-round pass ↑</option>
        </select>
        <input type="text" id="searchBox" placeholder="search question/image" size="22">
        <button class="btn" id="copyBtn" title="copy starred image paths as JSON">copy starred</button>
        <button class="btn" id="paperBtn" title="chrome-less view of starred rows for screenshots">paper view</button>
      </div>
      <div class="tabs" id="tabs"></div>
    </div>
    <div class="panel content" id="content"></div>
  </div>
  <div class="toast" id="toast"></div>

  <script>
    const DATA = __DATA__;
    const el = id => document.getElementById(id);
    const esc = v => `${v ?? ''}`.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
    const pct = v => v == null ? '—' : (v * 100).toFixed(0) + '%';

    let runIdx = 0;
    let diffOn = false, starredOnly = false, paperMode = false;

    // ---- selection, persisted per run name -------------------------------
    const LS_KEY = 'probe-viewer:v1:stars';
    let stars = {};
    try { stars = JSON.parse(localStorage.getItem(LS_KEY) || '{}'); } catch (e) { stars = {}; }
    const runStars = () => new Set(stars[run().name] || []);
    function saveStars() {
      try { localStorage.setItem(LS_KEY, JSON.stringify(stars)); } catch (e) {}
    }
    function toggleStar(path) {
      const s = runStars();
      s.has(path) ? s.delete(path) : s.add(path);
      stars[run().name] = [...s];
      saveStars(); render();
    }

    const run = () => DATA.runs[runIdx];

    // ---- word diff (LCS) ---------------------------------------------------
    function tokens(s) { return (s || '').match(/\\s+|[\\p{L}\\p{N}']+|[^\\s\\p{L}\\p{N}]/gu) || []; }
    function diffHtml(a, b) {
      const wa = tokens(a), wb = tokens(b);
      const n = wa.length, m = wb.length;
      // dp[i][j] = LCS length of wa[i:], wb[j:]
      const dp = Array.from({length: n + 1}, () => new Uint16Array(m + 1));
      for (let i = n - 1; i >= 0; i--)
        for (let j = m - 1; j >= 0; j--)
          dp[i][j] = wa[i] === wb[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
      let html = '', i = 0, j = 0;
      const del = [], ins = [];
      const flush = () => {
        if (del.length) html += `<span class="diff-del">${esc(del.join(''))}</span>`, del.length = 0;
        if (ins.length) html += `<span class="diff-ins">${esc(ins.join(''))}</span>`, ins.length = 0;
      };
      while (i < n && j < m) {
        if (wa[i] === wb[j]) { flush(); html += esc(wa[i]); i++; j++; }
        else if (dp[i + 1][j] >= dp[i][j + 1]) del.push(wa[i++]);
        else ins.push(wb[j++]);
      }
      while (i < n) del.push(wa[i++]);
      while (j < m) ins.push(wb[j++]);
      flush();
      return html;
    }

    // ---- rendering ----------------------------------------------------------
    function passColor(p) {
      if (p == null) return '#8a8177';
      // 0 = hard (red) -> 0.5 (amber) -> 1 = solved (green)
      const hue = Math.round(p * 115);            // 0=red .. 115=green
      return `hsl(${hue}, 55%, 38%)`;
    }

    function cellHtml(img, rIdx, rounds) {
      const r = rounds[rIdx];
      const c = img.cells[String(r)];
      if (!c) return '<span class="empty-cell">—</span>';
      const agree = c.gold != null && c.gold === c.challenger;
      let head = `<span class="badge ${agree ? 'badge-good' : 'badge-bad'}" title="gold ${esc(c.gold)} / challenger ${esc(c.challenger)}">${esc(c.gold ?? '?')}</span>
        <span class="pass-chip" style="background:${passColor(c.pass_rate)}" title="solver pass rate">pass ${pct(c.pass_rate)}</span>
        <span class="chip" title="uncertainty">u ${c.uncertainty == null ? '—' : c.uncertainty.toFixed(2)}</span>`;
      if (c.n_no_format) head += `<span class="badge badge-bad">no_fmt ×${c.n_no_format}</span>`;
      let body;
      if (diffOn && rIdx > 0) {
        // diff against the latest earlier round that has this image
        let prev = null;
        for (let k = rIdx - 1; k >= 0; k--) {
          const pc = img.cells[String(rounds[k])];
          if (pc && pc.mcq_text) { prev = pc.mcq_text; break; }
        }
        body = prev && prev !== c.mcq_text
          ? diffHtml(prev, c.mcq_text)
          : esc(c.mcq_text ?? '');
      } else {
        body = esc(c.mcq_text ?? '');
      }
      return `<div class="cell-head">${head}</div><div class="mcq-text">${body}</div>`;
    }

    function sparkline(img, rounds) {
      const cols = rounds.map(r => {
        const c = img.cells[String(r)];
        const h = c && c.pass_rate != null ? Math.max(2, Math.round(c.pass_rate * 22)) : 2;
        const col = c ? passColor(c.pass_rate) : '#ddd2c2';
        return `<div class="spark-col"><div class="sb" style="height:${h}px;background:${col}"></div><div class="sl">${r}</div></div>`;
      }).join('');
      return `<div class="spark">${cols}</div>`;
    }

    function passStats(img, rounds) {
      const ps = rounds.map(r => img.cells[String(r)]?.pass_rate).filter(p => p != null);
      if (!ps.length) return {var: 0, delta: 0, last: -1};
      const mean = ps.reduce((a, b) => a + b, 0) / ps.length;
      const variance = ps.reduce((a, b) => a + (b - mean) ** 2, 0) / ps.length;
      return {var: variance, delta: ps[ps.length - 1] - ps[0], last: ps[ps.length - 1]};
    }

    function orderedImages() {
      const rn = run();
      const q = el('searchBox').value.trim().toLowerCase();
      const s = runStars();
      let imgs = rn.images.filter(img => {
        if (starredOnly && !s.has(img.image_path)) return false;
        if (q) {
          const hay = img.image_path.toLowerCase() + ' ' +
            Object.values(img.cells).map(c => (c.mcq_text || '').toLowerCase()).join(' ');
          if (!hay.includes(q)) return false;
        }
        return true;
      });
      const sort = el('sortSel').value;
      const key = {var: 'var', delta: 'delta', last: 'last'}[sort];
      if (key) {
        const cache = new Map(imgs.map(img => [img.image_path, passStats(img, rn.rounds)[key]]));
        imgs = [...imgs].sort((a, b) => cache.get(b.image_path) - cache.get(a.image_path));
      }
      return imgs;
    }

    function render() {
      const rn = run();
      const imgs = orderedImages();
      const s = runStars();
      el('starN').textContent = s.size;
      el('diffBtn').classList.toggle('on', diffOn);
      el('starBtn').classList.toggle('on', starredOnly);
      el('paperBtn').classList.toggle('on', paperMode);
      document.body.classList.toggle('paper', paperMode);

      const head = `<tr><th class="col-img">image (${imgs.length}/${rn.images.length})</th>` +
        rn.rounds.map(r => `<th class="round-col">round ${r}</th>`).join('') + '</tr>';
      const body = imgs.map(img => {
        const dim = paperMode && !s.has(img.image_path) ? ' style="display:none"' : '';
        const tds = rn.rounds.map((_, rIdx) =>
          `<td class="round-col">${cellHtml(img, rIdx, rn.rounds)}</td>`).join('');
        return `<tr${dim}>
          <td class="col-img">
            <span class="star${s.has(img.image_path) ? ' on' : ''}" data-path="${esc(img.image_path)}"
              title="star for paper shortlist">${s.has(img.image_path) ? '★' : '☆'}</span>
            <div class="imgbox">${img.image ? `<img class="thumb" src="${img.image.data_url}">` : '<span class="chip">image missing</span>'}</div>
            <div class="imgpath">${esc(img.image_path)}</div>
            ${sparkline(img, rn.rounds)}
          </td>${tds}</tr>`;
      }).join('');
      el('content').innerHTML = `<table class="grid"><thead>${head}</thead><tbody>${body}</tbody></table>`;
      for (const node of el('content').querySelectorAll('.star'))
        node.addEventListener('click', () => toggleStar(node.dataset.path));
    }

    function toast(msg) {
      const t = el('toast');
      t.textContent = msg; t.style.opacity = 1;
      setTimeout(() => t.style.opacity = 0, 1600);
    }

    function boot() {
      const shortName = n => n.replace(/^rzero(-v2)?-/, '').replace(/-pyvisionpool$/, '');
      el('tabs').innerHTML = DATA.runs.map((r, i) =>
        `<div class="tab${i === runIdx ? ' active' : ''}" data-i="${i}" title="${esc(r.ckpt_root)}">${esc(shortName(r.name))}</div>`).join('');
      for (const node of el('tabs').querySelectorAll('.tab'))
        node.addEventListener('click', () => {
          runIdx = Number(node.dataset.i);
          for (const t of el('tabs').querySelectorAll('.tab'))
            t.classList.toggle('active', Number(t.dataset.i) === runIdx);
          render();
        });
      el('diffBtn').addEventListener('click', () => { diffOn = !diffOn; render(); });
      el('starBtn').addEventListener('click', () => { starredOnly = !starredOnly; render(); });
      el('paperBtn').addEventListener('click', () => {
        paperMode = !paperMode;
        if (paperMode) starredOnly = true;
        render();
      });
      el('sortSel').addEventListener('input', render);
      el('searchBox').addEventListener('input', render);
      el('copyBtn').addEventListener('click', async () => {
        const out = [...runStars()].map(p => ({run: run().name, image_path: p}));
        try {
          await navigator.clipboard.writeText(JSON.stringify(out, null, 2));
          toast(`copied ${out.length} starred image path(s)`);
        } catch (e) { toast('clipboard unavailable (needs http:// or permission)'); }
      });
      if (DATA.runs.length <= 1) el('tabs').style.display = 'none';
      render();
    }
    boot();
  </script>
</body>
</html>
""".replace("__BASE_CSS__", BASE_CSS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ckpt_roots", nargs="+", help="Run ckpt_root(s) containing data/probe/round_*.jsonl")
    parser.add_argument("--image-max-edge", type=int, default=PROBE_IMAGE_MAX_EDGE,
                        help=f"Embedded image thumbnail size (default: {PROBE_IMAGE_MAX_EDGE}; "
                             f"{DEFAULT_IMAGE_MAX_EDGE} is the other viewers' default)")
    parser.add_argument("--out", default=None,
                        help="Output HTML path (default: <first ckpt_root>/data/probe_viewer.html)")
    parser.add_argument("--serve", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--port", type=int, default=9903)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = build_probe_payload(args.ckpt_roots, image_max_edge=args.image_max_edge)
    out = Path(args.out) if args.out else Path(args.ckpt_roots[0]) / "data" / "probe_viewer.html"
    write_viewer(out, "probe viewer", payload, HTML_TEMPLATE)
    print(f"html: {out}")
    for rn in payload["runs"]:
        print(f"{rn['name']}: {len(rn['images'])} probe images × {len(rn['rounds'])} rounds")
    if args.serve:
        serve_file(out, args.port)


if __name__ == "__main__":
    main()
