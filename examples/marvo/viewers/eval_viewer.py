"""Eval viewer: browse per-question eval results across rounds.

Consumes ``<ckpt_root>/data/eval/<benchmark>/round_*/`` (per-question metrics,
solver responses in tool/code/direct modes, aggregate metrics) plus the benchmark's
questions jsonl (located via the run's resolved-config snapshot), and writes a
single self-contained HTML file for side-by-side round comparison.

Usage:
    python3 -m examples.marvo.viewers.eval_viewer <ckpt_root> \
        [--benchmark vstar] [--round 0 --round 1] [--no-serve] [--port 9901]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from examples.marvo.viewers.common import (
    BASE_CSS,
    DEFAULT_IMAGE_MAX_EDGE,
    find_benchmark,
    load_resolved_config,
    read_jsonl,
    serve_file,
    thumb_from_data_url,
    thumb_from_file,
    write_viewer,
)

_MODES = ("tool", "direct", "code")
# Tool-loop modes: have traces and paired metrics vs direct. The paired metrics
# files keep their historical tool/direct column names — for the code pair
# (suffix "_code") the "tool" columns actually describe the code mode.
_TOOL_LIKE = ("tool", "code")
_METRIC_SUFFIX = {"tool": "", "direct": "", "code": "_code"}
_METRIC_COLUMN = {"tool": "tool", "direct": "direct", "code": "tool"}


def discover_rounds(eval_dir: Path) -> list[int]:
    rounds = []
    for child in sorted(eval_dir.glob("round_*")):
        if child.is_dir() and child.name[6:].isdigit():
            rounds.append(int(child.name[6:]))
    return rounds


def _trace_parts(messages: list[dict], image_max_edge: int) -> list[dict[str, Any]]:
    """Flatten a tool-mode message trace into renderable parts (text + thumbs)."""
    parts: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            parts.append({"role": msg.get("role"), "text": content, "images": []})
            continue
        texts: list[str] = []
        images: list[dict[str, Any]] = []
        for part in content or []:
            if part.get("type") == "text":
                texts.append(part.get("text") or "")
            elif part.get("type") == "image_url":
                url = (part.get("image_url") or {}).get("url")
                thumb = thumb_from_data_url(url, image_max_edge) if url else None
                if thumb:
                    images.append(thumb)
        parts.append({"role": msg.get("role"), "text": "\n".join(t for t in texts if t), "images": images})
    return parts


def _load_round(eval_dir: Path, round_idx: int, image_max_edge: int) -> dict[str, Any]:
    round_dir = eval_dir / f"round_{round_idx}"
    per_question = {
        suffix: {r["question_id"]: r for r in read_jsonl(round_dir / f"per_question_metrics{suffix}.jsonl")}
        for suffix in ("", "_code")
    }
    responses: dict[str, dict[str, list[dict]]] = {}
    for mode in _MODES:
        for rec in read_jsonl(round_dir / f"solver_responses_{mode}.jsonl"):
            responses.setdefault(rec["question_id"], {}).setdefault(mode, []).append(rec)
    # Full tool-loop traces (written when eval.save_trace is on), keyed per mode.
    traces: dict[tuple[str, str, int], list[dict]] = {}
    for mode in _TOOL_LIKE:
        for rec in read_jsonl(round_dir / f"solver_trace_{mode}.jsonl"):
            key = (mode, rec["question_id"], rec.get("sample_idx", 0))
            traces[key] = _trace_parts(rec.get("trace") or [], image_max_edge)
    aggregates: dict[str, dict] = {}
    for suffix in ("", "_code"):
        agg_path = round_dir / f"aggregate_metrics{suffix}.json"
        if agg_path.exists():
            aggregates[suffix] = json.loads(agg_path.read_text())
    return {"per_question": per_question, "responses": responses, "traces": traces, "aggregates": aggregates}


def build_eval_payload(
    ckpt_root: str | Path,
    benchmark: str | None = None,
    rounds: list[int] | None = None,
    image_max_edge: int = DEFAULT_IMAGE_MAX_EDGE,
) -> dict[str, Any]:
    ckpt_root = Path(ckpt_root)
    cfg = load_resolved_config(ckpt_root)
    bench = find_benchmark(cfg, benchmark)
    if bench is None:
        raise SystemExit(
            "No benchmark found in the resolved-config snapshot "
            f"({ckpt_root}/snapshots/latest/resolved_config.json); pass --questions/--image-root."
        )
    name = bench["name"]
    eval_dir = ckpt_root / "data" / "eval" / name
    if rounds is None:
        rounds = discover_rounds(eval_dir)
    if not rounds:
        raise SystemExit(f"No round_* dirs under {eval_dir}")

    questions = {str(q["question_id"]): q for q in read_jsonl(bench["questions"])}
    image_root = Path(bench["image_root"])
    round_data = {r: _load_round(eval_dir, r, image_max_edge) for r in rounds}
    modes_present = [
        m for m in _MODES
        if any(m in resp for rd in round_data.values() for resp in rd["responses"].values())
    ]

    # Cross-round summary CSV (written by the orchestrator after each round).
    summary_csv = eval_dir.parent / f"summary_{name}.csv"
    summary_rows: list[dict[str, str]] = []
    if summary_csv.exists():
        summary_rows = list(csv.DictReader(summary_csv.open()))

    out_questions: list[dict[str, Any]] = []
    for qid, q in questions.items():
        entry: dict[str, Any] = {
            "qid": qid,
            "category": q.get("category"),
            "text": q.get("text"),
            "gold": q.get("label"),
            "image": thumb_from_file(image_root / q["image"], image_max_edge) if q.get("image") else None,
            "rounds": {},
        }
        for r in rounds:
            rd = round_data[r]
            metrics = rd["per_question"][""].get(qid)
            resp = rd["responses"].get(qid, {})
            modes: dict[str, Any] = {}
            for mode in _MODES:
                samples = sorted(resp.get(mode, []), key=lambda s: s.get("sample_idx", 0))
                mode_metrics = rd["per_question"][_METRIC_SUFFIX[mode]].get(qid)
                col = _METRIC_COLUMN[mode]
                if not samples and mode_metrics is None:
                    continue
                modes[mode] = {
                    "samples": [
                        {
                            "pred": s.get("pred_ans"),
                            "status": s.get("status"),
                            "num_turns": s.get("num_turns"),
                            "trace": rd["traces"].get((mode, qid, s.get("sample_idx", 0))),
                        }
                        for s in samples
                    ],
                    "acc": mode_metrics.get(f"acc_{col}_at_n") if mode_metrics else None,
                    "p_hat": mode_metrics.get(f"p_hat_{col}") if mode_metrics else None,
                    "n_no_format": mode_metrics.get(f"n_no_format_{col}") if mode_metrics else None,
                }
            if modes:
                entry["rounds"][str(r)] = {
                    "modes": modes,
                    "acc_margin": metrics.get("acc_margin_at_n") if metrics else None,
                }
        out_questions.append(entry)

    return {
        "kind": "eval",
        "ckpt_root": str(ckpt_root),
        "benchmark": name,
        "rounds": rounds,
        "modes": modes_present,
        "aggregates": {str(r): round_data[r]["aggregates"] for r in rounds},
        "summary_csv": summary_rows,
        "questions": out_questions,
    }


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>__TITLE__</title>
  <style>__BASE_CSS__
    body { overflow: hidden; }
    .app { height: 100vh; display: grid; grid-template-columns: 340px minmax(0, 1fr); gap: 12px; padding: 14px; }
    .sidebar { display: flex; flex-direction: column; overflow: hidden; }
    .sidebar h1 { font-size: 14px; margin: 0; padding: 12px 12px 4px; }
    .sidebar .sub { color: var(--muted); font-size: 11px; padding: 0 12px 8px; }
    .filters { padding: 0 12px 8px; display: grid; gap: 6px; }
    .filters .row { display: flex; gap: 6px; }
    .filters input[type=text] { width: 100%; }
    .q-list { overflow: auto; flex: 1 1 auto; padding: 0 8px 8px; }
    .q-item {
      border: 1px solid var(--line); border-radius: 8px; padding: 6px 9px; margin: 4px 0;
      cursor: pointer; background: rgba(255,255,255,0.6); font-size: 12px;
      display: grid; grid-template-columns: auto 1fr auto; gap: 4px 8px; align-items: center;
    }
    .q-item:hover { background: rgba(255,255,255,0.95); }
    .q-item.active { border-color: var(--accent); background: #fff4ec; }
    .q-item .qid { font-weight: 700; }
    .q-item .cat { color: var(--muted); font-size: 11px; }
    .q-item .flags { grid-column: 1 / -1; display: flex; gap: 4px; flex-wrap: wrap; }
    .main { overflow: auto; padding: 14px; }
    .section { margin-bottom: 18px; }
    .section h2 { font-size: 13px; margin: 0 0 8px; color: var(--accent); }
    .q-head { display: grid; grid-template-columns: auto minmax(0,1fr); gap: 16px; align-items: start; }
    .q-text { white-space: pre-wrap; font-size: 13.5px; line-height: 1.55; }
    .mode-card {
      border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; margin: 8px 0;
      background: rgba(255,255,255,0.55);
    }
    .mode-card h3 { margin: 0 0 6px; font-size: 12.5px; display: flex; gap: 8px; align-items: center; }
    .round-tag { font-weight: 700; color: var(--accent); }
    .delta-pos { color: var(--good); font-weight: 700; }
    .delta-neg { color: var(--bad); font-weight: 700; }
    .empty { padding: 40px; text-align: center; color: var(--muted); }
    .trace { margin-top: 8px; border-left: 3px solid var(--line); padding-left: 10px; }
    .trace-msg { margin: 6px 0; }
    .trace-msg .trole {
      font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em;
      color: var(--accent);
    }
    .trace-msg.trace-user .trole { color: #2f6d9b; }
    .trace-img { max-width: 280px; max-height: 200px; margin: 4px 8px 4px 0; }
    details.trace-sys summary { cursor: pointer; font-size: 11px; color: var(--muted); }
  </style>
</head>
<body>
  <div class="app">
    <div class="panel sidebar">
      <h1 id="title">Eval viewer</h1>
      <div class="sub" id="subtitle"></div>
      <div class="filters">
        <input type="text" id="search" placeholder="search question text / id">
        <div class="row">
          <select id="catFilter"><option value="">all categories</option></select>
          <select id="flagFilter"></select>
        </div>
      </div>
      <div class="q-list" id="qList"></div>
    </div>
    <div class="panel main" id="main"></div>
  </div>

  <script>
    const DATA = __DATA__;
    const el = id => document.getElementById(id);
    const esc = v => `${v ?? ''}`.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
    const pct = v => v == null ? '—' : (v * 100).toFixed(2) + '%';
    const firstRound = DATA.rounds[0], lastRound = DATA.rounds[DATA.rounds.length - 1];
    const MODES = DATA.modes || ['tool', 'direct'];
    const TOOL_LIKE = MODES.filter(m => m !== 'direct');
    const aggAt = (r, suffix) => (DATA.aggregates[String(r)] || {})[suffix] || {};
    const hasCode = DATA.rounds.some(r => (aggAt(r, '_code').overall || {}).num_questions != null);

    function modeAt(q, round, mode) {
      const r = q.rounds[String(round)];
      return r && r.modes ? r.modes[mode] : null;
    }
    function correctAt(q, round, mode) {
      const m = modeAt(q, round, mode);
      return m && m.acc != null ? m.acc >= 0.999 : null;
    }
    function hasNoFormat(q) {
      return DATA.rounds.some(r => MODES.some(m => {
        const mm = modeAt(q, r, m);
        return mm && (mm.n_no_format || 0) > 0;
      }));
    }
    function passes(q) {
      const q_text = el('search').value.trim().toLowerCase();
      if (q_text && !(`${q.qid} ${q.text ?? ''}`.toLowerCase().includes(q_text))) return false;
      const cat = el('catFilter').value;
      if (cat && q.category !== cat) return false;
      const flag = el('flagFilter').value;
      if (!flag) return true;
      if (flag === 'no_format') return hasNoFormat(q);
      const us = flag.indexOf('_');
      const kind = flag.slice(0, us), mode = flag.slice(us + 1);
      switch (kind) {
        case 'flip': return correctAt(q, firstRound, mode) !== correctAt(q, lastRound, mode);
        case 'gain': return correctAt(q, firstRound, mode) === false && correctAt(q, lastRound, mode) === true;
        case 'loss': return correctAt(q, firstRound, mode) === true && correctAt(q, lastRound, mode) === false;
        case 'wrong': return correctAt(q, lastRound, mode) === false;
      }
      return true;
    }
    function badge(ok) {
      if (ok == null) return '<span class="badge badge-neutral">n/a</span>';
      return ok ? '<span class="badge badge-good">✓</span>' : '<span class="badge badge-bad">✗</span>';
    }

    let selected = null;
    function renderList() {
      const shown = DATA.questions.filter(passes);
      el('qList').innerHTML = shown.map(q => {
        const flags = DATA.rounds.length > 1
          ? MODES.map(m => {
              const a = correctAt(q, firstRound, m), b = correctAt(q, lastRound, m);
              if (a === b || a == null || b == null) return '';
              const cls = b ? 'badge-good' : 'badge-bad';
              return `<span class="badge ${cls}">${m[0].toUpperCase()} ${a ? '✓→✗' : '✗→✓'}</span>`;
            }).join('')
          : '';
        return `<div class="q-item${selected === q.qid ? ' active' : ''}" data-qid="${esc(q.qid)}">
          <span class="qid">#${esc(q.qid)}</span>
          <span class="cat">${esc(q.category ?? '')}</span>
          <span>${MODES.map(m => badge(correctAt(q, lastRound, m))).join('')}</span>
          ${flags ? `<span class="flags">${flags}</span>` : ''}
        </div>`;
      }).join('') || '<div class="empty">no questions match</div>';
      for (const node of el('qList').querySelectorAll('.q-item')) {
        node.addEventListener('click', () => { selected = node.dataset.qid; renderList(); renderMain(); });
      }
    }

    function renderAggTable(suffix, toolName) {
      const keys = [[`acc_${toolName}_at_n`, 'acc_tool_at_n'], ['acc_direct_at_n', 'acc_direct_at_n'],
                    ['acc_margin_at_n', 'acc_margin_at_n'],
                    [`uncertainty_${toolName}_at_n`, 'uncertainty_tool_at_n'],
                    ['uncertainty_direct_at_n', 'uncertainty_direct_at_n'],
                    ['uncertainty_margin_at_n', 'uncertainty_margin_at_n']];
      const multi = DATA.rounds.length > 1;
      let html = '<table class="stats"><tr><th>metric</th>'
        + DATA.rounds.map(r => `<th>round ${r}</th>`).join('')
        + (multi ? '<th>Δ (last−first)</th>' : '') + '</tr>';
      for (const [label, k] of keys) {
        const vals = DATA.rounds.map(r => (aggAt(r, suffix).overall || {})[k]);
        const d = multi && vals[0] != null && vals[vals.length-1] != null
          ? vals[vals.length-1] - vals[0] : null;
        html += `<tr><td>${label}</td>` + vals.map(v => `<td>${pct(v)}</td>`).join('')
          + (multi ? `<td class="${d > 0 ? 'delta-pos' : d < 0 ? 'delta-neg' : ''}">${d == null ? '—' : (d*100).toFixed(2) + 'pp'}</td>` : '')
          + '</tr>';
      }
      html += `<tr><td>num_questions</td>`
        + DATA.rounds.map(r => `<td>${(aggAt(r, suffix).overall || {}).num_questions ?? '—'}</td>`).join('')
        + (multi ? '<td></td>' : '') + '</tr></table>';
      return html;
    }

    function renderAgg() {
      return renderAggTable('', 'tool')
        + (hasCode ? `<h2 style="margin-top:10px">aggregate — code tool (vs direct)</h2>` + renderAggTable('_code', 'code') : '');
    }

    function renderCats() {
      const cats = {}, catsCode = {};
      for (const r of DATA.rounds) {
        for (const [c, s] of Object.entries(aggAt(r, '').by_category || {})) {
          (cats[c] = cats[c] || {})[r] = s;
        }
        for (const [c, s] of Object.entries(aggAt(r, '_code').by_category || {})) {
          (catsCode[c] = catsCode[c] || {})[r] = s;
        }
      }
      if (!Object.keys(cats).length) return '';
      const multi = DATA.rounds.length > 1;
      let html = '<table class="stats"><tr><th>category</th>'
        + DATA.rounds.map(r =>
            `<th>r${r} tool</th>` + (hasCode ? `<th>r${r} code</th>` : '')
            + `<th>r${r} direct</th><th>r${r} margin</th>`).join('')
        + (multi ? '<th>Δ margin</th>' : '') + '<th>n</th></tr>';
      for (const [c, byRound] of Object.entries(cats)) {
        const byRoundCode = catsCode[c] || {};
        const first = byRound[firstRound] || {}, last = byRound[lastRound] || {};
        const d = multi && first.acc_margin_at_n != null && last.acc_margin_at_n != null
          ? last.acc_margin_at_n - first.acc_margin_at_n : null;
        html += `<tr><td>${esc(c)}</td>`
          + DATA.rounds.map(r => {
              const s = byRound[r] || {}, sc = byRoundCode[r] || {};
              return `<td>${pct(s.acc_tool_at_n)}</td>` + (hasCode ? `<td>${pct(sc.acc_tool_at_n)}</td>` : '')
                + `<td>${pct(s.acc_direct_at_n)}</td><td>${pct(s.acc_margin_at_n)}</td>`;
            }).join('')
          + (multi ? `<td class="${d > 0 ? 'delta-pos' : d < 0 ? 'delta-neg' : ''}">${d == null ? '—' : (d*100).toFixed(2) + 'pp'}</td>` : '')
          + `<td>${last.num_questions ?? first.num_questions ?? '—'}</td></tr>`;
      }
      return html + '</table>';
    }

    function renderTrace(trace) {
      let html = '<div class="trace">';
      for (const t of trace) {
        const body =
          (t.images || []).map(im => `<img class="thumb trace-img" src="${im.data_url}" title="${im.width}×${im.height}">`).join('')
          + (t.text ? `<pre class="resp">${esc(t.text)}</pre>` : '');
        if (t.role === 'system') {
          html += `<details class="trace-sys"><summary>system prompt (${(t.text || '').length} chars)</summary>${body}</details>`;
        } else {
          html += `<div class="trace-msg trace-${esc(t.role)}"><span class="trole">${esc(t.role)}</span>${body}</div>`;
        }
      }
      return html + '</div>';
    }

    function renderDetail(q) {
      let html = `<div class="section q-head">
        <div>${q.image ? `<img class="thumb" style="max-width:340px" src="${q.image.data_url}"><div class="chip" style="margin-top:4px">${q.image.width}×${q.image.height}</div>` : ''}</div>
        <div>
          <div style="margin-bottom:6px">
            <span class="chip">#<b>${esc(q.qid)}</b></span>
            <span class="chip">${esc(q.category ?? '')}</span>
            <span class="chip">gold <b>${esc(q.gold ?? '')}</b></span>
          </div>
          <div class="q-text">${esc(q.text ?? '')}</div>
        </div>
      </div>`;
      for (const r of DATA.rounds) {
        const rd = q.rounds[String(r)];
        if (!rd) continue;
        html += `<div class="section"><h2>round ${r}</h2>`;
        for (const mode of MODES) {
          const m = rd.modes[mode];
          if (!m) continue;
          const ok = m.acc != null ? m.acc >= 0.999 : null;
          html += `<div class="mode-card"><h3>
              <span class="round-tag">${mode}</span> ${badge(ok)}
              <span class="chip">acc <b>${pct(m.acc)}</b></span>
              ${m.n_no_format ? `<span class="badge badge-bad">no_format ×${m.n_no_format}</span>` : ''}
            </h3>`;
          for (const [i, s] of (m.samples || []).entries()) {
            html += `<div class="chip">sample ${i} · status <b>${esc(s.status ?? '')}</b> · turns <b>${s.num_turns ?? '—'}</b></div>`
              + (s.trace ? '<span class="chip">full trace below</span>' : '')
              + `<pre class="resp">${esc(s.pred ?? '(empty)')}</pre>`;
            if (s.trace) html += renderTrace(s.trace);
          }
          html += '</div>';
        }
        html += '</div>';
      }
      return html;
    }

    function renderMain() {
      const q = DATA.questions.find(x => x.qid === selected);
      el('main').innerHTML =
        `<div class="section"><h2>aggregate (all rounds)</h2>${renderAgg()}</div>`
        + `<div class="section"><h2>by category</h2>${renderCats()}</div>`
        + (q ? `<div class="section"><h2>question #${esc(q.qid)}</h2>${renderDetail(q)}</div>`
             : '<div class="empty">select a question on the left</div>');
    }

    function boot() {
      el('title').textContent = `${DATA.benchmark} eval`;
      el('subtitle').textContent =
        `${DATA.questions.length} questions · rounds ${DATA.rounds.join(', ')} · modes ${MODES.join('/')} · ${DATA.ckpt_root.split('/').pop()}`;
      const cats = [...new Set(DATA.questions.map(q => q.category).filter(Boolean))].sort();
      el('catFilter').innerHTML += cats.map(c => `<option>${esc(c)}</option>`).join('');
      const flagOpts = [['', 'all questions']];
      for (const m of [...TOOL_LIKE, 'direct'].filter(m => MODES.includes(m))) {
        flagOpts.push([`flip_${m}`, `flipped ${m} (first→last)`]);
        if (m !== 'direct') {
          flagOpts.push([`gain_${m}`, `${m}: wrong→right`], [`loss_${m}`, `${m}: right→wrong`]);
        }
        flagOpts.push([`wrong_${m}`, `${m} wrong (last round)`]);
      }
      flagOpts.push(['no_format', 'has no_format']);
      el('flagFilter').innerHTML = flagOpts.map(([v, label]) => `<option value="${v}">${esc(label)}</option>`).join('');
      for (const id of ['search', 'catFilter', 'flagFilter']) {
        el(id).addEventListener('input', renderList);
      }
      renderList();
      renderMain();
    }
    boot();
  </script>
</body>
</html>
""".replace("__BASE_CSS__", BASE_CSS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ckpt_root", help="Run ckpt_root containing data/eval/<benchmark>/round_*")
    parser.add_argument("--benchmark", default=None, help="Benchmark name (default: first in resolved config)")
    parser.add_argument("--round", dest="rounds", type=int, action="append", default=None,
                        help="Round to include (repeatable; default: all discovered)")
    parser.add_argument("--image-max-edge", type=int, default=DEFAULT_IMAGE_MAX_EDGE)
    parser.add_argument("--out", default=None, help="Output HTML path (default: <ckpt_root>/data/eval/eval_viewer.html)")
    parser.add_argument("--serve", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--port", type=int, default=9901)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = build_eval_payload(
        args.ckpt_root, benchmark=args.benchmark, rounds=args.rounds, image_max_edge=args.image_max_edge
    )
    out = Path(args.out) if args.out else Path(args.ckpt_root) / "data" / "eval" / f"eval_viewer_{payload['benchmark']}.html"
    write_viewer(out, f"{payload['benchmark']} eval viewer", payload, HTML_TEMPLATE)
    print(f"html: {out}")
    print(f"questions: {len(payload['questions'])} · rounds: {payload['rounds']}")
    if args.serve:
        serve_file(out, args.port)


if __name__ == "__main__":
    main()
