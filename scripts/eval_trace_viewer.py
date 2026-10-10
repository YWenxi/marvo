#!/usr/bin/env python3
"""Viewer for R-Zero eval traces (solver_trace_pyvision.jsonl + responses + metrics).

Serves a single-page app; trace lines (multi-MB, base64 images) are read on
demand via a lazily-built byte-offset index, so startup is instant.

Usage:
    python scripts/eval_trace_viewer.py \
        --data-dir checkpoints/rzero-v2-qwen2_5_7b-sft-pyvision-strict-acc-margin-3r-bigpool-v2/data \
        --port 8791
"""

import argparse
import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

QID_RE = re.compile(rb'"question_id"\s*:\s*("(?:[^"\\]|\\.)*"|\d+)')

PAGE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Eval trace viewer</title>
<style>
:root{--bg:#f6f7f9;--panel:#fff;--ink:#1c2330;--muted:#68758a;--line:#dde3ec;
--ok:#178a4c;--bad:#c8392f;--accent:#2b5fd9;--chip:#eef2f8;}
@media(prefers-color-scheme:dark){:root{--bg:#14181f;--panel:#1d232e;--ink:#e6eaf2;
--muted:#8b97ab;--line:#2c3542;--ok:#3fb97a;--bad:#e5685c;--accent:#6f97f0;--chip:#28303d;}}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--ink)}
header{display:flex;gap:10px;align-items:center;flex-wrap:wrap;padding:10px 16px;background:var(--panel);
border-bottom:1px solid var(--line);position:sticky;top:0;z-index:5}
select,input{font:inherit;background:var(--chip);color:var(--ink);border:1px solid var(--line);border-radius:6px;padding:5px 8px}
.chip{background:var(--chip);border-radius:6px;padding:4px 9px;font-size:12.5px;color:var(--muted)}
.chip b{color:var(--ink)}
main{display:grid;grid-template-columns:330px 1fr;gap:0;height:calc(100vh - 53px)}
#list{overflow-y:auto;border-right:1px solid var(--line);background:var(--panel)}
.row{padding:8px 12px;border-bottom:1px solid var(--line);cursor:pointer}
.row:hover{background:var(--chip)}.row.sel{background:var(--chip);box-shadow:inset 3px 0 var(--accent)}
.row .qid{font-weight:600}.row .cat{font-size:12px;color:var(--muted)}
.badge{display:inline-block;min-width:20px;text-align:center;border-radius:4px;font-size:11px;padding:1px 4px;margin-left:4px}
.badge.ok{background:color-mix(in srgb,var(--ok) 18%,transparent);color:var(--ok)}
.badge.bad{background:color-mix(in srgb,var(--bad) 18%,transparent);color:var(--bad)}
#detail{overflow-y:auto;padding:16px 22px}
.meta{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px}
.mcq{white-space:pre-wrap;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px 14px;margin-bottom:14px}
.turn{background:var(--panel);border:1px solid var(--line);border-radius:8px;margin-bottom:12px;overflow:hidden}
.turn .role{padding:6px 12px;font-weight:600;font-size:12.5px;border-bottom:1px solid var(--line)}
.turn .role.user{color:var(--accent)}.turn .role.assistant{color:var(--ok)}
.turn .body{padding:10px 12px}
.txt{white-space:pre-wrap;word-break:break-word;margin:6px 0}
.txt.clue{color:var(--muted);font-size:12.5px}
img.fig{max-width:min(680px,100%);border:1px solid var(--line);border-radius:6px;display:block;margin:8px 0;cursor:zoom-in}
.nav{display:flex;gap:8px;align-items:center;margin-bottom:12px;position:sticky;top:0}
button{font:inherit;padding:5px 12px;border-radius:6px;border:1px solid var(--line);background:var(--chip);color:var(--ink);cursor:pointer}
button:hover{border-color:var(--accent)}
.empty{color:var(--muted);padding:30px;text-align:center}
h3{margin:18px 0 6px}
table{border-collapse:collapse}td,th{border:1px solid var(--line);padding:3px 10px;font-size:12.5px}
</style></head><body>
<header>
  <b>Trace viewer</b>
  <select id="dirSel"></select>
  <select id="filterSel">
    <option value="all">all</option>
    <option value="tool_wrong">tool wrong</option>
    <option value="direct_wrong">direct wrong</option>
    <option value="disagree">tool/direct disagree</option>
    <option value="no_format">no_format</option>
  </select>
  <select id="catSel"><option value="all">all categories</option></select>
  <input id="jump" placeholder="jump to question_id" size="16">
  <span id="agg"></span>
</header>
<main>
  <div id="list"></div>
  <div id="detail"><div class="empty">select a question</div></div>
</main>
<script>
let dirs=[], questions=[], cur=-1, curDir=null;
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));

async function boot(){
  dirs=await (await fetch('/api/index')).json();
  const sel=$('dirSel');
  sel.innerHTML=dirs.map((d,i)=>`<option value="${i}">${esc(d.rel)} · n=${d.n}</option>`).join('');
  const saved=localStorage.getItem('tv.dir');
  sel.value=saved??0;
  sel.onchange=()=>{localStorage.setItem('tv.dir',sel.value);loadDir();};
  $('filterSel').onchange=renderList; $('catSel').onchange=renderList;
  $('jump').onkeydown=e=>{if(e.key==='Enter'){const q=questions.findIndex(x=>String(x.question_id)===$('jump').value.trim());if(q>=0)select(q);}};
  loadDir();
}

async function loadDir(){
  curDir=dirs[+($('dirSel').value||0)];
  questions=await (await fetch('/api/questions?dir='+encodeURIComponent(curDir.rel))).json();
  const a=curDir.aggregate?.overall||{};
  $('agg').innerHTML=['acc_tool_at_n','acc_direct_at_n','acc_margin_at_n'].filter(k=>k in a)
    .map(k=>`<span class="chip">${k.replace('_at_n','')}: <b>${(a[k]*100).toFixed(1)}%</b></span>`).join('');
  const cats=[...new Set(questions.map(q=>q.category).filter(Boolean))].sort();
  $('catSel').innerHTML='<option value="all">all categories</option>'+cats.map(c=>`<option>${esc(c)}</option>`).join('');
  cur=-1; renderList(); $('detail').innerHTML='<div class="empty">select a question</div>';
}

function pass(q){const f=$('filterSel').value,c=$('catSel').value;
  if(c!=='all'&&q.category!==c)return false;
  const t=q.acc_tool>0.5,d=q.acc_direct>0.5;
  if(f==='tool_wrong')return !t;
  if(f==='direct_wrong')return !d;
  if(f==='disagree')return t!==d;
  if(f==='no_format')return (q.n_no_format_tool>0||q.n_no_format_direct>0);
  return true;}

function badge(label,ok){return `<span class="badge ${ok?'ok':'bad'}" title="${label}">${label[0]}${ok?'✓':'✗'}</span>`;}

function renderList(){
  $('list').innerHTML=questions.map((q,i)=>pass(q)?
    `<div class="row ${i===cur?'sel':''}" data-i="${i}">
      <span class="qid">#${esc(q.question_id)}</span>${badge('tool',q.acc_tool>0.5)}${badge('direct',q.acc_direct>0.5)}
      <div class="cat">${esc(q.category||'')} · tool→${esc(q.pred_tool||'—')} · direct→${esc(q.pred_direct||'—')} · gold ${esc(q.gold_label)}</div>
    </div>`:'').join('');
  $('list').querySelectorAll('.row').forEach(r=>r.onclick=()=>select(+r.dataset.i));
  if(cur>=0){const el=$('list').querySelector('.row.sel');el&&el.scrollIntoView({block:'nearest'});}
}

async function select(i){
  cur=i; renderList();
  const q=questions[i];
  const d=$('detail');
  d.innerHTML=`<div class="nav"><button onclick="step(-1)">← prev</button><button onclick="step(1)">next →</button>
    <span class="chip">question ${i+1}/${questions.length}</span></div><div class="empty">loading trace…</div>`;
  let tr=null;
  try{tr=await (await fetch(`/api/trace?dir=${encodeURIComponent(curDir.rel)}&qid=${encodeURIComponent(q.question_id)}`)).json();}catch(e){}
  const m=q;
  let h=`<div class="meta">
    <span class="chip">gold <b>${esc(m.gold_label)}</b></span>
    <span class="chip">tool pred <b>${esc(m.pred_tool)}</b> ${m.acc_tool>0.5?'✓':'✗'}</span>
    <span class="chip">direct pred <b>${esc(m.pred_direct)}</b> ${m.acc_direct>0.5?'✓':'✗'}</span>
    <span class="chip">status ${esc(m.status||'?')} · ${m.num_turns??'?'} turns</span>
    ${m.n_no_format_tool?`<span class="chip">no_format tool ×${m.n_no_format_tool}</span>`:''}
    ${m.n_no_format_direct?`<span class="chip">no_format direct ×${m.n_no_format_direct}</span>`:''}
  </div><div class="mcq">${esc(m.mcq_text||'')}</div>`;
  if(tr&&tr.trace){
    h+='<h3>pyvision trace</h3>';
    tr.trace.forEach((t,ti)=>{
      h+=`<div class="turn"><div class="role ${t.role}">${ti}. ${esc(t.role)}</div><div class="body">`;
      const parts=Array.isArray(t.content)?t.content:[{type:'text',text:t.content}];
      for(const p of parts){
        if(p.type==='text'){
          const tx=p.text||'';
          if(/^<image_clue_\d+>$|^<\/image_clue_\d+>$/.test(tx.trim())) h+=`<div class="txt clue">${esc(tx.trim())}</div>`;
          else h+=`<div class="txt">${esc(tx)}</div>`;
        }else if(p.type==='image_url'){
          h+=`<img class="fig" loading="lazy" src="${p.image_url.url}" onclick="window.open(this.src)">`;
        }else h+=`<div class="txt clue">[${esc(p.type)}]</div>`;
      }
      h+='</div></div>';
    });
  }else h+='<div class="empty">no pyvision trace for this question</div>';
  d.innerHTML=h;
}
function step(dn){
  if(cur<0)return;
  for(let i=cur+dn;i>=0&&i<questions.length;i+=dn){if(pass(questions[i])){select(i);return;}}
}
document.onkeydown=e=>{
  if(e.target.tagName==='INPUT'||e.target.tagName==='SELECT')return;
  if(e.key==='ArrowDown'||e.key==='j'||e.key==='ArrowRight'){step(1);e.preventDefault();}
  if(e.key==='ArrowUp'||e.key==='k'||e.key==='ArrowLeft'){step(-1);e.preventDefault();}
};
boot();
</script></body></html>"""


class State:
    def __init__(self, data_dir):
        self.data_dir = os.path.abspath(data_dir)
        self.dirs = {}          # rel -> {"abs":..., "aggregate":..., "n":...}
        self.questions = {}     # rel -> joined list
        self.offsets = {}       # rel -> {qid: byte offset}
        self.lock = threading.Lock()
        self._scan()

    def _scan(self):
        for root, _dirs, files in os.walk(self.data_dir):
            if "solver_trace_pyvision.jsonl" not in files:
                continue
            rel = os.path.relpath(root, self.data_dir)
            agg = None
            if "aggregate_metrics.json" in files:
                with open(os.path.join(root, "aggregate_metrics.json")) as f:
                    agg = json.load(f)
            n = 0
            if "per_question_metrics.jsonl" in files:
                with open(os.path.join(root, "per_question_metrics.jsonl")) as f:
                    n = sum(1 for _ in f)
            self.dirs[rel] = {"abs": root, "aggregate": agg, "n": n}

    def load_questions(self, rel):
        with self.lock:
            if rel in self.questions:
                return self.questions[rel]
            root = self.dirs[rel]["abs"]
            rows = {}
            path = os.path.join(root, "per_question_metrics.jsonl")
            if os.path.exists(path):
                with open(path) as f:
                    for line in f:
                        d = json.loads(line)
                        qid = str(d.get("question_id"))
                        rows[qid] = {
                            "question_id": d.get("question_id"),
                            "category": d.get("category"),
                            "gold_label": d.get("gold_label"),
                            "acc_tool": d.get("acc_tool_at_n", 0.0),
                            "acc_direct": d.get("acc_direct_at_n", 0.0),
                            "n_no_format_tool": d.get("n_no_format_tool", 0),
                            "n_no_format_direct": d.get("n_no_format_direct", 0),
                        }
            for fname, mode in (("solver_responses_pyvision.jsonl", "tool"),
                                ("solver_responses_direct.jsonl", "direct")):
                path = os.path.join(root, fname)
                if not os.path.exists(path):
                    continue
                with open(path) as f:
                    for line in f:
                        d = json.loads(line)
                        qid = str(d.get("question_id"))
                        r = rows.setdefault(qid, {"question_id": d.get("question_id")})
                        r.setdefault("category", d.get("category"))
                        if mode == "tool":
                            r["pred_tool"] = d.get("pred_ans")
                            r["status"] = d.get("status")
                            r["num_turns"] = d.get("num_turns")
                            r["mcq_text"] = d.get("mcq_text")
                        else:
                            r["pred_direct"] = d.get("pred_ans")
            out = sorted(rows.values(), key=lambda r: str(r.get("question_id")))
            self.questions[rel] = out
            return out

    def get_trace(self, rel, qid):
        with self.lock:
            if rel not in self.offsets:
                offs = {}
                path = os.path.join(self.dirs[rel]["abs"], "solver_trace_pyvision.jsonl")
                with open(path, "rb") as f:
                    while True:
                        pos = f.tell()
                        line = f.readline()
                        if not line:
                            break
                        m = QID_RE.search(line[:200])
                        if m:
                            tok = m.group(1)
                            key = json.loads(tok) if tok.startswith(b'"') else tok.decode()
                            offs[str(key)] = pos
                self.offsets[rel] = offs
            offs = self.offsets[rel]
        pos = offs.get(str(qid))
        if pos is None:
            return None
        path = os.path.join(self.dirs[rel]["abs"], "solver_trace_pyvision.jsonl")
        with open(path, "rb") as f:
            f.seek(pos)
            return json.loads(f.readline())


class Handler(BaseHTTPRequestHandler):
    state = None

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)) or body is None:
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == "/":
                self._send(200, PAGE, "text/html; charset=utf-8")
            elif u.path == "/api/index":
                out = [{"rel": rel, "aggregate": v["aggregate"], "n": v["n"]}
                       for rel, v in sorted(self.state.dirs.items())]
                self._send(200, out)
            elif u.path == "/api/questions":
                rel = q["dir"][0]
                self._send(200, self.state.load_questions(rel))
            elif u.path == "/api/trace":
                rel, qid = q["dir"][0], q["qid"][0]
                tr = self.state.get_trace(rel, qid)
                if tr is None:
                    self._send(404, {"error": "trace not found"})
                else:
                    self._send(200, tr)
            else:
                self._send(404, {"error": "not found"})
        except Exception as e:
            self._send(500, {"error": str(e)})

    def log_message(self, fmt, *args):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="checkpoints/rzero-v2-qwen2_5_7b-sft-pyvision-strict-acc-margin-3r-bigpool-v2/data")
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    state = State(args.data_dir)
    Handler.state = state
    print(f"indexed {len(state.dirs)} eval dirs under {state.data_dir}")
    for rel in sorted(state.dirs):
        print(f"  {rel}  n={state.dirs[rel]['n']}")
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"serving on http://{args.host}:{args.port}")
    if args.host == "127.0.0.1":
        print(f"remote? tunnel with: ssh -L {args.port}:127.0.0.1:{args.port} <this-host>")
    srv.serve_forever()


if __name__ == "__main__":
    main()
