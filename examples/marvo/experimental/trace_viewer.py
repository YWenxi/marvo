#!/usr/bin/env python3
"""Case-by-case viewer for the 10r-eval2 run's saved eval traces.

Datasets (auto-discovered under the run dir):
  * tir_bench    rounds 0-10 — in-run @2 (pass1) + sweep pass2 @2 merged => @4
  * vstar        rounds 0-10 — sweep @4
  * vstar_orig   base / round_8 — re-assembled ORIGINAL PyVision harness (@1)

Run:  python3 trace_viewer.py [--port 8765] [--host 127.0.0.1]
Then: ssh -L 8765:127.0.0.1:8765 <box>  and open http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

RUN = Path("/root/slime-rzero/checkpoints/rzero-v2-qwen3_4b-pyvision-acc-margin-n1-10r-eval2")
QUESTIONS = {
    "tir_bench": ("/root/slime-rzero/datasets/TIR-Bench/eval_questions_24pc.jsonl",
                  "/root/slime-rzero/datasets/TIR-Bench"),
    "vstar": ("/root/slime-rzero/datasets/vstar_bench/test_questions.jsonl",
              "/root/slime-rzero/datasets/vstar_bench"),
}

import sys
sys.path.insert(0, "/root/slime-rzero")
from examples.marvo.pipeline.eval_phase import extract_mc_letter  # noqa: E402


# ---------------------------------------------------------------- data access

def _read_jsonl(path: Path):
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _pass_dirs(bench: str, rnd: str) -> list[tuple[str, Path]]:
    if bench == "tir_bench":
        return [("pass1", RUN / "data" / "eval" / "tir_bench" / f"round_{rnd}"),
                ("pass2", RUN / "data" / "eval_sweep" / "tir_bench_pass2" / f"round_{rnd}")]
    if bench == "vstar":
        return [("sweep", RUN / "data" / "eval_sweep" / "vstar" / f"round_{rnd}")]
    if bench == "vstar_orig":
        tag = "base" if rnd == "0" else f"round_{rnd}"
        return [("orig", RUN / "data" / "eval_sweep" / "vstar_orig_pyvision" / tag)]
    return []


def _rounds(bench: str) -> list[str]:
    if bench == "vstar_orig":
        base = RUN / "data" / "eval_sweep" / "vstar_orig_pyvision"
        out = []
        if (base / "base").is_dir():
            out.append("0")
        if (base / "round_8").is_dir():
            out.append("8")
        return out
    root = RUN / "data" / ("eval/tir_bench" if bench == "tir_bench" else "eval_sweep/vstar")
    if not root.is_dir():
        return []
    return sorted((p.name.split("_")[1] for p in root.glob("round_*")), key=int)


_qmeta_cache: dict[str, dict] = {}


def qmeta(bench: str) -> dict:
    if bench in ("vstar_orig",):
        bench = "vstar"
    if bench not in _qmeta_cache:
        qf, img_root = QUESTIONS[bench]
        meta = {}
        for rec in _read_jsonl(Path(qf)):
            qid = str(rec.get("question_id"))
            meta[qid] = {
                "text": rec.get("text", ""),
                "label": str(rec.get("label", "")).strip().upper(),
                "category": str(rec.get("category", "")),
                "image": rec.get("image", ""),
                "image_root": img_root,
            }
        _qmeta_cache[bench] = meta
    return _qmeta_cache[bench]


def _samples(bench: str, rnd: str) -> dict:
    """qid -> mode -> [ {pass, sample_idx, pred_ans, status, num_turns, correct} ]"""
    out: dict[str, dict[str, list]] = {}
    for pass_tag, d in _pass_dirs(bench, rnd):
        if bench == "vstar_orig":
            for wf in sorted(d.glob("episodes_w*.jsonl")):
                for r in _read_jsonl(wf):
                    qid = r["question_id"]
                    letter = extract_mc_letter(r.get("final_response") or "")
                    ok = letter is not None and letter == r["label"].strip().upper()
                    out.setdefault(qid, {}).setdefault("pyvision", []).append({
                        "pass": pass_tag, "sample_idx": 0,
                        "pred_ans": r.get("final_response", "")[-1500:],
                        "status": r.get("status"), "num_turns": r.get("n_code_turns"),
                        "correct": ok,
                    })
            continue
        for mode in ("pyvision", "direct"):
            for r in _read_jsonl(d / f"solver_responses_{mode}.jsonl"):
                qid = r["question_id"]
                letter = extract_mc_letter(r.get("pred_ans") or "")
                ok = letter is not None and letter == r["label"].strip().upper()
                out.setdefault(qid, {}).setdefault(mode, []).append({
                    "pass": pass_tag, "sample_idx": r.get("sample_idx", 0),
                    "pred_ans": r.get("pred_ans", ""), "status": r.get("status"),
                    "num_turns": r.get("num_turns"), "correct": ok,
                })
    return out


def api_tree():
    tree = []
    for bench in ("tir_bench", "vstar", "vstar_orig"):
        rounds = []
        for rnd in _rounds(bench):
            samples = _samples(bench, rnd)
            p = [s for modes in samples.values() for s in modes.get("pyvision", [])]
            d = [s for modes in samples.values() for s in modes.get("direct", [])]
            rounds.append({
                "round": rnd, "n_questions": len(samples),
                "pyv_acc": round(sum(s["correct"] for s in p) / len(p), 4) if p else None,
                "dir_acc": round(sum(s["correct"] for s in d) / len(d), 4) if d else None,
            })
        tree.append({"name": bench, "rounds": rounds})
    return tree


def api_questions(bench: str, rnd: str):
    meta = qmeta(bench)
    samples = _samples(bench, rnd)
    out = []
    for qid, modes in sorted(samples.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 0):
        p, d = modes.get("pyvision", []), modes.get("direct", [])
        out.append({
            "qid": qid,
            "category": meta.get(qid, {}).get("category", ""),
            "text": meta.get(qid, {}).get("text", "")[:120],
            "pyv": [sum(s["correct"] for s in p), len(p)],
            "dir": [sum(s["correct"] for s in d), len(d)],
        })
    return out


def api_episode(bench: str, rnd: str, qid: str, mode: str, pass_tag: str, sample_idx: int):
    meta = qmeta(bench).get(qid, {})
    ep: dict = {"question": {k: meta.get(k) for k in ("text", "label", "category")}}
    img_rel = meta.get("image")
    if img_rel:
        full = Path(meta["image_root"]) / img_rel
        if full.is_file():
            ep["question"]["image_data_url"] = (
                "data:image/jpeg;base64," + base64.b64encode(full.read_bytes()).decode())
    samples = _samples(bench, rnd).get(qid, {}).get(mode, [])
    ep["response"] = next(
        (s for s in samples if s["pass"] == pass_tag and s["sample_idx"] == sample_idx), None)

    if bench == "vstar_orig":
        for wf in sorted(_pass_dirs(bench, rnd)[0][1].glob("episodes_w*.jsonl")):
            for r in _read_jsonl(wf):
                if r["question_id"] == qid:
                    ep["trace"] = [{"role": role, "text": txt} for role, txt in r.get("trace", [])]
                    return ep
    for pt, d in _pass_dirs(bench, rnd):
        if pt != pass_tag:
            continue
        for r in _read_jsonl(d / f"solver_trace_{mode}.jsonl"):
            if r["question_id"] == qid and r.get("sample_idx", 0) == sample_idx:
                ep["trace"] = r["trace"]
                return ep
    return ep


# ------------------------------------------------------------------ web page

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>rzero trace viewer</title>
<style>
:root { --bd:#d0d4dc; --bg:#f6f7f9; --ok:#137a3f; --bad:#b3261e; --chip:#eef1f5; }
* { box-sizing: border-box; }
body { margin:0; font:14px/1.45 -apple-system,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:#1c1e21; display:flex; height:100vh; }
#side { width:380px; min-width:380px; border-right:1px solid var(--bd); display:flex; flex-direction:column; background:#fff; }
#side header { padding:8px 10px; border-bottom:1px solid var(--bd); display:flex; gap:6px; flex-wrap:wrap; align-items:center; }
select,button { font:inherit; padding:3px 6px; }
#qlist { overflow-y:auto; flex:1; }
.q { padding:6px 10px; border-bottom:1px solid #eceff3; cursor:pointer; display:flex; gap:8px; align-items:baseline; }
.q:hover { background:#f0f4ff; } .q.sel { background:#e2ecff; }
.q .id { font-weight:600; min-width:34px; }
.q .cat { color:#68707d; font-size:11px; min-width:86px; }
.q .txt { color:#444; font-size:12px; flex:1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.badge { font-size:11px; padding:1px 5px; border-radius:4px; background:var(--chip); white-space:nowrap; }
.badge b { font-weight:700; } .good b { color:var(--ok); } .bad b { color:var(--bad); }
#main { flex:1; overflow-y:auto; padding:14px 18px; }
.chips { display:flex; gap:6px; flex-wrap:wrap; margin:8px 0; }
.chip { padding:3px 10px; border:1px solid var(--bd); border-radius:14px; cursor:pointer; background:#fff; font-size:12px; }
.chip.sel { background:#1c1e21; color:#fff; border-color:#1c1e21; }
.chip .ok { color:var(--ok); font-weight:700; } .chip.sel .ok { color:#7fe0a8; }
.chip .no { color:var(--bad); font-weight:700; } .chip.sel .no { color:#ff9d96; }
h2 { font-size:17px; margin:4px 0 8px; } h3 { font-size:14px; margin:14px 0 6px; }
.qimg { max-width:520px; border:1px solid var(--bd); border-radius:6px; display:block; }
pre { background:#fff; border:1px solid #e3e6eb; border-radius:6px; padding:8px 10px; white-space:pre-wrap; word-break:break-word; font:12.5px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace; margin:6px 0; }
.msg { border:1px solid var(--bd); border-radius:8px; margin:8px 0; background:#fff; }
.msg .role { font-size:11px; font-weight:700; letter-spacing:.4px; padding:4px 10px; border-bottom:1px solid #eceff3; text-transform:uppercase; }
.msg .role.user { color:#7a4d00; } .msg .role.assistant { color:#0b4fa8; } .msg .role.system { color:#666; }
.msg .body { padding:6px 10px; }
.msg img { max-width:640px; border:1px solid var(--bd); border-radius:6px; margin:6px 0; display:block; cursor:zoom-in; }
.verdict { font-weight:700; } .verdict.ok { color:var(--ok); } .verdict.no { color:var(--bad); }
.meta { color:#68707d; font-size:12px; }
#zoom { position:fixed; inset:0; background:rgba(0,0,0,.82); display:none; align-items:center; justify-content:center; cursor:zoom-out; z-index:9; }
#zoom img { max-width:96vw; max-height:96vh; }
</style></head><body>
<div id="side">
  <header>
    <select id="bench"></select><select id="round"></select>
    <select id="filt">
      <option value="all">all</option>
      <option value="pyv_wrong">pyvision wrong</option>
      <option value="pyv_right">pyvision right</option>
      <option value="flip_neg">pyv✗ dir✓</option>
      <option value="flip_pos">pyv✓ dir✗</option>
      <option value="mixed">mixed samples</option>
    </select>
    <span class="meta" id="count"></span>
  </header>
  <div id="qlist"></div>
</div>
<div id="main"><p class="meta">select a benchmark / round / question</p></div>
<div id="zoom" onclick="this.style.display='none'"><img></div>
<script>
const $ = s => document.querySelector(s);
const state = {bench:null, round:null, qid:null};
const esc = s => String(s??"").replace(/[&<>]/g, c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
const J = async u => (await fetch(u)).json();

async function boot() {
  const tree = await J("/api/tree");
  $("#bench").innerHTML = tree.map(b=>`<option>${b.name}</option>`).join("");
  state.tree = tree;
  $("#bench").onchange = loadRounds; $("#round").onchange = loadQuestions;
  $("#filt").onchange = renderList;
  loadRounds();
}
function loadRounds() {
  const b = state.tree.find(x=>x.name===$("#bench").value);
  $("#round").innerHTML = b.rounds.map(r=>
    `<option value="${r.round}">round ${r.round} — pyv ${r.pyv_acc??"-"}${r.dir_acc!=null?" / dir "+r.dir_acc:""}</option>`).join("");
  loadQuestions();
}
async function loadQuestions() {
  state.qs = await J(`/api/questions?bench=${$("#bench").value}&round=${$("#round").value}`);
  renderList();
}
function keep(q) {
  const [pc,pt]=q.pyv, [dc,dt]=q.dir, f=$("#filt").value;
  if (f==="pyv_wrong") return pc<pt;
  if (f==="pyv_right") return pc===pt&&pt>0;
  if (f==="flip_neg") return pc===0&&dc===dt&&dt>0;
  if (f==="flip_pos") return pc===pt&&pt>0&&dc===0;
  if (f==="mixed") return pc>0&&pc<pt;
  return true;
}
function renderList() {
  const qs = state.qs.filter(keep);
  $("#count").textContent = `${qs.length} q`;
  $("#qlist").innerHTML = qs.map(q=>{
    const [pc,pt]=q.pyv, [dc,dt]=q.dir;
    const pcls = pt&&pc===pt?"good":(pc===0?"bad":"");
    const dcls = dt&&dc===dt?"good":(dc===0?"bad":"");
    return `<div class="q" data-qid="${q.qid}">
      <span class="id">${q.qid}</span><span class="cat">${esc(q.category)}</span>
      <span class="txt">${esc(q.text)}</span>
      ${pt?`<span class="badge ${pcls}">P <b>${pc}</b>/${pt}</span>`:""}
      ${dt?`<span class="badge ${dcls}">D <b>${dc}</b>/${dt}</span>`:""}
    </div>`;}).join("");
  document.querySelectorAll(".q").forEach(el=>el.onclick=()=>{
    document.querySelectorAll(".q.sel").forEach(x=>x.classList.remove("sel"));
    el.classList.add("sel"); showQuestion(el.dataset.qid);
  });
}
async function showQuestion(qid) {
  state.qid=qid;
  const bench=$("#bench").value, round=$("#round").value;
  const first = await J(`/api/episode?bench=${bench}&round=${round}&qid=${qid}&mode=pyvision&pass=x&sample=0`);
  const q = first.question;
  const samples = (await J(`/api/questions?bench=${bench}&round=${round}`)).find(x=>x.qid===qid);
  const full = await J(`/api/episode_full?bench=${bench}&round=${round}&qid=${qid}`);
  let h = `<h2>Q${qid} <span class="meta">${esc(q.category||"")} — gold <b>${esc(q.label)}</b></span></h2>`;
  if (q.image_data_url) h += `<img class="qimg" src="${q.image_data_url}" onclick="zoom(this)">`;
  h += `<pre>${esc(q.text)}</pre>`;
  for (const m of full.modes) {
    h += `<h3>${m.mode} <span class="meta">${m.samples.filter(s=>s.correct).length}/${m.samples.length} correct</span></h3><div class="chips">`;
    m.samples.forEach((s,i)=>{
      h += `<span class="chip" data-mode="${m.mode}" data-pass="${s.pass}" data-sample="${s.sample_idx}">
        #${i+1} <span class="${s.correct?"ok":"no"}">${s.correct?"✓":"✗"}</span>
        <span class="meta">${s.pass} · ${s.num_turns??"-"}t</span></span>`;});
    h += `</div><div id="ep_${m.mode}"></div>`;
  }
  $("#main").innerHTML = h;
  document.querySelectorAll(".chip").forEach(el=>el.onclick=()=>showEpisode(el));
  const firstChip = document.querySelector(".chip"); if (firstChip) firstChip.click();
  $("#main").scrollTop = 0;
}
async function showEpisode(el) {
  const {mode, pass, sample} = el.dataset;
  el.parentElement.querySelectorAll(".chip").forEach(x=>x.classList.remove("sel"));
  el.classList.add("sel");
  const ep = await J(`/api/episode?bench=${$("#bench").value}&round=${$("#round").value}&qid=${state.qid}&mode=${mode}&pass=${pass}&sample=${sample}`);
  let h = "";
  if (ep.response) {
    const r = ep.response;
    h += `<p class="verdict ${r.correct?"ok":"no"}">${r.correct?"CORRECT":"WRONG"}</p>
          <h3>final response</h3><pre>${esc(r.pred_ans)}</pre>`;
  }
  if (ep.trace) {
    h += `<h3>episode trace (${ep.trace.length} messages)</h3>`;
    for (const m of ep.trace) h += renderMsg(m);
  }
  $(`#ep_${mode}`).innerHTML = h;
  document.querySelectorAll(`#ep_${mode} img`).forEach(im=>im.onclick=()=>zoom(im));
}
function renderMsg(m) {
  let body = "";
  const c = m.content;
  if (m.text !== undefined) body = `<pre>${esc(m.text)}</pre>`;
  else if (typeof c === "string") body = `<pre>${esc(c)}</pre>`;
  else if (Array.isArray(c)) for (const p of c) {
    if (p.type === "text") body += `<pre>${esc(p.text)}</pre>`;
    else if (p.type === "image_url") body += `<img src="${p.image_url.url}">`;
  }
  return `<div class="msg"><div class="role ${m.role}">${m.role}</div><div class="body">${body}</div></div>`;
}
function zoom(im){ $("#zoom img").src=im.src; $("#zoom").style.display="flex"; }
document.addEventListener("keydown", e=>{
  if (e.key!=="j"&&e.key!=="k") return;
  const qs=state.qs.filter(keep); const i=qs.findIndex(q=>q.qid===state.qid);
  const n = e.key==="j" ? i+1 : i-1;
  if (n>=0&&n<qs.length){ showQuestion(qs[n].qid);
    document.querySelectorAll(".q").forEach(x=>x.classList.toggle("sel", x.dataset.qid===qs[n].qid)); }
});
boot();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, obj, ctype="application/json"):
        body = obj.encode() if isinstance(obj, str) else json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == "/":
                return self._send(PAGE, "text/html; charset=utf-8")
            if u.path == "/api/tree":
                return self._send(api_tree())
            if u.path == "/api/questions":
                return self._send(api_questions(q["bench"][0], q["round"][0]))
            if u.path == "/api/episode":
                ep = api_episode(q["bench"][0], q["round"][0], q["qid"][0],
                                 q["mode"][0], q["pass"][0], int(q["sample"][0]))
                return self._send(ep)
            if u.path == "/api/episode_full":
                bench, rnd, qid = q["bench"][0], q["round"][0], q["qid"][0]
                samples = _samples(bench, rnd).get(qid, {})
                modes = [{"mode": m, "samples": sorted(
                    v, key=lambda s: (s["pass"], s["sample_idx"]))}
                    for m, v in samples.items()]
                return self._send({"modes": modes})
            self.send_error(404)
        except Exception as e:  # noqa: BLE001
            self.send_error(500, str(e))

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"trace viewer on http://{args.host}:{args.port}  (run dir: {RUN})")
    srv.serve_forever()


if __name__ == "__main__":
    main()
