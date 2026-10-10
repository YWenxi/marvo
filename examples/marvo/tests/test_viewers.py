"""Fixture-based smoke tests for the viewers' payload builders.

The viewers are standalone tools (no v1 parity to pin), so these tests build a
tiny synthetic ckpt_root and assert the assembled payloads + HTML embedding.
"""

from __future__ import annotations

import base64
import io
import json

import pytest
from PIL import Image

from examples.marvo.viewers import collection_viewer, eval_viewer, parquet_viewer, probe_viewer
from examples.marvo.viewers.common import embed_payload, write_viewer


def _png_data_url(color: str = "red") -> str:
    buf = io.BytesIO()
    Image.new("RGB", (64, 32), color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture()
def ckpt_root(tmp_path):
    root = tmp_path / "ckpt"
    # resolved-config snapshot pointing at a tiny benchmark + image dataset
    bench = tmp_path / "bench"
    (bench / "imgs").mkdir(parents=True)
    Image.new("RGB", (64, 32), "blue").save(bench / "imgs" / "q0.png")
    _write_jsonl(bench / "questions.jsonl", [
        {"question_id": "0", "image": "imgs/q0.png", "text": "Q0?\n(A) x\n(B) y", "category": "cat_a", "label": "A"},
    ])
    cfg = {
        "eval": {"benchmarks": [{"name": "mini", "questions": str(bench / "questions.jsonl"),
                                 "image_root": str(bench)}]},
        "data": {"image_root": str(bench)},
    }
    snap = root / "snapshots" / "latest"
    snap.mkdir(parents=True)
    (snap / "resolved_config.json").write_text(json.dumps(cfg))

    # eval round 0
    r0 = root / "data" / "eval" / "mini" / "round_0"
    _write_jsonl(r0 / "per_question_metrics.jsonl", [
        {"question_id": "0", "acc_tool_at_n": 1.0, "acc_direct_at_n": 0.0, "acc_margin_at_n": 1.0,
         "p_hat_tool": 1.0, "p_hat_direct": 0.0, "n_no_format_tool": 0, "n_no_format_direct": 0},
    ])
    _write_jsonl(r0 / "solver_responses_tool.jsonl", [
        {"question_id": "0", "sample_idx": 0, "pred_ans": "(A) x", "status": "success", "num_turns": 2},
    ])
    _write_jsonl(r0 / "solver_responses_direct.jsonl", [
        {"question_id": "0", "sample_idx": 0, "pred_ans": "(B) y", "status": "success", "num_turns": 1},
    ])
    _write_jsonl(r0 / "solver_trace_tool.jsonl", [
        {"question_id": "0", "sample_idx": 0, "trace": [
            {"role": "system", "content": "sys prompt"},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": _png_data_url()}},
                {"type": "text", "text": "Q0?"},
            ]},
            {"role": "assistant", "content": "<tool_call>{...}</tool_call>"},
            {"role": "user", "content": [
                {"type": "text", "text": "<tool_response>"},
                {"type": "image_url", "image_url": {"url": _png_data_url("green")}},
                {"type": "text", "text": "</tool_response>"},
            ]},
            {"role": "assistant", "content": "<answer>(A) x</answer>"},
        ]},
    ])
    # code mode: separate responses/traces plus paired metrics under the "_code"
    # suffix (its "tool" columns describe the code mode — see eval_phase).
    _write_jsonl(r0 / "solver_responses_code.jsonl", [
        {"question_id": "0", "sample_idx": 0, "pred_ans": "(A) x", "status": "success", "num_turns": 3},
    ])
    _write_jsonl(r0 / "solver_trace_code.jsonl", [
        {"question_id": "0", "sample_idx": 0, "trace": [
            {"role": "system", "content": "sys prompt"},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": _png_data_url()}},
                {"type": "text", "text": "Q0?"},
            ]},
            {"role": "assistant", "content": "<tool_call>{...code...}</tool_call>"},
            {"role": "user", "content": [{"type": "text", "text": "stdout: 42"}]},
            {"role": "assistant", "content": "<answer>(A) x</answer>"},
        ]},
    ])
    _write_jsonl(r0 / "per_question_metrics_code.jsonl", [
        {"question_id": "0", "acc_tool_at_n": 1.0, "acc_direct_at_n": 0.0, "acc_margin_at_n": 1.0,
         "p_hat_tool": 1.0, "p_hat_direct": 0.0, "n_no_format_tool": 0, "n_no_format_direct": 0},
    ])
    (r0 / "aggregate_metrics.json").write_text(json.dumps({
        "overall": {"acc_tool_at_n": 1.0, "acc_direct_at_n": 0.0, "acc_margin_at_n": 1.0, "num_questions": 1},
        "by_category": {"cat_a": {"acc_tool_at_n": 1.0, "acc_direct_at_n": 0.0, "num_questions": 1}},
    }))
    (r0 / "aggregate_metrics_code.json").write_text(json.dumps({
        "overall": {"acc_tool_at_n": 1.0, "acc_direct_at_n": 0.0, "acc_margin_at_n": 1.0, "num_questions": 1},
        "by_category": {"cat_a": {"acc_tool_at_n": 1.0, "acc_direct_at_n": 0.0, "num_questions": 1}},
    }))

    # collection round 1
    (root / "data" / "metrics").mkdir(parents=True)
    (root / "data" / "metrics" / "round_1.json").write_text(json.dumps({
        "difficulty_band": [0.25, 0.75], "filter_k": 2, "n_generated": 3, "n_kept": 1, "yield": 1 / 3,
        "all_generated": {"n": 3, "mean_pass_rate": 0.5,
                          "pass_rate_hist": {"=0": 1, "(0,0.25)": 0, "[0.25,0.75]": 1, "(0.75,1)": 0, "=1": 1}},
        "kept": {"n": 1, "mean_pass_rate": 0.5, "pass_rate_hist": {"[0.25,0.75]": 1}},
        "per_mcq": [{"kept": True, "pass_rate": 0.5}],
    }))
    _write_jsonl(root / "data" / "probe" / "round_1.jsonl", [
        {"image_path": "imgs/q0.png", "mcq_text": "probe Q r1?", "gold_label": "A", "challenger_label": "A",
         "pass_rate": 0.5, "uncertainty": 1.0, "margin": 0.5, "n_committed": 2, "n_no_format": 0},
        {"image_path": "imgs/missing.png", "mcq_text": "probe Q no image", "gold_label": "B",
         "challenger_label": "B", "pass_rate": 0.0, "uncertainty": 1.0, "margin": 0.0,
         "n_committed": 2, "n_no_format": 0},
    ])
    _write_jsonl(root / "data" / "probe" / "round_2.jsonl", [
        {"image_path": "imgs/q0.png", "mcq_text": "probe Q r2?", "gold_label": "C", "challenger_label": "A",
         "pass_rate": 0.0, "uncertainty": 0.5, "margin": 0.0, "n_committed": 2, "n_no_format": 0},
    ])

    import pandas as pd

    data_url = _png_data_url()
    rows = [{
        "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
        "images": [data_url],
        "metadata": {"mode": "tool", "mcq_text": "kept Q?", "gold_label": "A",
                     "solver_pass_rate": 0.5, "solver_uncertainty": 1.0, "solver_margin": 0.5,
                     "image_data_url": data_url},
        "category": "solver_mcq",
    }]
    (root / "data" / "solver").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "data" / "solver" / "round_1.parquet", index=False)
    pd.DataFrame(rows).to_parquet(root / "data" / "challenger_round_1.parquet", index=False)
    return root


def test_eval_payload(ckpt_root):
    payload = eval_viewer.build_eval_payload(ckpt_root)
    assert payload["benchmark"] == "mini"
    assert payload["rounds"] == [0]
    assert payload["modes"] == ["tool", "direct", "code"]
    (q,) = payload["questions"]
    assert q["gold"] == "A" and q["image"] and q["image"]["data_url"].startswith("data:image/jpeg")
    r0 = q["rounds"]["0"]["modes"]
    assert r0["tool"]["acc"] == 1.0 and r0["direct"]["acc"] == 0.0
    assert r0["tool"]["samples"][0]["num_turns"] == 2
    trace = r0["tool"]["samples"][0]["trace"]
    assert [t["role"] for t in trace] == ["system", "user", "assistant", "user", "assistant"]
    assert len(trace[1]["images"]) == 1 and len(trace[3]["images"]) == 1  # original + crop
    assert trace[2]["text"] == "<tool_call>{...}</tool_call>"
    # code mode: metrics come from the "_code"-suffixed pair (tool columns = code)
    assert r0["code"]["acc"] == 1.0 and r0["code"]["p_hat"] == 1.0
    assert r0["code"]["samples"][0]["num_turns"] == 3
    code_trace = r0["code"]["samples"][0]["trace"]
    assert [t["role"] for t in code_trace] == ["system", "user", "assistant", "user", "assistant"]
    assert code_trace[3]["text"] == "stdout: 42"
    assert payload["aggregates"]["0"][""]["overall"]["num_questions"] == 1
    assert payload["aggregates"]["0"]["_code"]["overall"]["acc_margin_at_n"] == 1.0


def test_collection_payload(ckpt_root):
    payload = collection_viewer.build_collection_payload(ckpt_root)
    (rd,) = payload["rounds"]
    assert rd["round"] == 1
    assert rd["metrics"]["n_generated"] == 3 and "per_mcq" not in rd["metrics"]
    (row,) = rd["rows"]
    assert row["mode"] == "tool" and row["pass_rate"] == 0.5 and row["image"]
    (probe, probe_no_img) = rd["probe"]
    assert probe["image"] and probe["gold"] == "A"
    assert probe_no_img["image"] is None


def test_parquet_payload(ckpt_root):
    payload = parquet_viewer.build_parquet_payload(ckpt_root / "data" / "challenger_round_1.parquet")
    assert payload["num_rows"] == 1
    (row,) = payload["rows"]
    assert [m["role"] for m in row["messages"]] == ["system", "user"]
    assert len(row["images"]) == 1
    assert "image_data_url" not in row["metadata"]  # rendered as image, not text


def test_probe_payload(ckpt_root):
    payload = probe_viewer.build_probe_payload([ckpt_root], image_max_edge=32)
    (rn,) = payload["runs"]
    assert rn["name"] == "ckpt" and rn["rounds"] == [1, 2]
    assert [img["image_path"] for img in rn["images"]] == ["imgs/q0.png", "imgs/missing.png"]
    q0 = rn["images"][0]
    assert q0["image"] and q0["image"]["data_url"].startswith("data:image/jpeg")
    assert q0["cells"]["1"]["mcq_text"] == "probe Q r1?"
    assert q0["cells"]["2"]["gold"] == "C" and q0["cells"]["2"]["challenger"] == "A"
    assert q0["cells"]["2"]["pass_rate"] == 0.0
    # image absent on disk -> text still carried, thumbnail None
    missing = rn["images"][1]
    assert missing["image"] is None and "2" not in missing["cells"]


def test_write_viewer_embeds_safely(tmp_path):
    out = write_viewer(tmp_path / "v.html", "t", {"x": "</script><b>"}, "<html>__TITLE__|__DATA__</html>")
    html = out.read_text()
    assert "__DATA__" not in html and "t|" in html
    assert "</script><b>" not in html  # closing tags escaped for inline embedding
    assert json.loads(embed_payload({"x": 1}).replace("<\\/", "</")) == {"x": 1}
