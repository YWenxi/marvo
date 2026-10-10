"""Tests for the OFFICIAL-reference TRAINING tier (2026-09-09).

The official protocol (released PyVision-RL-Eval) was eval-only; this suite
pins its training-side wiring: the rollout-engine hooks (length_retries,
should_stop), the tool/session granularity (image_cap, auto timeout), agent
sizing under the image cap, the challenger's official hybrid (official wire,
code budget kept), reward/eval extraction parity, config plumbing, and the
orchestrator's harness-backend per-round eval.
"""

from __future__ import annotations

import asyncio
import base64
import io
from types import SimpleNamespace

import pytest
from PIL import Image

from examples.marvo.tools import Observation, Tool, ToolContext
from examples.marvo.tools.pyvision_code import (
    STOP,
    PyvisionCodeTool,
    PyvisionSession,
)


def _img(w: int = 8, h: int = 8) -> Image.Image:
    return Image.new("RGB", (w, h), "white")


# --- session granularity: image_cap + timeout -------------------------------------

def test_official_session_auto_timeout_and_image_cap():
    s = PyvisionSession(_img(), official_reference=True)
    try:
        assert s._sandbox.timeout == 300.0       # official auto timeout
        assert s.image_cap is True               # auto: official -> image cap
        assert s.max_images == 50
    finally:
        s.close()
    s = PyvisionSession(_img(), official_reference=True, max_images=20)
    try:
        assert not s.over_image_cap()
        s.image_clue_idx = 18
        assert not s.over_image_cap()
        s.image_clue_idx = 19
        assert s.over_image_cap()                # 19 >= 20 - 1
    finally:
        s.close()


def test_official_hybrid_keeps_code_budget():
    """image_cap=False: official wire/sandbox, but the code-turn budget STOPs."""
    s = PyvisionSession(_img(), official_reference=True, image_cap=False,
                        timeout=30.0, max_code_turns=8)
    try:
        assert s._sandbox.timeout == 30.0        # explicit timeout wins
        assert s.official_reference and s.strict_reference
        assert s._sandbox.permissive_imports is True
        for i in range(8):
            decision, _ = s.check(f"print({i})")
            assert decision == "execute"
        decision, msg = s.check("print(9)")
        assert decision == STOP and "budget" in msg
    finally:
        s.close()


def test_timeout_auto_defaults():
    s = PyvisionSession(_img(), official_reference=True, timeout=12.0)
    try:
        assert s._sandbox.timeout == 12.0        # explicit wins over auto-300
    finally:
        s.close()
    s = PyvisionSession(_img())                  # plain shimmed mode
    try:
        assert s._sandbox.timeout == 30.0
        assert s.image_cap is False
    finally:
        s.close()


# --- tool: official passthrough + last-block parse ---------------------------------

def test_tool_figure_edge_cap_engine_only():
    """max_figure_edge thumbnails engine-path observation figures (trainer
    memory: the r1-solver vision-tower OOM, 2026-09-09); None leaves raw."""
    bigfig = (
        "import matplotlib.pyplot as plt\n"
        "plt.figure(figsize=(40, 30), dpi=100)\n"   # 4000x3000 figure
        "plt.imshow(image_clue_0)\nplt.show()\n"
    )
    tool = PyvisionCodeTool(max_figure_edge=1536, strict_reference=True)
    ctx = ToolContext(model=None, image=_img(), episode_key="cap")
    try:
        obs = tool.execute({"code": bigfig}, ctx)
        figs = [b["image"] for b in obs.blocks if b.get("type") == "image"]
        assert figs, "expected a figure observation"
        assert max(figs[0].size) <= 1536
    finally:
        tool.close(ctx)

    tool2 = PyvisionCodeTool(strict_reference=True)   # default: uncapped
    ctx2 = ToolContext(model=None, image=_img(), episode_key="raw")
    try:
        obs2 = tool2.execute({"code": bigfig}, ctx2)
        figs2 = [b["image"] for b in obs2.blocks if b.get("type") == "image"]
        assert figs2 and max(figs2[0].size) > 1536
    finally:
        tool2.close(ctx2)


def test_tool_official_passthrough_and_last_block():
    tool = PyvisionCodeTool(official_reference=True, max_images=20)
    ctx = ToolContext(model=None, image=_img(), episode_key="k1")
    s = tool.session_for(ctx)
    try:
        assert s.official_reference is True
        assert s.max_images == 20 and s.image_cap is True
        assert s._sandbox.timeout == 300.0
        text = "<code>```python\nfirst\n```</code> tail ```python\nsecond\n```"
        assert tool.parse_calls(text) == [{"code": "second"}]
    finally:
        tool.close(ctx)
    # non-official keeps the first-block rule
    tool2 = PyvisionCodeTool()
    text = "<code>```python\nfirst\n```</code> tail ```python\nsecond\n```"
    assert tool2.parse_calls(text) == [{"code": "first"}]


# --- rollout engine: length_retries + should_stop ------------------------------------

class _FakeTokenizer:
    bos_token_id = None

    def encode(self, text, add_special_tokens=False):
        return [7, 7]

    def decode(self, tokens, skip_special_tokens=False):
        return "decoded"


class _EchoTool(Tool):
    """One code call per <code> turn; observation is a fixed text block."""

    name = "echo"

    def __init__(self):
        self.executed = 0

    def parse_calls(self, text):
        return [{"code": "print(1)"}] if "<code>" in text else []

    def execute(self, arguments, ctx):
        self.executed += 1
        return Observation(blocks=[{"type": "text", "text": "obs"}], images=[])

    def render_blocks(self, obs):
        return obs.blocks

    def close(self, ctx):
        pass


def _engine_args():
    return SimpleNamespace(
        partial_rollout=False,
        sglang_router_ip="127.0.0.1",
        sglang_router_port=1,
        rollout_max_context_len=None,
        apply_chat_template=False,
        apply_chat_template_kwargs=None,
    )


def _sample():
    from slime.utils.types import Sample

    s = Sample()
    s.prompt = "q?"
    s.multimodal_inputs = {"images": [_img()]}
    s.metadata = {}
    return s


def _run_episode(monkeypatch, script, hooks):
    """Drive run_tool_episode with a scripted _inference_step."""
    from examples.marvo.agents import engine

    calls = {"n": 0}

    async def fake_step(url, tokens, sampling_params, image_data):
        text, toks, finish = script[min(calls["n"], len(script) - 1)]
        calls["n"] += 1
        return text, toks, [0.0] * len(toks), finish

    monkeypatch.setattr(engine, "_inference_step", fake_step)
    monkeypatch.setattr(
        engine, "GenerateState",
        lambda args: SimpleNamespace(tokenizer=_FakeTokenizer(), processor=None),
    )
    monkeypatch.setattr(
        engine, "_prepare_initial_inputs",
        lambda sample, processor, tokenizer: ([1, 2], [], None),
    )
    monkeypatch.setattr(
        engine, "_encode_observation",
        lambda tok, proc, msg, apply, kw: ([9], [], None, None),
    )
    sample = _sample()
    out = asyncio.run(
        engine.run_tool_episode(
            _engine_args(), sample, {"max_new_tokens": 1000}, hooks,
        )
    )
    return out, calls


def _commit_hooks(**over):
    from examples.marvo.agents.engine import EpisodeHooks

    stash = {}

    def on_terminal(s, text):
        s.metadata["final_answer_raw"] = text
        stash["text"] = text

    hooks = EpisodeHooks(
        model=None,
        tools=[],
        max_turns=5,
        is_terminal=lambda text: "<answer>" in text,
        on_terminal=on_terminal,
        on_budget_exhausted=on_terminal,
    )
    for k, v in over.items():
        setattr(hooks, k, v)
    return hooks, stash


def test_engine_length_retry_discards_truncated(monkeypatch):
    script = [
        ("ramble-truncated", [11, 12], "length"),
        ("<answer>\\boxed{A}</answer>", [21], "stop"),
    ]
    hooks, stash = _commit_hooks(length_retries=1)
    sample, calls = _run_episode(monkeypatch, script, hooks)
    from slime.utils.types import Sample

    assert sample.status == Sample.Status.COMPLETED
    assert calls["n"] == 2
    assert 11 not in sample.tokens and 12 not in sample.tokens  # discarded
    assert 21 in sample.tokens
    assert "boxed" in stash["text"]


def test_engine_length_retry_exhaustion_truncates(monkeypatch):
    script = [("ramble", [11], "length")]
    hooks, _ = _commit_hooks(length_retries=5)
    sample, calls = _run_episode(monkeypatch, script, hooks)
    from slime.utils.types import Sample

    assert sample.status == Sample.Status.TRUNCATED
    assert calls["n"] == 6                       # 1 + 5 retries, then truncated
    assert 11 in sample.tokens                   # the final truncated gen stands


def test_engine_no_length_retry_by_default(monkeypatch):
    script = [("ramble", [11], "length")]
    hooks, _ = _commit_hooks()                   # length_retries defaults to 0
    sample, calls = _run_episode(monkeypatch, script, hooks)
    from slime.utils.types import Sample

    assert sample.status == Sample.Status.TRUNCATED
    assert calls["n"] == 1


def test_engine_should_stop_ends_episode_post_execution(monkeypatch):
    tool = _EchoTool()
    script = [
        ("<code>```python\nprint(1)\n```</code>", [31], "stop"),
        ("<answer>\\boxed{A}</answer>", [32], "stop"),
    ]
    hooks, stash = _commit_hooks(tools=[tool], should_stop=lambda ctx: True)
    sample, calls = _run_episode(monkeypatch, script, hooks)
    from slime.utils.types import Sample

    assert sample.status == Sample.Status.COMPLETED
    assert tool.executed == 1                    # the tool RAN, then the cap hit
    assert calls["n"] == 1                       # no further generation
    assert "<code>" in stash["text"]             # budget-exhausted stash (reward
                                                 # prices it: no commit)


def test_engine_should_stop_false_continues(monkeypatch):
    tool = _EchoTool()
    script = [
        ("<code>```python\nprint(1)\n```</code>", [31], "stop"),
        ("<answer>\\boxed{A}</answer>", [32], "stop"),
    ]
    hooks, stash = _commit_hooks(tools=[tool], should_stop=lambda ctx: False)
    sample, calls = _run_episode(monkeypatch, script, hooks)
    assert calls["n"] == 2
    assert "boxed" in stash["text"]


# --- agent wiring: solver official sizing, challenger hybrid -------------------------

def test_solver_agent_official_sizing():
    from examples.marvo.agents.mcq_solver import McqSolverAgent
    from examples.marvo.models import get_model

    agent = McqSolverAgent(
        get_model("qwen2_5_vl"), max_turns=8, strict_reference=True,
        official_reference=True, pyvision_max_images=20,
    )
    tool = agent._tools_by_mode["pyvision"][0]
    assert tool.official_reference is True and tool.max_images == 20
    assert tool.image_cap is None                # auto at the session level
    hooks = agent._hooks(SimpleNamespace(metadata={"mode": "pyvision"}))
    assert hooks.max_turns == 2 * 20 + 4         # image-cap generation net
    assert hooks.length_retries == 5
    assert hooks.should_stop is not None


def test_solver_agent_strict_unchanged():
    from examples.marvo.agents.mcq_solver import McqSolverAgent
    from examples.marvo.models import get_model

    agent = McqSolverAgent(
        get_model("qwen2_5_vl"), max_turns=8, strict_reference=True,
        pyvision_max_code_turns=10,
    )
    tool = agent._tools_by_mode["pyvision"][0]
    assert tool.official_reference is False
    hooks = agent._hooks(SimpleNamespace(metadata={"mode": "pyvision"}))
    assert hooks.max_turns == 2 * 10 + 4         # code-budget sizing as before
    assert hooks.length_retries == 0
    assert hooks.should_stop is None


def test_challenger_official_hybrid():
    from examples.marvo.agents.mcq_challenger import McqChallengerAgent
    from examples.marvo.models import get_model

    agent = McqChallengerAgent(
        get_model("qwen2_5_vl"), variant="tool_pyvision_free", max_turns=10,
        strict_reference=True, official_reference=True,
        image_cap=False, pyvision_timeout=30, pyvision_max_code_turns=8,
        pyvision_max_figure_edge=1536,
    )
    tool = agent.tools[0]
    assert tool.official_reference is True
    assert tool.image_cap is False               # code budget kept
    assert tool.timeout == 30                    # not the official auto 300
    assert tool.max_code_turns == 8
    assert tool.max_figure_edge == 1536          # trainer-memory cap (r4 OOM)
    hooks = agent._hooks(SimpleNamespace(metadata={}))
    assert hooks.max_turns == 2 * 8 + 4          # code-budget sizing


# --- reward/eval extraction parity ----------------------------------------------------

def test_gold_answer_content_fallback_parity():
    """A boxed-CONTENT answer the inline option parser truncates ("A. 27B")
    must score identically in the training reward and the eval scorer."""
    from slime.utils.types import Sample

    from examples.marvo.eval.scoring import score_mcq
    from examples.marvo.rewards.gold_answer import GoldAnswerReward

    mcq_text = "How much?\nA. 27B\nB. 37B\nC. 47B\nD. 57B"
    raw = "<answer>\\boxed{37B}</answer>"
    letter, correct = score_mcq(raw, "B", mcq_text)
    assert letter == "B" and correct

    s = Sample()
    s.metadata = {
        "gold_label": "B", "final_answer_raw": raw,
        "mode": "pyvision", "mcq_text": mcq_text,
    }
    s.response = ""
    r = GoldAnswerReward()
    assert asyncio.run(r(None, s)) == pytest.approx(1.0)
    # and the wrong-gold case agrees too
    s.metadata["gold_label"] = "C"
    assert asyncio.run(r(None, s)) == pytest.approx(0.0)


# --- config plumbing ------------------------------------------------------------------

def test_config_official_fields(tmp_path):
    from examples.marvo.config import load_config

    yaml_text = """
run: {name: t, ckpt_root: /tmp/x}
collection:
  solver_sampling: {official_reference: true, max_images: 20}
eval:
  backend: harness
  official_reference: true
  top_k: 20
  min_p: 0.0
  benchmarks:
    - name: vstar
    - name: tirbench_24pc
"""
    p = tmp_path / "c.yaml"
    p.write_text(yaml_text)
    cfg = load_config(p)
    assert cfg.collection.solver_sampling.official_reference is True
    assert cfg.collection.solver_sampling.max_images == 20
    assert cfg.eval.backend == "harness"
    assert cfg.eval.top_k == 20 and cfg.eval.min_p == 0.0
    assert [b.name for b in cfg.eval.benchmarks] == ["vstar", "tirbench_24pc"]


def test_config_harness_rejects_legacy_benchmark_fields(tmp_path):
    from examples.marvo.config import load_config

    p = tmp_path / "c.yaml"
    p.write_text("""
run: {name: t, ckpt_root: /tmp/x}
eval:
  backend: harness
  benchmarks:
    - {name: vstar, questions: /data/q.jsonl}
""")
    with pytest.raises(ValueError, match="questions/image_root"):
        load_config(p)


def test_config_bad_backend_rejected(tmp_path):
    from examples.marvo.config import load_config

    p = tmp_path / "c.yaml"
    p.write_text("run: {name: t, ckpt_root: /tmp/x}\neval: {backend: bogus}\n")
    with pytest.raises(ValueError, match="backend"):
        load_config(p)


# --- orchestrator: harness-backend per-round eval --------------------------------------

def test_orchestrator_harness_eval(tmp_path, monkeypatch, capsys):
    import examples.marvo.pipeline.orchestrator as orch_mod
    from examples.marvo.config import (
        Config,
        EvalBenchmark,
        EvalConfig,
        RunConfig,
    )
    from examples.marvo.eval.runner import _append_summary

    cfg = Config(
        run=RunConfig(name="t", ckpt_root=str(tmp_path), resume=True),
        eval=EvalConfig(
            backend="harness", official_reference=True, strict_reference=True,
            temperature=0.6, top_k=20, min_p=0.0, repetition_penalty=1.0,
            max_tokens=16000, max_episode_retries=5, max_images=20, n_samples=1,
            modes="pyvision", num_workers=64, serve_gpus=8,
            benchmarks=[EvalBenchmark(name="vstar"), EvalBenchmark(name="tirbench_24pc")],
        ),
    )

    o = orch_mod.Orchestrator.__new__(orch_mod.Orchestrator)
    o.cfg = cfg
    o.ckpt_root = tmp_path
    o.state_dir = tmp_path / "state"
    o.state_dir.mkdir(exist_ok=True)
    o.data_dir = tmp_path / "data"
    o.total_gpus = 8
    from examples.marvo.models import get_model

    o.solver_plugin = get_model("qwen2_5_vl")
    o._serve_flags = lambda side: {}       # no real model dir in the test

    class _FakeServer:
        def __init__(self, **kw):
            self.api_url = "http://127.0.0.1:30001/v1"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    captured = []

    async def fake_run(job):
        captured.append(job)
        acc = {"vstar": 0.75, "tirbench_24pc": 0.18}[job.benchmark.name]
        _append_summary(
            job.summary_csv, job.benchmark.name, "pyvision", job.tag,
            {"num_questions": 191, "accuracy": acc, "n_no_format": 0, "n_error": 0},
            None,
        )
        return {"pyvision": {
            "overall": {"accuracy": acc, "num_questions": 191,
                        "n_no_format": 0, "n_error": 0},
            "n_excluded_samples": 2,
        }}

    monkeypatch.setattr(orch_mod, "ServedModel", _FakeServer)
    monkeypatch.setattr(orch_mod, "cleanup_stale", lambda *a, **k: None)
    monkeypatch.setattr(
        orch_mod, "load_benchmark",
        lambda name: SimpleNamespace(name=name, reference=None),
    )
    monkeypatch.setattr(orch_mod, "run_benchmark_async", fake_run)

    o.maybe_eval("1", "/tmp/solver_hf")
    assert [j.benchmark.name for j in captured] == ["vstar", "tirbench_24pc"]
    job = captured[0]
    assert job.official_reference is True and job.pyvision_strict is True
    assert job.temperature == 0.6 and job.top_k == 20 and job.min_p == 0.0
    assert job.max_episode_retries == 5 and job.modes == ["pyvision"]
    assert job.max_images == 20
    assert job.tag == "round_1"
    assert "round_1" in job.out_dir
    assert (o.state_dir / "eval_vstar_round_1.done").is_file()
    assert (o.state_dir / "eval_tirbench_24pc_round_1.done").is_file()
    out = capsys.readouterr().out
    assert "[eval:vstar:pyvision] round=1 acc=0.7500" in out
    assert "excluded=2" in out

    # resume: sentinels skip re-running; no server needed
    captured.clear()
    o.maybe_eval("1", "/tmp/solver_hf")
    assert captured == []

    # next round: delta vs round 1 appears
    o.maybe_eval("2", "/tmp/solver_hf")
    out = capsys.readouterr().out
    assert "round=2 acc=0.7500 (Δ+0.0000)" in out


# --- client: pyvision_max_images reaches the session ---------------------------------

def _png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_client_max_images_reaches_session(monkeypatch):
    import examples.marvo.client as client_mod
    from examples.marvo.client import SolverClient

    captured = {}
    real_session = client_mod.PyvisionSession

    def spy_session(pil_img, **kw):
        captured.update(kw)
        return real_session(pil_img, **kw)

    monkeypatch.setattr(client_mod, "PyvisionSession", spy_session)

    class _C:
        def __init__(self):
            self.calls = 0

        class chat:
            class completions:
                @staticmethod
                async def create(**kw):
                    msg = type("M", (), {"content": "<answer>\\boxed{(A)}</answer>"})()
                    choice = type("Ch", (), {"message": msg, "finish_reason": "stop"})()
                    return type("R", (), {"choices": [choice]})()

        async def close(self):
            pass

    c = SolverClient(
        api_url="http://unused", mode="pyvision", model="qwen2_5_vl",
        model_name="fake", n_samples=1, temperature=0.6, max_tokens=16000,
        pyvision_official=True, pyvision_max_images=20,
    )
    c._client = _C()
    res = asyncio.run(c.solve_many("data:image/png;base64," + _png_b64(_img()),
                                   "q?\nA. x\nB. y"))
    assert res[0].status == "success"
    assert captured["max_images"] == 20
    assert captured["official_reference"] is True
    asyncio.run(c.aclose())


def test_client_official_turn_co_cap(monkeypatch):
    """max_tool_turns co-caps official episodes: the generation net is
    2*min(max_images, max_tool_turns)+4 (never-commits -> safety-cap abort)."""
    import examples.marvo.client as client_mod
    from examples.marvo.client import SolverClient

    class _S:  # stub session: no sandbox, always one figure-free execution
        image_cap = True

        def __init__(self, pil_img, **kw):
            pass

        def check_no_code(self):
            return None

        def check(self, code):
            return ("execute", None)

        async def arun(self, code):
            return "ok", [], None

        def render_feedback(self, stdout, figs, error):
            return [("text", "<tool_response>ok</tool_response>")]

        def over_image_cap(self):
            return False

        def close(self):
            pass

    monkeypatch.setattr(client_mod, "PyvisionSession", _S)

    class _C:
        class chat:
            class completions:
                calls = 0

                @classmethod
                async def create(cls, **kw):
                    cls.calls += 1
                    msg = type("M", (), {"content": "<code>```python\nprint(1)\n```"})()
                    choice = type("Ch", (), {"message": msg, "finish_reason": "stop"})()
                    return type("R", (), {"choices": [choice]})()

        async def close(self):
            pass

    c = SolverClient(
        api_url="http://unused", mode="pyvision", model="qwen2_5_vl",
        model_name="fake", n_samples=1, temperature=0.6, max_tokens=16000,
        max_tool_turns=10, pyvision_official=True, pyvision_max_images=20,
    )
    c._client = _C()
    res = asyncio.run(c.solve_many("data:image/png;base64," + _png_b64(_img()),
                                   "q?\nA. x\nB. y"))
    assert res[0].status == "abort"
    assert "safety cap" in (res[0].error or "")
    # 2*min(20, 10)+4 = 24 generation attempts (no length retries: stop finishes)
    assert _C.chat.completions.calls == 24
    asyncio.run(c.aclose())
