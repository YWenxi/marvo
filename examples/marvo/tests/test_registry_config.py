"""Tests for the registry (name-or-dotted-path wiring) and the unified config."""

from __future__ import annotations

import pytest

from examples.marvo import registry
from examples.marvo.config import (
    PluginSpec,
    TrainingConfig,
    WorkerConfig,
    load_config,
)
from examples.marvo.models import MODELS, get_model

FLAGSHIP = "examples/marvo/configs/base/rzero_qwen2_5_3b.yaml"


# --- registry --------------------------------------------------------------------
def test_register_and_resolve_name():
    reg: dict[str, int] = {}
    registry.register(reg, "x", 1)
    assert registry.resolve("x", reg, "thing") == 1


def test_resolve_dotted_path():
    # A registered name is NOT required: dotted paths import directly.
    plugin = registry.resolve(
        "examples.marvo.models.qwen3_vl:QWEN3_VL", {}, "model",
    )
    assert plugin.name == "qwen3_vl"
    plugin2 = registry.resolve(
        "examples.marvo.models.qwen2_5_vl.QWEN2_5_VL", {}, "model",
    )
    assert plugin2.name == "qwen2_5_vl"


def test_resolve_unknown_raises_with_options():
    with pytest.raises(KeyError, match="Unknown thing"):
        registry.resolve("nope", {"a": 1}, "thing")


def test_duplicate_register_raises():
    reg: dict[str, int] = {}
    registry.register(reg, "x", 1)
    with pytest.raises(ValueError, match="already registered"):
        registry.register(reg, "x", 2)


def test_get_model_aliases():
    assert get_model("qwen2.5-vl").name == "qwen2_5_vl"
    assert get_model("QWEN3-VL").name == "qwen3_vl"
    assert set(MODELS) == {"qwen3_vl", "qwen2_5_vl"}


# --- config ------------------------------------------------------------------------
def test_load_flagship_config():
    cfg = load_config(FLAGSHIP)
    assert cfg.run.rounds == 6
    assert cfg.models.challenger.plugin == "qwen2_5_vl"
    assert cfg.challenger.agent.name == "mcq_challenger"
    assert cfg.challenger.agent.params["variant"] == "tool_zoom_in_free"
    assert cfg.challenger.training.resolved_global_batch() == 96
    assert cfg.solver.training.max_response_len == 6144
    assert cfg.solver.train_mode == "both"
    assert [b.name for b in cfg.eval.benchmarks] == ["vstar", "hrbench4k", "realworldqa"]
    assert cfg.eval.benchmarks[0].questions.endswith("test_questions.jsonl")


def test_unknown_keys_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("run: {ckpt_root: /tmp/x, rounds: 1}\nchallenger: {bogus_key: 1}\n")
    with pytest.raises(ValueError, match="unknown config keys"):
        load_config(p)
    p.write_text("run: {ckpt_root: /tmp/x}\nbogus_section: {}\n")
    with pytest.raises(ValueError, match="unknown top-level sections"):
        load_config(p)


def test_defaults_and_ckpt_root_required(tmp_path):
    p = tmp_path / "min.yaml"
    p.write_text("run: {}\n")
    with pytest.raises(ValueError, match="ckpt_root is required"):
        load_config(p)
    p.write_text("run: {ckpt_root: /tmp/x}\n")
    cfg = load_config(p)
    # Defaults fill everything else.
    assert cfg.challenger.agent.name == "mcq_challenger"
    assert cfg.solver.reward.name == "gold_answer"
    assert cfg.challenger.training.vlm_cache_size_mb == 4096
    assert cfg.solver.training.vlm_cache_size_mb == 0
    assert cfg.collection.filter_k == 8


def test_plugin_spec_string_shorthand(tmp_path):
    p = tmp_path / "short.yaml"
    p.write_text(
        "run: {ckpt_root: /tmp/x}\n"
        "challenger: {agent: my_pkg.my_module:MyAgent}\n"
    )
    cfg = load_config(p)
    assert cfg.challenger.agent == PluginSpec(name="my_pkg.my_module:MyAgent", params={})


def test_training_config_global_batch():
    t = TrainingConfig(rollout_batch_size=8, n_samples_per_prompt=12)
    assert t.resolved_global_batch() == 96
    t2 = TrainingConfig(rollout_batch_size=8, n_samples_per_prompt=12, global_batch_size=64)
    assert t2.resolved_global_batch() == 64


def test_worker_config_roundtrip():
    w = WorkerConfig(
        model="qwen2_5_vl",
        agent=PluginSpec("mcq_solver", {"max_turns": 8}),
        reward=PluginSpec("gold_answer", {"format_penalty": -0.5}),
        served_solver_api_url="http://127.0.0.1:30001/v1",
        served_solver_model="qwen2_5_vl",
        reward_solver_mode="both",
        reward_solver_primary_mode="tool",
    )
    w2 = WorkerConfig.from_json(w.to_json())
    assert w2 == w
