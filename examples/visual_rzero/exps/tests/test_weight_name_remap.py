"""Tests for the FSDP->sglang weight-name remap (Qwen2.5-VL colocated sync).

Background: transformers >= 4.52 renamed Qwen2.5-VL's modules so FSDP
state_dicts carry `model.visual.*` / `model.language_model.*` keys. sglang's
qwen2_5_vl load_weights expects the on-disk convention (`visual.*` /
`model.*`): with HF names its stacked-params branch raises
KeyError('model.visual.blocks.0.mlp.gate_up_proj.weight') and its fallback
branch silently drops unrecognized names. qwen3_vl's load_weights normalizes
the prefixes itself, so Qwen3-VL must stay remap-free (identity).

The coverage test walks EVERY real Qwen2.5-VL-7B parameter name through the
remap plus a faithful port of sglang's qwen2_5_vl name-routing and asserts
each lands on a parameter that exists in sglang's module tree -- catching
both KeyErrors and silent drops.

Run: PYTHONPATH=. pytest examples/visual_rzero/exps/tests/test_weight_name_remap.py
"""

import json
from pathlib import Path

import pytest

from slime.backends.fsdp_utils.update_weight_utils import get_weight_name_remapper

_REPO_ROOT = Path(__file__).resolve().parents[4]
_QWEN2_5_HF = _REPO_ROOT / "pretrained_models/Qwen2.5-VL-7B-Instruct"


def test_remap_identity_for_qwen3_and_unknown():
    for model_type in ("qwen3_vl", "qwen3_vl_moe", "llama", None):
        remap = get_weight_name_remapper(model_type)
        for name in (
            "model.visual.blocks.0.mlp.gate_proj.weight",
            "model.language_model.layers.3.self_attn.q_proj.weight",
            "lm_head.weight",
        ):
            assert remap(name) == name


def test_remap_qwen2_5_vl_prefixes():
    remap = get_weight_name_remapper("qwen2_5_vl")
    assert (
        remap("model.visual.blocks.0.mlp.gate_proj.weight")
        == "visual.blocks.0.mlp.gate_proj.weight"
    )
    assert (
        remap("model.language_model.layers.3.self_attn.q_proj.weight")
        == "model.layers.3.self_attn.q_proj.weight"
    )
    assert remap("lm_head.weight") == "lm_head.weight"
    assert remap("model.language_model.norm.weight") == "model.norm.weight"
    assert remap("model.visual.merger.mlp.0.bias") == "visual.merger.mlp.0.bias"


# --- full-coverage simulation ---------------------------------------------------

def _sglang_qwen2_5_vl_param_names(num_llm_layers: int, vision_depth: int) -> set:
    """Parameter names registered by sglang's Qwen2_5_VLForConditionalGeneration
    (from sglang/srt/models/qwen2_5_vl.py + layers/attention/vision.py):
    Qwen2Model text tower (fused qkv_proj / gate_up_proj), VisionAttention
    (qkv_proj/proj), Qwen2_5_VisionMLP (fused gate_up_proj, biased),
    Qwen2_5_VisionPatchMerger (ln_q + mlp.0/mlp.2)."""
    names = {"lm_head.weight", "model.embed_tokens.weight", "model.norm.weight"}
    for i in range(num_llm_layers):
        p = f"model.layers.{i}."
        names |= {
            p + "self_attn.qkv_proj.weight", p + "self_attn.qkv_proj.bias",
            p + "self_attn.o_proj.weight",
            p + "mlp.gate_up_proj.weight", p + "mlp.down_proj.weight",
            p + "input_layernorm.weight", p + "post_attention_layernorm.weight",
        }
    names.add("visual.patch_embed.proj.weight")
    for i in range(vision_depth):
        p = f"visual.blocks.{i}."
        names |= {
            p + "attn.qkv_proj.weight", p + "attn.qkv_proj.bias",
            p + "attn.proj.weight", p + "attn.proj.bias",
            p + "mlp.gate_up_proj.weight", p + "mlp.gate_up_proj.bias",
            p + "mlp.down_proj.weight", p + "mlp.down_proj.bias",
            # sglang uses nn.LayerNorm here (weight+bias); only weight is ever
            # loaded from the checkpoint -- pre-existing startup behavior.
            p + "norm1.weight", p + "norm1.bias",
            p + "norm2.weight", p + "norm2.bias",
        }
    names |= {
        "visual.merger.ln_q.weight",
        "visual.merger.mlp.0.weight", "visual.merger.mlp.0.bias",
        "visual.merger.mlp.2.weight", "visual.merger.mlp.2.bias",
    }
    return names


def _simulate_sglang_load(name: str, params: set) -> str:
    """Faithful port of the NAME routing in sglang qwen2_5_vl.load_weights.
    Returns the parameter the weight lands on; raises on KeyError; returns
    'DROPPED' when the fallback branch silently skips the weight."""
    stacked = [
        (".qkv_proj", ".q_proj"),
        (".qkv_proj", ".k_proj"),
        (".qkv_proj", ".v_proj"),
        ("gate_up_proj", "up_proj"),
        ("gate_up_proj", "gate_proj"),
    ]
    if "rotary_emb.inv_freq" in name:
        return "SKIPPED"
    for param_name, weight_name in stacked:
        if weight_name not in name:
            continue
        if "visual" in name and "up_proj" not in name and "gate_proj" not in name:
            continue
        name = name.replace(weight_name, param_name)
        if name.endswith(".bias") and name not in params:
            return "SKIPPED"
        if name not in params:
            raise KeyError(name)  # sglang: param = params_dict[name]
        return name
    # fallback branch
    if "visual" in name:
        name = name.replace("attn.qkv.", "attn.qkv_proj.")
    if name.endswith(".bias") and name not in params:
        return "SKIPPED"
    if name not in params:
        return "DROPPED"  # sglang: silent `continue`
    return name


@pytest.mark.skipif(
    not (_QWEN2_5_HF / "config.json").exists(), reason="local checkpoint missing"
)
def test_every_qwen2_5_weight_lands_after_remap():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    cfg = transformers.AutoConfig.from_pretrained(_QWEN2_5_HF)
    with torch.device("meta"):
        model = transformers.AutoModelForImageTextToText.from_config(cfg)
    hf_names = list(model.state_dict().keys())
    assert any(n.startswith("model.visual.") for n in hf_names)

    params = _sglang_qwen2_5_vl_param_names(
        num_llm_layers=cfg.text_config.num_hidden_layers,
        vision_depth=cfg.vision_config.depth,
    )
    remap = get_weight_name_remapper("qwen2_5_vl")

    dropped, landed = [], 0
    for name in hf_names:
        outcome = _simulate_sglang_load(remap(name), params)
        if outcome == "DROPPED":
            dropped.append(name)
        elif outcome != "SKIPPED":
            landed += 1
    assert not dropped, f"silently dropped weights: {dropped[:10]}"
    assert landed == len(hf_names)  # nothing skipped either


@pytest.mark.skipif(
    not (_QWEN2_5_HF / "config.json").exists(), reason="local checkpoint missing"
)
def test_unremapped_names_would_fail():
    """Sanity: without the remap, sglang's routing KeyErrors (documents the
    bug the remap fixes)."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    cfg = transformers.AutoConfig.from_pretrained(_QWEN2_5_HF)
    params = _sglang_qwen2_5_vl_param_names(
        num_llm_layers=cfg.text_config.num_hidden_layers,
        vision_depth=cfg.vision_config.depth,
    )
    with pytest.raises(KeyError):
        _simulate_sglang_load("model.visual.blocks.0.mlp.gate_proj.weight", params)
    with pytest.raises(KeyError):
        _simulate_sglang_load(
            "model.language_model.layers.0.self_attn.q_proj.weight", params
        )
