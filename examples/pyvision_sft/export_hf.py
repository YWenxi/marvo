#!/usr/bin/env python3
"""Export the PyVision SFT megatron checkpoint (torch_dist, TP4) to HF format
via megatron-bridge.

NOTE: AutoBridge.export_ckpt does NOT work on slime-saved checkpoints — its
loader asserts model_type in ("gpt", "mamba") for non-bridge ckpts and slime
saves no model_type. We instead call build_and_load_model with the bridge
provider as model_cfg (a ModelProviderMixin), which skips that path.

Usage:
    PYTHONPATH=/root/slime-rzero:/root/Megatron-LM python3 examples/pyvision_sft/export_hf.py
"""

import os
import shutil
import sys

sys.path.insert(0, "/root/slime-rzero")
sys.path.insert(0, "/root/Megatron-LM")

from megatron.bridge import AutoBridge
from megatron.bridge.training.model_load_save import build_and_load_model, temporary_distributed_context

HF_BASE = "/root/slime-rzero/pretrained_models/Qwen3-VL-4B-Instruct"
MEG_CKPT = "/root/slime-rzero/checkpoints/pyvision-sft-qwen3vl-4b/iter_0000429"
OUT = "/root/slime-rzero/checkpoints/pyvision-sft-qwen3vl-4b/hf_iter429"


def main():
    bridge = AutoBridge.from_hf_pretrained(HF_BASE, trust_remote_code=True)
    provider = bridge.to_megatron_provider(load_weights=False)
    provider.finalize()

    with temporary_distributed_context(backend="gloo"):
        model = build_and_load_model(MEG_CKPT, model_cfg=provider, use_cpu_init=True)
        # save INSIDE the context: build_conversion_tasks queries megatron
        # parallel_state groups, which are torn down on context exit.
        bridge.save_hf_pretrained(model, OUT, show_progress=True)

    # save_hf_pretrained writes weights + config; make the dir self-contained
    # for serving (tokenizer/processor files are not part of weight export)
    for f in [
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "chat_template.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "generation_config.json",
    ]:
        src = os.path.join(HF_BASE, f)
        dst = os.path.join(OUT, f)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy(src, dst)
    print("exported to", OUT, ":", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
