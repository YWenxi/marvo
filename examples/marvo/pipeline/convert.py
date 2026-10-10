"""FSDP(DCP) -> HF converter that preserves the vision tower for VLMs.

Ported from ``examples/visual_rzero/exps/rzero/convert_fsdp_to_hf_vlm.py``.
The stock ``tools/convert_fsdp_to_hf.py`` always rebuilds with
``AutoModelForCausalLM``, which for a VLM instantiates only the text LM and
drops every ``visual.*`` key — producing a broken checkpoint. This selects the
class by config instead (``AutoModelForImageTextToText`` when the config has
a ``vision_config``), mirroring slime's FSDP actor.

Runnable as ``python -m examples.marvo.pipeline.convert``.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import time

import torch
from transformers import AutoConfig

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
_STOCK_CONVERTER = os.path.join(_REPO_ROOT, "tools", "convert_fsdp_to_hf.py")


def _load_stock_converter():
    spec = importlib.util.spec_from_file_location("_slime_convert_fsdp_to_hf", _STOCK_CONVERTER)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load stock converter at {_STOCK_CONVERTER}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _model_cls_for(config):
    # Mirror slime/backends/fsdp_utils/actor.py:get_model_cls.
    if hasattr(config, "vision_config"):
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM


def convert_fsdp_to_hf(origin_hf_dir: str, model_dir: str, output_dir: str) -> None:
    stock = _load_stock_converter()

    print(f"loading FSDP model from {model_dir}")
    t = time.time()
    state_dict = stock._load_fsdp_state_dict(model_dir)
    print(f"FSDP model loaded in {time.time() - t:.2f} sec.")

    tensor_items = {k: v for k, v in state_dict.items() if isinstance(v, torch.Tensor)}

    config = AutoConfig.from_pretrained(origin_hf_dir, trust_remote_code=True)
    model_cls = _model_cls_for(config)
    print(f"building HF model with {model_cls.__name__} (vision_config={hasattr(config, 'vision_config')})")
    hf_model = model_cls.from_config(config)
    target_keys = set(hf_model.state_dict().keys())

    best_prefix, best_match = stock._strip_best_prefix(list(tensor_items.keys()), target_keys)
    print(f"Using prefix '{best_prefix}' for key mapping. Matched {best_match}/{len(tensor_items)} keys.")

    model_state = {k.removeprefix(best_prefix): v for k, v in tensor_items.items()}
    if not model_state:
        raise ValueError(
            "No model weights found in checkpoint. Pass the iter_xxx (or iter_xxx/model) directory."
        )

    missing, unexpected = hf_model.load_state_dict(model_state, strict=False)
    print(f"Missing keys: {missing}\nUnexpected keys: {unexpected}")
    if unexpected:
        # A non-empty unexpected list on a VLM usually means the wrong model
        # class was chosen -- surface it loudly rather than silently dropping
        # the vision tower.
        print(
            f"WARNING: {len(unexpected)} unexpected keys were dropped. If these are "
            f"vision-tower (visual.*) keys, the exported checkpoint is incomplete."
        )

    os.makedirs(output_dir, exist_ok=True)
    hf_model.save_pretrained(output_dir, safe_serialization=True)
    print(f"Model weights saved to {output_dir}")

    stock.copy_assets(origin_hf_dir, output_dir)


def export_latest(save_dir: str, output_dir: str, origin_hf: str) -> None:
    """Convert the latest FSDP checkpoint under ``save_dir`` to a servable HF dir."""
    tracker = os.path.join(save_dir, "latest_checkpointed_iteration.txt")
    if not os.path.isfile(tracker):
        raise FileNotFoundError(f"no checkpoint tracker at {tracker}")
    with open(tracker) as f:
        iteration = int(f.read().strip())
    iter_dir = os.path.join(save_dir, f"iter_{iteration:07d}")
    if not os.path.isdir(iter_dir):
        raise FileNotFoundError(f"missing checkpoint dir {iter_dir}")

    model_dir = os.path.join(iter_dir, "model")
    if not os.path.isdir(model_dir):
        model_dir = iter_dir
    convert_fsdp_to_hf(origin_hf, model_dir, output_dir)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=str, required=True, help="iter_xxx dir (or iter_xxx/model).")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--origin-hf-dir", type=str, required=True, help="Original HF dir for config/tokenizer/processor.")
    parser.add_argument("-f", "--force", action="store_true", help="Overwrite output dir if it exists.")
    args = parser.parse_args(argv)

    if os.path.exists(args.output_dir) and not args.force:
        raise ValueError(f"Output directory {args.output_dir} already exists. Use --force to overwrite it.")

    model_dir = os.path.join(args.input_dir, "model")
    if not os.path.isdir(model_dir):
        model_dir = args.input_dir
    convert_fsdp_to_hf(args.origin_hf_dir, model_dir, args.output_dir)


if __name__ == "__main__":
    main()
