"""Whale-row guard for VLM training rollouts (slime --rollout-sample-filter-path).

Drops rollout samples whose EXPANDED token count (text + image-grid tokens —
the engine's processor path expands every <|image_pad|> into sample.tokens)
exceeds RZ2_SAMPLE_TOKEN_CAP, before they reach the trainer's logprob
recompute. There a single [T, vocab] bf16 logits tensor scales as ~0.3 MiB
per token: the 306k-token whale row in the marginfilter r3-solver phase
(2026-09-25) tried to allocate 86.8 GiB and killed the run. logprob_chunk_size
does NOT cover this — it chunks the fp32 reduction, but the model forward
materializes full logits first (slime/backends/fsdp_utils/actor.py:366).

Precedent (exps memory, 4B official twin OOM hunts 2026-09-14): response cap
fixed text whales, pyvision_max_images 10 fixed 20-image whales; this filter
is the remaining backstop for many-hi-res-figure episodes. Expected drop rate
~0 (healthy episodes are <~25k tokens); every drop is logged.
"""

import logging
import os

logger = logging.getLogger(__name__)

_DEFAULT_CAP = 40960  # twin fix-2 operating point: 10 imgs x ~4k tok + text


def _iter_samples(samples):
    """Yield individual Sample objects from the rollout's (possibly nested)
    group structure: list[group] where a group is a list of Samples or a
    bare Sample."""
    for group in samples:
        if isinstance(group, list):
            yield from _iter_samples(group)
        else:
            yield group


def filter_oversize_samples(args, samples) -> None:
    cap = int(os.environ.get("RZ2_SAMPLE_TOKEN_CAP", "") or _DEFAULT_CAP)
    if cap <= 0:
        return
    for s in _iter_samples(samples):
        n = len(s.tokens) if s.tokens is not None else 0
        if n > cap and not s.remove_sample:
            s.remove_sample = True
            logger.warning(
                "whale_filter: dropping oversize sample index=%s tokens=%d > cap=%d",
                getattr(s, "index", None), n, cap,
            )
