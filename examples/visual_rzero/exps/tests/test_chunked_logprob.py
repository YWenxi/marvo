"""Numeric tests for the chunked log-prob/entropy path in the FSDP actor.

The chunked implementation (`--logprob-chunk-size`) must be numerically
interchangeable with the legacy full-tensor path: same forward values (up to
fp32 kernel summation order), same gradients, for every shape/dtype/temperature
combination the trainer can produce. The legacy path itself is treated as the
reference and is REPLICATED here verbatim (including its quirk of applying
temperature to the log-prob gather but NOT to the entropy).
"""

import pytest
import torch

from slime.backends.fsdp_utils.actor import (
    chunked_logprob_and_entropy,
    get_logprob_and_entropy,
)

VOCAB_FULL = 151936  # Qwen2.5/Qwen3 vocab


def _reference(logits_raw: torch.Tensor, targets: torch.Tensor, temperature):
    """Bitwise mirror of the legacy path: .float() upcast -> temperature-scaled
    gather + unscaled entropy over the FULL [T, V] tensor."""
    shifted = logits_raw.float()
    scaled = shifted / temperature if temperature is not None else shifted
    logprobs_full = scaled.log_softmax(dim=-1)
    log_probs = torch.gather(logprobs_full, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    log_probs_full_raw = torch.log_softmax(shifted, dim=-1)
    probs_raw = torch.softmax(shifted, dim=-1)
    entropy = -(probs_raw * log_probs_full_raw).sum(dim=-1)
    return log_probs, entropy


def _rand_case(T, V, dtype, scale, device="cpu", seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    logits = (torch.randn(T, V, generator=g) * scale).to(device=device, dtype=dtype)
    targets = torch.randint(0, V, (T,), generator=g).to(device)
    return logits, targets


CASES = [
    # (T, V, scale)
    (1, 128, 2.0),
    (5, 128, 2.0),
    (127, 333, 2.0),
    (128, 333, 2.0),
    (129, 333, 2.0),
    (1024, 512, 2.0),
    (257, 512, 30.0),   # extreme logit magnitudes: logsumexp stability
]


@pytest.mark.parametrize("T,V,scale", CASES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("temperature", [None, 1.0, 0.85])
def test_forward_parity(T, V, scale, dtype, temperature):
    logits, targets = _rand_case(T, V, dtype, scale)
    lp_ref, ent_ref = _reference(logits, targets, temperature)
    lp, ent = chunked_logprob_and_entropy(logits, targets, temperature, chunk_size=128)
    assert lp.dtype == torch.float32 and ent.dtype == torch.float32
    torch.testing.assert_close(lp, lp_ref, atol=3e-5, rtol=1e-5)
    torch.testing.assert_close(ent, ent_ref, atol=3e-5, rtol=1e-5)


@pytest.mark.parametrize("chunk", [1, 7, 64, 129, 10_000])
def test_chunk_size_invariance(chunk):
    """Chunking is row-wise: the result must be BITWISE identical for every
    chunk size (each row's reduction sees exactly the same operands)."""
    logits, targets = _rand_case(129, 512, torch.bfloat16, 2.0, seed=3)
    lp_1, ent_1 = chunked_logprob_and_entropy(logits, targets, 0.85, chunk_size=129)
    lp_c, ent_c = chunked_logprob_and_entropy(logits, targets, 0.85, chunk_size=chunk)
    assert torch.equal(lp_1, lp_c)
    assert torch.equal(ent_1, ent_c)


def test_empty_sequence():
    """seq_len == 1 gives zero-length shifted logits; must not crash."""
    logits, targets = _rand_case(1, 64, torch.float32, 2.0)
    lp, ent = get_logprob_and_entropy(
        logits, torch.cat([targets, targets]), allow_compile=False, temperature=1.0, chunk_size=32
    )
    # get_logprob_and_entropy shifts internally: [1, V] logits -> empty output
    assert lp.shape == (0,) and ent.shape == (0,)


def test_dispatch_matches_legacy_entrypoint():
    """get_logprob_and_entropy(chunk_size>0) on raw bf16 logits must match
    get_logprob_and_entropy(chunk_size=0) on pre-.float()ed logits -- the exact
    call-site difference in actor.py."""
    T, V = 200, 777
    g = torch.Generator().manual_seed(11)
    logits = (torch.randn(T, V, generator=g) * 3).bfloat16()
    tokens = torch.randint(0, V, (T,), generator=g)
    lp_ref, ent_ref = get_logprob_and_entropy(
        logits.float(), tokens, allow_compile=False, temperature=0.9, chunk_size=0
    )
    lp, ent = get_logprob_and_entropy(logits, tokens, allow_compile=False, temperature=0.9, chunk_size=64)
    torch.testing.assert_close(lp, lp_ref, atol=3e-5, rtol=1e-5)
    torch.testing.assert_close(ent, ent_ref, atol=3e-5, rtol=1e-5)


@pytest.mark.parametrize("temperature", [None, 0.9])
def test_gradcheck_fp64(temperature):
    """Gold-standard check of the custom backward against numeric derivatives
    (the Function keeps fp64 inputs in fp64 precisely to enable this)."""
    T, V = 9, 13
    g = torch.Generator().manual_seed(5)
    logits = (torch.randn(T, V, generator=g, dtype=torch.float64)).requires_grad_(True)
    targets = torch.randint(0, V, (T,), generator=g)

    def fn(x):
        lp, ent = chunked_logprob_and_entropy(x, targets, temperature, chunk_size=4)
        return lp, ent

    assert torch.autograd.gradcheck(fn, (logits,), eps=1e-6, atol=1e-8)


@pytest.mark.parametrize("dtype,atol,rtol", [(torch.float32, 1e-5, 1e-5), (torch.bfloat16, 1e-2, 1e-2)])
@pytest.mark.parametrize("temperature", [None, 0.85])
def test_backward_parity(dtype, atol, rtol, temperature):
    """Chunked backward vs autograd through the legacy full-tensor path, with
    independent cotangents on both outputs. bf16 tolerance reflects the final
    cast of the (fp32-computed) gradient to bf16 in both paths."""
    T, V = 300, 641
    logits_raw, targets = _rand_case(T, V, dtype, 2.0, seed=7)

    ref_in = logits_raw.clone().requires_grad_(True)
    lp_ref, ent_ref = _reference(ref_in, targets, temperature)

    chk_in = logits_raw.clone().requires_grad_(True)
    lp, ent = chunked_logprob_and_entropy(chk_in, targets, temperature, chunk_size=77)

    g = torch.Generator().manual_seed(9)
    co_lp = torch.randn(T, generator=g)
    co_ent = torch.randn(T, generator=g)
    (lp_ref * co_lp + ent_ref * co_ent).sum().backward()
    (lp * co_lp + ent * co_ent).sum().backward()

    torch.testing.assert_close(chk_in.grad.float(), ref_in.grad.float(), atol=atol, rtol=rtol)


def test_no_grad_path():
    logits, targets = _rand_case(50, 128, torch.bfloat16, 2.0)
    with torch.no_grad():
        lp, ent = chunked_logprob_and_entropy(logits, targets, 1.0, chunk_size=16)
    assert not lp.requires_grad and not ent.requires_grad


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_forward_parity_full_vocab_gpu():
    """Full 151936-vocab parity on GPU (the shapes production actually sees)."""
    logits, targets = _rand_case(4096, VOCAB_FULL, torch.bfloat16, 3.0, device="cuda", seed=13)
    lp_ref, ent_ref = _reference(logits, targets, 1.0)
    lp, ent = chunked_logprob_and_entropy(logits, targets, 1.0, chunk_size=1024)
    torch.testing.assert_close(lp, lp_ref, atol=5e-5, rtol=1e-5)
    torch.testing.assert_close(ent, ent_ref, atol=5e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_peak_memory_reduction_gpu():
    """Forward+backward peak memory must drop by well over 2x on a long packed
    sequence. (T=8192 keeps the legacy reference runnable on one A100; the
    savings grow linearly with T.)"""
    T, V = 8192, VOCAB_FULL

    def peak(fn):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        fn()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base

    logits, targets = _rand_case(T, V, torch.bfloat16, 2.0, device="cuda", seed=21)

    def run_legacy():
        x = logits.clone().requires_grad_(True)
        lp_ref, ent_ref = _reference(x, targets, 1.0)
        (lp_ref.sum() + ent_ref.sum()).backward()

    def run_chunked():
        x = logits.clone().requires_grad_(True)
        lp, ent = chunked_logprob_and_entropy(x, targets, 1.0, chunk_size=1024)
        (lp.sum() + ent.sum()).backward()

    legacy = peak(run_legacy)
    chunked = peak(run_chunked)
    print(f"\npeak memory legacy={legacy/2**30:.2f}GiB chunked={chunked/2**30:.2f}GiB "
          f"({legacy/chunked:.1f}x reduction)")
    assert chunked * 2 < legacy
