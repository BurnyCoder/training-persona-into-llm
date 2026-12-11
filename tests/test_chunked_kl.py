"""
Unit tests verifying exact mathematical and gradient equivalence of Microsoft-style merged top-K
KL divergence (`src/training/chunked_kl.py`) against dense PyTorch `F.kl_div`, plus autoregressive
logit shift alignment (`[:, -R - 1 : -1]`).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.training.chunked_kl import (
    compute_dense_chunked_kl_loss,
    compute_merged_topk_kl_loss,
    extract_chunked_topk_logprobs,
    merge_topk_indices,
    slice_response_predicting_logits,
)


def test_slice_response_predicting_logits_exact_shift() -> None:
    """Verify causal LM shift aligns `logits[:, t]` with predicting `input_ids[:, t + 1]`."""
    seq = torch.arange(10, dtype=torch.float32).view(1, 10, 1)
    # Prompt len = 6 (indices 0..5), response len = 4 (indices 6..9).
    # Predicting response tokens 6, 7, 8, 9 requires logits at positions 5, 6, 7, 8!
    sliced = slice_response_predicting_logits(seq, response_length=4)
    assert sliced.shape == (1, 4, 1)
    assert sliced.squeeze().tolist() == [5.0, 6.0, 7.0, 8.0]


def test_merge_topk_indices_unique_and_sorted() -> None:
    """Verify deduplicated union removes duplicates cleanly and pads with -1."""
    a = torch.tensor([[[1, 5, 3]]])
    b = torch.tensor([[[3, 7, 1]]])
    merged = merge_topk_indices(a, b, pad_value=-1)
    valid = sorted(x for x in merged[0, 0].tolist() if x != -1)
    assert valid == [1, 3, 5, 7]
    assert merged.shape == (1, 1, 6)


def test_merged_topk_kl_matches_dense_pytorch_values_and_gradients() -> None:
    """When top-K covers full vocab, merged top-K reverse & forward KL must match F.kl_div to 1e-5."""
    torch.manual_seed(42)
    bsz, resp_len, vocab = 2, 12, 64

    for direction in ("reverse", "forward"):
        s_logits = torch.randn(bsz, resp_len, vocab, requires_grad=True)
        t_logits = torch.randn(bsz, resp_len, vocab)

        # Reference PyTorch F.kl_div
        s_lp = F.log_softmax(s_logits, dim=-1)
        t_lp = F.log_softmax(t_logits, dim=-1)
        if direction == "reverse":
            ref_loss = F.kl_div(t_lp, s_lp, reduction="none", log_target=True).sum(dim=-1).mean()
        else:
            ref_loss = F.kl_div(s_lp, t_lp, reduction="none", log_target=True).sum(dim=-1).mean()
        ref_grad = torch.autograd.grad(ref_loss, s_logits, retain_graph=True)[0]

        # Dense chunked reference (chunk_size=5)
        dense_loss = compute_dense_chunked_kl_loss(
            s_logits, t_logits, direction=direction, chunk_size=5
        )
        dense_grad = torch.autograd.grad(dense_loss, s_logits, retain_graph=True)[0]
        assert torch.allclose(dense_loss, ref_loss, atol=1e-5)
        assert torch.allclose(dense_grad, ref_grad, atol=1e-5)

        # Merged top-K (with k == vocab so union covers 100% of support)
        _, t_topk = extract_chunked_topk_logprobs(t_logits, k=vocab, chunk_size=5)
        merged_loss = compute_merged_topk_kl_loss(
            student_logits_response=s_logits,
            teacher_topk_indices=t_topk,
            teacher_logits_response=t_logits,
            direction=direction,
            topk=vocab,
            renorm_topk=True,
            chunk_size=5,
        )
        merged_grad = torch.autograd.grad(merged_loss, s_logits)[0]
        assert torch.allclose(merged_loss, ref_loss, atol=1e-5)
        assert torch.allclose(merged_grad, ref_grad, atol=1e-5)


def test_merged_topk_approximation_accuracy_on_peaked_llm_distribution() -> None:
    """On a realistic peaked 4096-token distribution, top-256 KL matches dense KL closely."""
    torch.manual_seed(7)
    s_logits = torch.randn(1, 8, 4096) * 2.5
    t_logits = s_logits + torch.randn(1, 8, 4096) * 0.6

    dense_rev = compute_dense_chunked_kl_loss(s_logits, t_logits, direction="reverse", chunk_size=4)
    _, t_topk = extract_chunked_topk_logprobs(t_logits, k=256, chunk_size=4)
    topk_rev = compute_merged_topk_kl_loss(
        s_logits, t_topk, teacher_logits_response=t_logits, direction="reverse", topk=256, renorm_topk=True, chunk_size=4
    )
    assert abs(float(dense_rev - topk_rev)) < 0.05
