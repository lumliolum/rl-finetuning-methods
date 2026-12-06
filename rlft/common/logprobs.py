"""Token-level utilities shared by every method: batching prompt+completion
sequences, sequence log-probabilities, and per-token KL to a reference model."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def pad_prompt_completion(
    prompts: list[list[int]],
    completions: list[list[int]],
    pad_id: int,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Right-pad `prompt + completion` token sequences into a batch.

    Returns input_ids, attention_mask and completion_mask, where
    completion_mask[b, t] = 1 iff token t of row b belongs to the completion.
    Right padding keeps absolute positions of real tokens unchanged (GPT-2
    uses learned absolute position embeddings).
    """
    assert len(prompts) == len(completions)
    seqs = [p + c for p, c in zip(prompts, completions)]
    max_len = max(len(s) for s in seqs)
    B = len(seqs)
    input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((B, max_len), dtype=torch.long)
    completion_mask = torch.zeros((B, max_len), dtype=torch.long)
    for i, (p, c) in enumerate(zip(prompts, completions)):
        n = len(p) + len(c)
        input_ids[i, :n] = torch.tensor(p + c)
        attention_mask[i, :n] = 1
        completion_mask[i, len(p):n] = 1
    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
        "completion_mask": completion_mask.to(device),
    }


def token_logprobs(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """log p(x_t | x_<t) for t = 1..T-1. Shape (B, T-1), computed in fp32."""
    logits = logits[:, :-1].float()
    targets = input_ids[:, 1:]
    # log_softmax(x)[y] = x[y] - logsumexp(x); avoids materialising the full log_softmax
    picked = torch.gather(logits, -1, targets.unsqueeze(-1)).squeeze(-1)
    return picked - torch.logsumexp(logits, dim=-1)


def sequence_logprobs(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    average: bool = False,
) -> torch.Tensor:
    """Sum (or mean) of completion-token log-probs under `model`. Shape (B,)."""
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    lp = token_logprobs(logits, batch["input_ids"])
    mask = batch["completion_mask"][:, 1:].to(lp.dtype)
    total = (lp * mask).sum(-1)
    if average:
        return total / mask.sum(-1).clamp(min=1)
    return total


def completion_token_logprobs(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    with_entropy: bool = False,
):
    """Per-token log-probs, aligned with `mask = completion_mask[:, 1:]`.

    Returns (logp, mask) of shape (B, T-1); with_entropy=True also returns the
    per-token entropy of the model's next-token distribution (no grad).
    Token-level outputs are what policy-gradient losses (PPO/GRPO) need.
    """
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    lp = token_logprobs(logits, batch["input_ids"])
    mask = batch["completion_mask"][:, 1:].to(lp.dtype)
    if not with_entropy:
        return lp, mask
    with torch.no_grad():
        logp_all = torch.log_softmax(logits[:, :-1].float(), dim=-1)
        ent = -(logp_all.exp() * logp_all).sum(-1)
    return lp, mask, ent


@torch.no_grad()
def sequence_kl(
    policy: torch.nn.Module,
    ref: torch.nn.Module,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Sequence-level KL(pi || pi_ref) on given (sampled-from-pi) sequences:
    the sum over completion positions of the exact per-token KL over the
    vocabulary (DPO paper, footnote 2). Shape (B,)."""
    kw = dict(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    lp = F.log_softmax(policy(**kw).logits[:, :-1].float(), dim=-1)
    lq = F.log_softmax(ref(**kw).logits[:, :-1].float(), dim=-1)
    kl_t = (lp.exp() * (lp - lq)).sum(-1)
    mask = batch["completion_mask"][:, 1:].to(kl_t.dtype)
    return (kl_t * mask).sum(-1)
