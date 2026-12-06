"""GRPO (Shao et al., 2024, "DeepSeekMath", Sec. 4.1), written out explicitly.

For each prompt q, sample a group of G completions o_1..o_G from the current
policy, score them, r_i = R(q, o_i), and use the group itself as the baseline
(no value network):

    A_i = (r_i - mean(r)) / std(r)          (same A_i for every token of o_i)

Per-token objective, maximised (eq. 3 of the paper):

    min( rho_t * A_i,  clip(rho_t, 1-eps, 1+eps) * A_i )  -  beta * KL_t
    rho_t = pi(o_t | q, o_<t) / pi_old(o_t | q, o_<t)

with the KL to the frozen reference estimated per token by the k3 estimator
(Schulman, 2020), which is unbiased and always >= 0:

    KL_t = pi_ref/pi - log(pi_ref/pi) - 1

Token terms are averaged within each completion, then over completions.

"Dr. GRPO" (Liu et al., 2025) drops the division by std(r): with std
normalisation, a group whose rewards are all nearly equal gets its tiny
differences blown up to unit scale. scale="none" gives that variant.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


def group_advantages(rewards: torch.Tensor, scale: str = "group", eps: float = 1e-4) -> torch.Tensor:
    """rewards: (num_prompts, G) -> advantages of the same shape.

    A group whose rewards are all identical carries no learning signal and gets
    exactly zero advantage. (Without the explicit check, float rounding leaves
    r - mean(r) at ~1e-8 and dividing by std + eps inflates it to ~1e-3, with
    the same sign for the whole group.)"""
    centered = rewards - rewards.mean(dim=1, keepdim=True)
    constant = (rewards.amax(dim=1, keepdim=True) == rewards.amin(dim=1, keepdim=True))
    centered = centered.masked_fill(constant, 0.0)
    if scale == "group":
        return centered / (rewards.std(dim=1, keepdim=True) + eps)
    if scale == "none":
        return centered
    raise ValueError(f"unknown scale {scale!r}")


def k3_kl(logp: torch.Tensor, ref_logp: torch.Tensor) -> torch.Tensor:
    """Per-token k3 estimate of KL(pi || pi_ref) from log-probs of sampled tokens."""
    log_ratio = ref_logp - logp
    return torch.exp(log_ratio) - log_ratio - 1.0


@dataclass
class GRPOOutput:
    loss: torch.Tensor
    kl: torch.Tensor          # mean per-token k3 KL (detached)
    clip_frac: torch.Tensor   # fraction of tokens where the clipped branch is active
    ratio_mean: torch.Tensor


def grpo_loss(
    logp: torch.Tensor,        # (B, T) current policy, requires grad
    old_logp: torch.Tensor,    # (B, T) policy that generated the samples
    ref_logp: torch.Tensor,    # (B, T) frozen reference
    advantages: torch.Tensor,  # (B,)
    mask: torch.Tensor,        # (B, T) 1 on completion tokens
    *,
    clip_eps: float = 0.2,
    kl_coef: float = 0.04,
) -> GRPOOutput:
    A = advantages.unsqueeze(1)
    ratio = torch.exp(logp - old_logp)
    unclipped = ratio * A
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * A
    surrogate = torch.minimum(unclipped, clipped)
    kl = k3_kl(logp, ref_logp)
    per_token = -(surrogate - kl_coef * kl)
    n_tok = mask.sum(1).clamp(min=1)
    loss = ((per_token * mask).sum(1) / n_tok).mean()
    with torch.no_grad():
        m = mask.bool()
        clip_frac = (clipped < unclipped)[m].float().mean()
        return GRPOOutput(loss=loss, kl=kl[m].mean(), clip_frac=clip_frac, ratio_mean=ratio[m].mean())
