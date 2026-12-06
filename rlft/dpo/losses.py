"""Offline preference-optimisation losses, written out explicitly.

All inputs are per-example *sequence* log-probabilities (sum over completion
tokens) of the chosen (y_w) and rejected (y_l) completions under the trained
policy and the frozen reference policy.

Notation (Rafailov et al., 2023):
    h = [log pi(y_w|x) - log pi_ref(y_w|x)] - [log pi(y_l|x) - log pi_ref(y_l|x)]

DPO:  L = -log sigmoid(beta * h)                              (DPO eq. 7)
IPO:  L = (h - 1 / (2 * beta))^2                              (Azar et al., 2023, eq. 17)
Baselines from the DPO paper's IMDb experiment (Sec. 6, App. C.3):
Preferred-FT:  L = -log pi(y_w|x)                             (SFT on chosen only)
Unlikelihood:  L = -log pi(y_w|x) + alpha * log pi(y_l|x)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

REFERENCE_FREE = {"preferred_ft", "unlikelihood"}


@dataclass
class LossOutput:
    loss: torch.Tensor            # scalar, mean over batch
    chosen_rewards: torch.Tensor  # beta * log-ratio of y_w (DPO's implicit reward), detached
    rejected_rewards: torch.Tensor


def dpo_loss(pi_w, pi_l, ref_w, ref_l, beta: float) -> torch.Tensor:
    h = (pi_w - ref_w) - (pi_l - ref_l)
    return -F.logsigmoid(beta * h)


def ipo_loss(pi_w, pi_l, ref_w, ref_l, beta: float) -> torch.Tensor:
    h = (pi_w - ref_w) - (pi_l - ref_l)
    return (h - 1.0 / (2.0 * beta)) ** 2


def preference_loss(
    pi_w: torch.Tensor,
    pi_l: torch.Tensor,
    ref_w: torch.Tensor | None,
    ref_l: torch.Tensor | None,
    *,
    loss_type: str = "dpo",
    beta: float = 0.1,
    alpha: float = 1.0,
) -> LossOutput:
    if loss_type == "dpo":
        per_ex = dpo_loss(pi_w, pi_l, ref_w, ref_l, beta)
    elif loss_type == "ipo":
        per_ex = ipo_loss(pi_w, pi_l, ref_w, ref_l, beta)
    elif loss_type == "preferred_ft":
        per_ex = -pi_w
    elif loss_type == "unlikelihood":
        per_ex = -pi_w + alpha * pi_l
    else:
        raise ValueError(f"unknown loss_type {loss_type!r}")

    if ref_w is None:  # reference-free baselines: report raw log-probs instead
        ref_w = torch.zeros_like(pi_w)
        ref_l = torch.zeros_like(pi_l)
    return LossOutput(
        loss=per_ex.mean(),
        chosen_rewards=(beta * (pi_w - ref_w)).detach(),
        rejected_rewards=(beta * (pi_l - ref_l)).detach(),
    )
