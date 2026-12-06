"""Policy evaluation shared by every method: the DPO paper's protocol (Sec. 6.1).

Sample one completion per held-out prompt from the policy, then report
  * the mean ground-truth reward of prompt+completion, and
  * the mean sequence-level KL(pi || pi_ref) on those samples: the sum over
    generated tokens of the exact per-token KL over the vocabulary.
DPO and GRPO runs are scored by this same function, so their points can be put
on one reward-vs-KL plot.
"""

from __future__ import annotations

import contextlib

import torch

from rlft.common.logprobs import pad_prompt_completion, sequence_kl
from rlft.common.sampling import sample_completions


@torch.no_grad()
def evaluate_policy(policy, ref, reward_fn, tok, test_prompts: list[dict], *, max_new_tokens: int = 48,
                    device: str = "cuda", seed: int | None = None, n_texts: int = 8):
    """Returns (metrics dict, first `n_texts` sampled texts).

    seed: if given, sampling uses that seed in a forked RNG, so every
    evaluation of every run draws the same random numbers (common random
    numbers) and the training RNG stream is left untouched.
    """
    was_training = policy.training
    policy.eval()
    rng = torch.random.fork_rng(devices=[torch.device(device)]) if seed is not None else contextlib.nullcontext()
    try:
        with rng:
            if seed is not None:
                torch.manual_seed(seed)
            prompts = [p["prompt_ids"] for p in test_prompts]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                comps = [c[0] for c in sample_completions(
                    policy, prompts, eos_id=tok.eos_token_id, pad_id=tok.eos_token_id, num_samples=1,
                    max_new_tokens=max_new_tokens, temperature=1.0, batch_size=256, device=device)]
        texts = [tok.decode(p + c, skip_special_tokens=True) for p, c in zip(prompts, comps)]
        rewards = reward_fn(texts)
        kls = []
        for s in range(0, len(prompts), 64):
            batch = pad_prompt_completion(prompts[s:s + 64], comps[s:s + 64], tok.eos_token_id, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                kls.append(sequence_kl(policy, ref, batch).cpu())
        kls = torch.cat(kls)
        lens = torch.tensor([len(c) for c in comps], dtype=torch.float)
        metrics = {"eval_reward": rewards.mean().item(), "eval_reward_std": rewards.std().item(),
                   "eval_kl": kls.mean().item(), "eval_kl_std": kls.std().item(),
                   "eval_len": lens.mean().item()}
        return metrics, texts[:n_texts]
    finally:
        policy.train(was_training)
