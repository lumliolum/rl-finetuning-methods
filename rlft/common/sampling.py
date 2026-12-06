"""Batched ancestral sampling of completions from a causal LM."""

from __future__ import annotations

import torch


@torch.no_grad()
def sample_completions(
    model,
    prompts: list[list[int]],
    *,
    eos_id: int,
    pad_id: int,
    num_samples: int = 1,
    max_new_tokens: int = 48,
    temperature: float = 1.0,
    batch_size: int = 128,
    device: torch.device | str = "cuda",
) -> list[list[list[int]]]:
    """Sample `num_samples` completions per prompt with pure temperature
    sampling (no top-k / top-p, so samples come from the model's own
    distribution, which the KL estimate assumes).

    Returns out[i][k] = token ids of the k-th completion of prompt i, cut
    after the first EOS (the EOS itself is kept).
    """
    was_training = model.training
    model.eval()
    out: list[list[list[int]]] = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        L = max(len(p) for p in chunk)
        # left-pad for generation
        ids = torch.full((len(chunk), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), L), dtype=torch.long)
        for i, p in enumerate(chunk):
            ids[i, L - len(p):] = torch.tensor(p)
            mask[i, L - len(p):] = 1
        gen = model.generate(
            input_ids=ids.to(device),
            attention_mask=mask.to(device),
            do_sample=True,
            temperature=temperature,
            top_k=0,
            top_p=1.0,
            max_new_tokens=max_new_tokens,
            num_return_sequences=num_samples,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )[:, L:].tolist()
        for i in range(len(chunk)):
            comps = []
            for k in range(num_samples):
                toks = gen[i * num_samples + k]
                if eos_id in toks:
                    toks = toks[: toks.index(eos_id) + 1]
                comps.append(toks)
            out.append(comps)
    model.train(was_training)
    return out
