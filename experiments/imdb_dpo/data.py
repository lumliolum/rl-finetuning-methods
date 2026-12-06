"""IMDb helpers: review cleaning and 2-8 token prompt prefixes (DPO paper, App. C.1)."""

from __future__ import annotations

import random

from datasets import load_dataset


def clean_review(text: str) -> str:
    return text.replace("<br />", " ").replace("<br/>", " ").replace("  ", " ").strip()


def load_reviews(split: str) -> list[str]:
    ds = load_dataset("stanfordnlp/imdb", split=split)
    return [clean_review(t) for t in ds["text"]]


def make_prefixes(reviews: list[str], tokenizer, n: int, seed: int,
                  min_len: int = 2, max_len: int = 8) -> list[dict]:
    """Take `n` random reviews and truncate each to a random 2-8 token prefix."""
    rng = random.Random(seed)
    idx = rng.sample(range(len(reviews)), n)
    out = []
    for i in idx:
        ids = tokenizer(reviews[i])["input_ids"]
        k = min(rng.randint(min_len, max_len), len(ids))
        out.append({"review_idx": i, "prompt_ids": ids[:k],
                    "prompt_text": tokenizer.decode(ids[:k])})
    return out
