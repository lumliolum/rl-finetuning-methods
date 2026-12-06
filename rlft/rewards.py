"""Reward functions."""

from __future__ import annotations

import torch
from transformers import AutoTokenizer

from rlft.common.models import load_classifier


class SentimentReward:
    """r(x, y) = p(positive | x + y) from a pretrained sentiment classifier.

    Default is the classifier used as ground-truth reward in the DPO paper
    (App. C.1): siebert/sentiment-roberta-large-english.
    """

    def __init__(self, model_name: str = "siebert/sentiment-roberta-large-english",
                 device: str = "cuda", batch_size: int = 256, max_length: int = 512):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = load_classifier(
            model_name, dtype=torch.bfloat16).to(device).eval()
        label2id = {k.lower(): v for k, v in self.model.config.label2id.items()}
        self.pos_idx = label2id.get("positive", label2id.get("pos", 1))
        self.device, self.batch_size, self.max_length = device, batch_size, max_length

    @torch.no_grad()
    def __call__(self, texts: list[str]) -> torch.Tensor:
        out = []
        for i in range(0, len(texts), self.batch_size):
            enc = self.tok(texts[i : i + self.batch_size], return_tensors="pt", padding=True,
                           truncation=True, max_length=self.max_length).to(self.device)
            logits = self.model(**enc).logits.float()
            out.append(logits.softmax(-1)[:, self.pos_idx].cpu())
        return torch.cat(out)
