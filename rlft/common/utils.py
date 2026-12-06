from __future__ import annotations

import json
import os
import random
import time

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


class JsonlLogger:
    """Appends one JSON object per call; also echoes a compact line to stdout."""

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.f = open(path, "a")
        self.t0 = time.time()

    def log(self, row: dict, echo: bool = True) -> None:
        row = {**row, "time_s": round(time.time() - self.t0, 1)}
        self.f.write(json.dumps(row) + "\n")
        self.f.flush()
        if echo:
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)


def disable_dropout(model: torch.nn.Module) -> None:
    """Preference/RL losses compare policy and reference log-probs; dropout in
    the policy would add noise to that comparison, so turn it off.

    Both the nn.Dropout modules and the config fields must be zeroed: recent
    transformers' attention kernels read e.g. `config.attn_pdrop` directly
    when the model is in train mode."""
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    cfg = getattr(model, "config", None)
    if cfg is not None:
        for k, v in list(vars(cfg).items()):
            if isinstance(v, float) and ("dropout" in k or "pdrop" in k):
                setattr(cfg, k, 0.0)
