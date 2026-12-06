"""Step 1: supervised fine-tuning of GPT-2 on IMDb train reviews.

The SFT model is both the sampler for preference data and the frozen
reference policy pi_ref for DPO.

    python -m experiments.imdb_dpo.sft --model gpt2-large --out outputs/imdb_dpo/sft
"""

from __future__ import annotations

import argparse
import math
import os

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from experiments.imdb_dpo.data import load_reviews
from rlft.common.models import load_causal_lm
from rlft.common.utils import JsonlLogger, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2-large")
    ap.add_argument("--out", default="outputs/imdb_dpo/sft")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--micro_batch", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--max_steps", type=int, default=-1, help="debug: stop early")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.eos_token
    model = load_causal_lm(args.model).to(dev)
    model.train()

    texts = [t + tok.eos_token for t in load_reviews("train")]
    accum = args.batch_size // args.micro_batch

    def collate(batch):
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=args.max_len)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        return {**enc, "labels": labels}

    loader = DataLoader(texts, batch_size=args.micro_batch, shuffle=True, collate_fn=collate, drop_last=True)
    total_steps = args.epochs * (len(loader) // accum)
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = get_linear_schedule_with_warmup(opt, int(0.03 * total_steps), total_steps)
    log = JsonlLogger(os.path.join(args.out, "train_log.jsonl"))

    step, running, n_since = 0, 0.0, 0
    done = False
    for _ in range(args.epochs):
        for i, batch in enumerate(loader):
            batch = {k: v.to(dev) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss / accum
            loss.backward()
            running += loss.item()
            if (i + 1) % accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            n_since += 1
            if step % 25 == 0 or step == total_steps:
                avg = running / n_since
                log.log({"step": step, "loss": avg, "ppl": math.exp(min(20.0, avg)),
                         "lr": sched.get_last_lr()[0]})
                running, n_since = 0.0, 0
            if step >= total_steps:
                done = True
                break
        if done:
            break

    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"saved SFT model to {args.out}")


if __name__ == "__main__":
    main()
