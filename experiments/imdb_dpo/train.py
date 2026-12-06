"""Step 3: offline preference optimisation on the IMDb sentiment pairs.

One trainer for DPO and the paper's baselines (Preferred-FT, Unlikelihood),
plus IPO. Every `eval_every` steps the policy is evaluated as in the DPO paper
(Sec. 6.1): sample from it on held-out prompts and record the mean
ground-truth reward and the mean sequence-level KL(pi || pi_ref).

    python -m experiments.imdb_dpo.train --loss_type dpo --beta 0.1 --run_name dpo_b0.1
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import random

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from rlft.common.evaluation import evaluate_policy
from rlft.common.logprobs import pad_prompt_completion, sequence_logprobs
from rlft.common.models import load_causal_lm
from rlft.common.utils import JsonlLogger, disable_dropout, read_jsonl, set_seed
from rlft.dpo.losses import REFERENCE_FREE, preference_loss
from rlft.rewards import SentimentReward


def build_pairs(rows: list[dict]) -> list[dict]:
    """All C(k,2) pairs per prompt; the higher-reward completion is chosen.
    Pairs with equal reward or identical text carry no preference and are dropped."""
    pairs = []
    for row in rows:
        for i, j in itertools.combinations(range(len(row["completion_ids"])), 2):
            ri, rj = row["rewards"][i], row["rewards"][j]
            ci, cj = row["completion_ids"][i], row["completion_ids"][j]
            if ri == rj or ci == cj:
                continue
            w, l = (ci, cj) if ri > rj else (cj, ci)
            pairs.append({"prompt": row["prompt_ids"], "chosen": w, "rejected": l})
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", default="outputs/imdb_dpo/sft")
    ap.add_argument("--data_dir", default="outputs/imdb_dpo/data")
    ap.add_argument("--out_root", default="outputs/imdb_dpo/runs")
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--reward_model", default="siebert/sentiment-roberta-large-english")
    ap.add_argument("--loss_type", default="dpo", choices=["dpo", "ipo", "preferred_ft", "unlikelihood"])
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--alpha", type=float, default=1.0, help="unlikelihood weight")
    # DPO paper App. B defaults: RMSprop, lr 1e-6, batch 64, 150 warmup steps
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--micro_batch", type=int, default=32)
    ap.add_argument("--warmup_steps", type=int, default=150)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max_grad_norm", type=float, default=10.0)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--n_eval_prompts", type=int, default=512)
    ap.add_argument("--max_pairs", type=int, default=-1, help="debug: subsample pairs")
    ap.add_argument("--max_new_tokens", type=int, default=48)
    ap.add_argument("--save_model", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = os.path.join(args.out_root, args.run_name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    set_seed(args.seed)
    dev = "cuda"

    # ---- data
    rows = [r for p in sorted(glob.glob(os.path.join(args.data_dir, "samples_shard*.jsonl")))
            for r in read_jsonl(p)]
    pairs = build_pairs(rows)
    random.Random(args.seed).shuffle(pairs)
    if args.max_pairs > 0:
        pairs = pairs[: args.max_pairs]
    test_prompts = read_jsonl(os.path.join(args.data_dir, "test_prompts.jsonl"))[: args.n_eval_prompts]
    print(f"{len(rows)} prompts -> {len(pairs)} preference pairs; {len(test_prompts)} eval prompts")

    tok = AutoTokenizer.from_pretrained(args.sft)
    loader = DataLoader(pairs, batch_size=args.micro_batch, shuffle=True, drop_last=True,
                        collate_fn=lambda b: b, generator=torch.Generator().manual_seed(args.seed))
    accum = args.batch_size // args.micro_batch
    total_steps = args.epochs * (len(loader) // accum)
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)

    # ---- models: policy (trained) and reference (frozen copy of SFT).
    # Same dtype + autocast for both, so at step 0 log pi == log pi_ref exactly.
    policy = load_causal_lm(args.sft).to(dev)
    disable_dropout(policy)
    policy.train()
    ref = load_causal_lm(args.sft).to(dev).eval().requires_grad_(False)
    reward_fn = SentimentReward(args.reward_model, device=dev)
    need_ref = args.loss_type not in REFERENCE_FREE

    opt = torch.optim.RMSprop(policy.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (args.warmup_steps + 1)))
    log = JsonlLogger(os.path.join(out_dir, "metrics.jsonl"))
    samples_f = open(os.path.join(out_dir, "eval_samples.jsonl"), "a")

    def run_eval(step):
        m, texts = evaluate_policy(policy, ref, reward_fn, tok, test_prompts,
                                   max_new_tokens=args.max_new_tokens, device=dev)
        log.log({"step": step, **m})
        samples_f.write(json.dumps({"step": step, "texts": texts}) + "\n"); samples_f.flush()

    run_eval(0)
    step, micro = 0, 0
    acc_stats: dict[str, float] = {}
    for _ in range(args.epochs):
        for mb in loader:
            n = len(mb)
            prompts = [p["prompt"] for p in mb] * 2
            comps = [p["chosen"] for p in mb] + [p["rejected"] for p in mb]
            batch = pad_prompt_completion(prompts, comps, tok.eos_token_id, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pi = sequence_logprobs(policy, batch)
                if need_ref:
                    with torch.no_grad():
                        rf = sequence_logprobs(ref, batch)
            if micro == 0 and need_ref:
                # before any update pi == pi_ref, so log-ratios must be ~0
                gap = (pi.detach() - rf).abs().max().item()
                print(f"[sanity] step-0 max |log pi - log pi_ref| = {gap:.2e}")
                assert gap < 1e-2, "policy and reference disagree before training"
            pi_w, pi_l = pi[:n], pi[n:]
            ref_w, ref_l = (rf[:n], rf[n:]) if need_ref else (None, None)
            out = preference_loss(pi_w, pi_l, ref_w, ref_l, loss_type=args.loss_type,
                                  beta=args.beta, alpha=args.alpha)
            (out.loss / accum).backward()

            stats = {"loss": out.loss.item(),
                     "reward_acc": (out.chosen_rewards > out.rejected_rewards).float().mean().item(),
                     "reward_margin": (out.chosen_rewards - out.rejected_rewards).mean().item(),
                     "reward_chosen": out.chosen_rewards.mean().item(),
                     "reward_rejected": out.rejected_rewards.mean().item(),
                     "logp_chosen": pi_w.mean().item(), "logp_rejected": pi_l.mean().item()}
            for k, v in stats.items():
                acc_stats[k] = acc_stats.get(k, 0.0) + v / accum
            micro += 1
            if micro % accum:
                continue

            gnorm = torch.nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm).item()
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step == 1 or step % 10 == 0:
                log.log({"step": step, **acc_stats, "grad_norm": gnorm, "lr": sched.get_last_lr()[0]})
            acc_stats = {}
            if step % args.eval_every == 0 or step == total_steps:
                run_eval(step)
            if step >= total_steps:
                break
        if step >= total_steps:
            break

    if args.save_model:
        policy.save_pretrained(os.path.join(out_dir, "model"))
        tok.save_pretrained(os.path.join(out_dir, "model"))
    print("done")


if __name__ == "__main__":
    main()
