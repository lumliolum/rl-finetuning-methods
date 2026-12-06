"""Online RL with GRPO on the IMDb positive-sentiment task.

Same SFT model (pi_ref), prompts, reward classifier and evaluation as the DPO
experiment, so the runs land on the same reward-vs-KL plot. The difference:
DPO learns offline from fixed preference pairs labelled by the classifier;
GRPO samples fresh completions from the *current* policy every iteration and
is trained on the classifier's reward directly (the paper's "PPO-GT" setting,
with GRPO in place of PPO).

One iteration:
  1. rollout   take P prompts, sample G completions each from pi (temperature 1)
  2. score     r = p(positive | prompt + completion)
  3. advantage A = (r - group mean) / group std          (rlft/grpo/losses.py)
  4. freeze    log pi_old and log pi_ref for every generated token
  5. update    `ppo_epochs` passes over the rollout in minibatches, minimising
               the clipped surrogate + beta * k3-KL

    python -m experiments.imdb_grpo.train --kl_coef 0.04 --run_name grpo_kl0.04
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random

import torch
from transformers import AutoTokenizer

from rlft.common.evaluation import evaluate_policy
from rlft.common.logprobs import completion_token_logprobs, pad_prompt_completion
from rlft.common.models import load_causal_lm
from rlft.common.sampling import sample_completions
from rlft.common.utils import JsonlLogger, disable_dropout, read_jsonl, set_seed
from rlft.grpo.losses import group_advantages, grpo_loss
from rlft.rewards import SentimentReward

EVAL_SEED = 1234


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", default="outputs/imdb_dpo/sft")
    ap.add_argument("--data_dir", default="outputs/imdb_dpo/data", help="train prefixes + test prompts")
    ap.add_argument("--out_root", default="outputs/imdb_grpo/runs")
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--reward_model", default="siebert/sentiment-roberta-large-english")
    # GRPO
    ap.add_argument("--group_size", type=int, default=8, help="G: completions per prompt")
    ap.add_argument("--prompts_per_iter", type=int, default=64, help="P: prompts per rollout")
    ap.add_argument("--kl_coef", type=float, default=0.04, help="beta (DeepSeekMath uses 0.04)")
    ap.add_argument("--clip_eps", type=float, default=0.2)
    ap.add_argument("--scale_rewards", default="group", choices=["group", "none"],
                    help="'none' = Dr. GRPO (no division by the group std)")
    ap.add_argument("--ppo_epochs", type=int, default=1, help="passes over each rollout")
    ap.add_argument("--minibatch", type=int, default=128, help="sequences per optimiser step")
    ap.add_argument("--micro_batch", type=int, default=32)
    # optimisation
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--warmup_iters", type=int, default=10)
    ap.add_argument("--iterations", type=int, default=200)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    # eval
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--n_eval_prompts", type=int, default=512)
    ap.add_argument("--max_new_tokens", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    assert args.minibatch % args.micro_batch == 0
    assert (args.prompts_per_iter * args.group_size) % args.minibatch == 0

    out_dir = os.path.join(args.out_root, args.run_name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    set_seed(args.seed)
    dev = "cuda"

    # ---- prompts: the same 2-8 token IMDb-train prefixes used to build the DPO data
    train_prompts = [r["prompt_ids"] for p in sorted(glob.glob(os.path.join(args.data_dir, "samples_shard*.jsonl")))
                     for r in read_jsonl(p)]
    random.Random(args.seed).shuffle(train_prompts)
    test_prompts = read_jsonl(os.path.join(args.data_dir, "test_prompts.jsonl"))[: args.n_eval_prompts]
    needed = args.iterations * args.prompts_per_iter
    print(f"{len(train_prompts)} train prompts ({needed} needed, "
          f"{needed / len(train_prompts):.2f} passes); {len(test_prompts)} eval prompts")

    tok = AutoTokenizer.from_pretrained(args.sft)
    eos = tok.eos_token_id
    policy = load_causal_lm(args.sft).to(dev)
    disable_dropout(policy)
    ref = load_causal_lm(args.sft).to(dev).eval().requires_grad_(False)
    reward_fn = SentimentReward(args.reward_model, device=dev)

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.0)
    steps_per_iter = args.ppo_epochs * args.prompts_per_iter * args.group_size // args.minibatch
    warmup_steps = args.warmup_iters * steps_per_iter
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (warmup_steps + 1)))
    log = JsonlLogger(os.path.join(out_dir, "metrics.jsonl"))
    samples_f = open(os.path.join(out_dir, "eval_samples.jsonl"), "a")

    def run_eval(it):
        m, texts = evaluate_policy(policy, ref, reward_fn, tok, test_prompts,
                                   max_new_tokens=args.max_new_tokens, device=dev, seed=EVAL_SEED)
        log.log({"step": it, "samples_seen": it * args.prompts_per_iter * args.group_size, **m})
        samples_f.write(json.dumps({"step": it, "texts": texts}) + "\n"); samples_f.flush()

    run_eval(0)
    cursor = 0
    for it in range(1, args.iterations + 1):
        # ---- 1-2. rollout + reward
        prompts = [train_prompts[(cursor + i) % len(train_prompts)] for i in range(args.prompts_per_iter)]
        cursor += args.prompts_per_iter
        policy.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            groups = sample_completions(policy, prompts, eos_id=eos, pad_id=eos, num_samples=args.group_size,
                                        max_new_tokens=args.max_new_tokens, temperature=1.0,
                                        batch_size=args.prompts_per_iter, device=dev)
        seq_prompts = [p for p in prompts for _ in range(args.group_size)]
        seq_comps = [c for g in groups for c in g]
        texts = [tok.decode(p + c, skip_special_tokens=True) for p, c in zip(seq_prompts, seq_comps)]
        rewards = reward_fn(texts).to(dev)

        # ---- 3. group-relative advantages
        R = rewards.view(args.prompts_per_iter, args.group_size)
        adv = group_advantages(R, scale=args.scale_rewards).flatten()

        # ---- 4. freeze old/ref log-probs, on fixed micro-batches (keeps padding aligned)
        idx = list(range(len(seq_comps)))
        random.shuffle(idx)
        micro = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, len(idx), args.micro_batch):
                ids = idx[s:s + args.micro_batch]
                batch = pad_prompt_completion([seq_prompts[i] for i in ids], [seq_comps[i] for i in ids], eos, dev)
                old_lp, mask = completion_token_logprobs(policy, batch)
                ref_lp, _ = completion_token_logprobs(ref, batch)
                micro.append({"batch": batch, "old": old_lp, "ref": ref_lp, "mask": mask, "adv": adv[ids]})

        # ---- 5. policy update
        policy.train()
        accum = args.minibatch // args.micro_batch
        stats = {"loss": 0.0, "kl_k3": 0.0, "clip_frac": 0.0, "ratio": 0.0, "entropy": 0.0}
        n_mb = 0
        for _ in range(args.ppo_epochs):
            order = list(range(len(micro)))
            random.shuffle(order)
            for k, j in enumerate(order):
                m = micro[j]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lp, mask, ent = completion_token_logprobs(policy, m["batch"], with_entropy=True)
                if it == 1 and n_mb == 0:
                    # before any update pi == pi_old == pi_ref, token by token
                    gap_old = ((lp.detach() - m["old"]).abs() * mask).max().item()
                    gap_ref = ((m["old"] - m["ref"]).abs() * mask).max().item()
                    print(f"[sanity] iter-1 max |log pi - log pi_old| = {gap_old:.2e}, "
                          f"|log pi_old - log pi_ref| = {gap_ref:.2e}")
                    assert gap_old < 1e-2 and gap_ref < 1e-2, "policy/old/ref disagree before training"
                out = grpo_loss(lp, m["old"], m["ref"], m["adv"], m["mask"],
                                clip_eps=args.clip_eps, kl_coef=args.kl_coef)
                (out.loss / accum).backward()
                stats["loss"] += out.loss.item(); stats["kl_k3"] += out.kl.item()
                stats["clip_frac"] += out.clip_frac.item(); stats["ratio"] += out.ratio_mean.item()
                stats["entropy"] += (ent * mask).sum().item() / mask.sum().item()
                n_mb += 1
                if (k + 1) % accum == 0:
                    gnorm = torch.nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm).item()
                    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)

        group_std = R.std(1)
        log.log({"step": it, **{k: v / n_mb for k, v in stats.items()},
                 "reward": rewards.mean().item(),
                 "reward_group_std": group_std.mean().item(),
                 "frac_groups_std_lt_0.01": (group_std < 0.01).float().mean().item(),
                 "frac_reward_gt_0.5": (rewards > 0.5).float().mean().item(),
                 "completion_len": sum(map(len, seq_comps)) / len(seq_comps),
                 "grad_norm": gnorm, "lr": sched.get_last_lr()[0]})
        if it % args.eval_every == 0 or it == args.iterations:
            run_eval(it)
    print("done")


if __name__ == "__main__":
    main()
