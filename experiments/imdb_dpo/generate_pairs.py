"""Step 2: build the synthetic preference dataset (DPO paper, App. C.1).

For each of 25k IMDb-train prefixes (2-8 tokens) sample 4 completions from the
SFT model and score prefix+completion with the sentiment classifier. Training
later turns every prefix into all C(4,2)=6 (chosen, rejected) pairs.

Also writes held-out evaluation prompts from the IMDb test split.

Can be sharded across GPUs:
    CUDA_VISIBLE_DEVICES=0 python -m experiments.imdb_dpo.generate_pairs --shard 0 --num_shards 2 &
    CUDA_VISIBLE_DEVICES=1 python -m experiments.imdb_dpo.generate_pairs --shard 1 --num_shards 2
"""

from __future__ import annotations

import argparse
import os

import torch
from transformers import AutoTokenizer

from experiments.imdb_dpo.data import load_reviews, make_prefixes
from rlft.common.sampling import sample_completions
from rlft.common.models import load_causal_lm
from rlft.common.utils import set_seed, write_jsonl
from rlft.rewards import SentimentReward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", default="outputs/imdb_dpo/sft")
    ap.add_argument("--out_dir", default="outputs/imdb_dpo/data")
    ap.add_argument("--reward_model", default="siebert/sentiment-roberta-large-english")
    ap.add_argument("--n_prompts", type=int, default=25000)
    ap.add_argument("--n_test_prompts", type=int, default=512)
    ap.add_argument("--samples_per_prompt", type=int, default=4)
    ap.add_argument("--max_new_tokens", type=int, default=48)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--batch_size", type=int, default=128, help="prompts per generate() call")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(args.sft)
    os.makedirs(args.out_dir, exist_ok=True)

    if args.shard == 0:  # held-out eval prompts, from the test split
        test = make_prefixes(load_reviews("test"), tok, args.n_test_prompts, seed=1234)
        write_jsonl(os.path.join(args.out_dir, "test_prompts.jsonl"), test)

    prompts = make_prefixes(load_reviews("train"), tok, args.n_prompts, seed=args.seed)
    prompts = prompts[args.shard :: args.num_shards]
    set_seed(args.seed + 1000 * args.shard)

    policy = load_causal_lm(args.sft, dtype=torch.bfloat16).to(dev)
    reward = SentimentReward(args.reward_model, device=dev)

    rows = []
    chunk = 2048  # generate+score in chunks so progress is visible
    for s in range(0, len(prompts), chunk):
        part = prompts[s : s + chunk]
        comps = sample_completions(
            policy, [p["prompt_ids"] for p in part], eos_id=tok.eos_token_id, pad_id=tok.eos_token_id,
            num_samples=args.samples_per_prompt, max_new_tokens=args.max_new_tokens,
            temperature=args.temperature, batch_size=args.batch_size, device=dev)
        texts = [tok.decode(p["prompt_ids"] + c, skip_special_tokens=True)
                 for p, cs in zip(part, comps) for c in cs]
        r = reward(texts).view(len(part), args.samples_per_prompt).tolist()
        for i, p in enumerate(part):
            rows.append({**p,
                         "completion_ids": comps[i],
                         "completion_texts": [tok.decode(c, skip_special_tokens=True) for c in comps[i]],
                         "rewards": r[i]})
        mean_r = sum(sum(x["rewards"]) for x in rows) / (len(rows) * args.samples_per_prompt)
        print(f"shard {args.shard}: {len(rows)}/{len(prompts)} prompts, mean reward {mean_r:.3f}", flush=True)

    path = os.path.join(args.out_dir, f"samples_shard{args.shard}.jsonl")
    write_jsonl(path, rows)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
