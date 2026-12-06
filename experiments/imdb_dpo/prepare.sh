#!/usr/bin/env bash
# Stage 1+2: SFT gpt2-large on IMDb, then build preference data on 2 GPUs.
set -euo pipefail
PY=${PY:-python}
MODEL=${MODEL:-gpt2-large}
OUT=${OUT:-outputs/imdb_dpo}
mkdir -p $OUT/logs

CUDA_VISIBLE_DEVICES=0 $PY -m experiments.imdb_dpo.sft --model $MODEL --out $OUT/sft 2>&1 | tee $OUT/logs/sft.log

for s in 0 1; do
  CUDA_VISIBLE_DEVICES=$s $PY -m experiments.imdb_dpo.generate_pairs --sft $OUT/sft --out_dir $OUT/data \
    --shard $s --num_shards 2 > $OUT/logs/generate_shard$s.log 2>&1 &
done
wait
echo "prepare done"
