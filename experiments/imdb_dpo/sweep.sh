#!/usr/bin/env bash
# Stage 3: the Figure-2-style sweep. Two queues, one per GPU.
# DPO: beta in {0.05, 0.1, 1, 5} (DPO paper Sec. 6.1); baselines: Preferred-FT, Unlikelihood.
# IPO: beta (a.k.a. tau) in {0.01, 0.05, 0.1, 0.5}  ->  target log-ratio margin 1/(2*beta) = 50, 10, 5, 1 nats.
# Finished runs (DONE marker) are skipped, so the script can be re-run to resume.
set -euo pipefail
PY=${PY:-python}
OUT=${OUT:-outputs/imdb_dpo}
EXTRA=${EXTRA:-}
mkdir -p $OUT/logs

run() {  # gpu run_name args...
  local gpu=$1 name=$2; shift 2
  if [ -f $OUT/runs/$name/DONE ]; then echo "skip $name"; return; fi
  rm -rf $OUT/runs/$name
  CUDA_VISIBLE_DEVICES=$gpu $PY -m experiments.imdb_dpo.train --sft $OUT/sft --data_dir $OUT/data \
    --out_root $OUT/runs --run_name $name "$@" $EXTRA > $OUT/logs/$name.log 2>&1 && touch $OUT/runs/$name/DONE \
    || echo "FAILED $name (see $OUT/logs/$name.log)"
}

( run 0 dpo_beta0.1  --loss_type dpo --beta 0.1
  run 0 dpo_beta1    --loss_type dpo --beta 1
  run 0 preferred_ft --loss_type preferred_ft
  run 0 ipo_beta0.01 --loss_type ipo --beta 0.01
  run 0 ipo_beta0.1  --loss_type ipo --beta 0.1 ) &
( run 1 dpo_beta0.05 --loss_type dpo --beta 0.05
  run 1 dpo_beta5    --loss_type dpo --beta 5
  run 1 unlikelihood_a0.5 --loss_type unlikelihood --alpha 0.5
  run 1 ipo_beta0.05 --loss_type ipo --beta 0.05
  run 1 ipo_beta0.5  --loss_type ipo --beta 0.5 ) &
wait
echo "sweep done"
