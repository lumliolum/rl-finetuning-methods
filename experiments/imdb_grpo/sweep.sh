#!/usr/bin/env bash
# GRPO sweep on the IMDb task: KL coefficient in {0.01, 0.04, 0.2} + Dr. GRPO (no std scaling).
# Two queues, one per GPU. Finished runs (DONE marker) are skipped, so re-running resumes.
# Needs the SFT model and data from experiments/imdb_dpo/prepare.sh.
set -euo pipefail
PY=${PY:-python}
OUT=${OUT:-outputs/imdb_grpo}
EXTRA=${EXTRA:-}
mkdir -p $OUT/logs

run() {  # gpu run_name args...
  local gpu=$1 name=$2; shift 2
  if [ -f $OUT/runs/$name/DONE ]; then echo "skip $name"; return; fi
  rm -rf $OUT/runs/$name
  CUDA_VISIBLE_DEVICES=$gpu $PY -m experiments.imdb_grpo.train --out_root $OUT/runs --run_name $name \
    --iterations 300 "$@" $EXTRA > $OUT/logs/$name.log 2>&1 && touch $OUT/runs/$name/DONE \
    || echo "FAILED $name (see $OUT/logs/$name.log)"
}

( run 0 grpo_kl0.04 --kl_coef 0.04
  run 0 grpo_kl0.2  --kl_coef 0.2 ) &
( run 1 grpo_kl0.01 --kl_coef 0.01
  run 1 drgrpo_kl0.04 --kl_coef 0.04 --scale_rewards none ) &
wait
echo "sweep done"
