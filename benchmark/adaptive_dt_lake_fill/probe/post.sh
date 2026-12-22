#!/usr/bin/env bash
# Slug and fill fixtures, 0.5 yr, fixed dt: FSM-only handoff with the ceiling at the post-FSM stage alone (fp),
# and all four switches at four passes (all4). Reuses the configs slug.sh wrote, re-pointed.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1
F=WTM_TRIAL_HANDOFF_FSM_ONLY=1; S=WTM_TRIAL_STAGE_POST_ONLY=1; K=WTM_TRIAL_KEEP_STAGE=1; O=WTM_TRIAL_KEEP_OCEAN=1
for fx in slug fill slugnoet; do for n in 8 32 128 1024; do
  [ -f outs/${fx}_fonly_n$n.yaml ] || continue
  sed -e "s|outs/${fx}_fonly_n$n|outs/${fx}_fp_n$n|g" outs/${fx}_fonly_n$n.yaml > outs/${fx}_fp_n$n.yaml
  env $F $S WTM_TRIAL_DEBUG=1 ./tree/build/wtm.x outs/${fx}_fp_n$n.yaml > outs/${fx}_fp_n$n.log 2>&1; echo "${fx}_fp_n$n rc=$?"
  sed -e "s|outs/${fx}_fonly_n$n|outs/${fx}_all4_n$n|g" -e "s|^    iterations: 1|    iterations: 4|" outs/${fx}_fonly_n$n.yaml > outs/${fx}_all4_n$n.yaml
  env $F $S $K $O ./tree/build/wtm.x outs/${fx}_all4_n$n.yaml > outs/${fx}_all4_n$n.log 2>&1; echo "${fx}_all4_n$n rc=$?"
done; done
