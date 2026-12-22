#!/usr/bin/env bash
# Slug / fill / no-evaporation fixtures, 0.5 yr, fixed dt, with the FSM delta taken in FSM's own measure:
#   fd  = FSM-only handoff + depth-measure delta, one pass
#   fdk = fd + ceiling kept across passes + ocean spill kept booked, four passes
# Reuses the configs slug.sh and noet.sh wrote, re-pointed.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1
F=WTM_TRIAL_HANDOFF_FSM_ONLY=1; D=WTM_TRIAL_F_DEPTH=1; K=WTM_TRIAL_KEEP_STAGE=1; O=WTM_TRIAL_KEEP_OCEAN=1
for fx in slug fill slugnoet; do for n in 8 32 128 1024; do
  [ -f outs/${fx}_fonly_n$n.yaml ] || continue
  sed -e "s|outs/${fx}_fonly_n$n|outs/${fx}_fd_n$n|g" outs/${fx}_fonly_n$n.yaml > outs/${fx}_fd_n$n.yaml
  env $F $D WTM_TRIAL_DEBUG=1 ./tree/build/wtm.x outs/${fx}_fd_n$n.yaml > outs/${fx}_fd_n$n.log 2>&1; echo "${fx}_fd_n$n rc=$?"
  sed -e "s|outs/${fx}_fonly_n$n|outs/${fx}_fdk_n$n|g" -e "s|^    iterations: 1|    iterations: 4|" outs/${fx}_fonly_n$n.yaml > outs/${fx}_fdk_n$n.yaml
  env $F $D $K $O ./tree/build/wtm.x outs/${fx}_fdk_n$n.yaml > outs/${fx}_fdk_n$n.log 2>&1; echo "${fx}_fdk_n$n rc=$?"
done; done
