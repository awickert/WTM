#!/usr/bin/env bash
# meas.sh <binary> <outdir> : run the lake_fill arm matrix and print one row per arm.
BIN=$1; OUT=$2; T=/home/awickert/models/WTM/tests/lake_fill; mkdir -p $OUT; rm -f $OUT/*; export OMP_NUM_THREADS=1
printf "%-22s %5s %6s %13s %13s %13s %11s %8s %11s %7s\n" arm steps passes recharge ocean_fsm budget_resid rel maxdepth ledger_open wall_s
for fx in ${FXS:-fill slug}; do for eti in ${ETIS:-false true}; do [ $eti = true ] && t2=false || t2=true
IFS=";" read -ra SP <<< "${SPECS:-impulse 1 32;continuous 1 32;continuous 2 32;continuous 4 32;continuous 8 32;continuous 1 128;continuous 4 128;continuous 1 1024}"
for spec in "${SP[@]}"; do
  set -- $spec; r=$1; k=$2; n=$3; stem=${fx}_${eti:0:1}_${r:0:3}_k${k}_n$n
  dt=$(python3 -c "print(31536000/$n)"); ri=$((n/8))
  sed -e "s|@INPUTS@|$T/inputs_$fx|g" -e "s|@WORK@|$OUT|g" -e "s|@STEM@|$stem|g" -e "s|@RR@|${RR:-0}|" -e "s|@ROUTING@|$r|" -e "s|@ITER@|$k|" -e "s|@DT@|$dt|" \
      -e "s|@REPORT@|$ri|" -e "s|@TOTAL@|${TOTAL:-0.5yr}|" -e "s|@ETI@|$eti|" -e "s|@T2@|$t2|" $T/config.yaml > $OUT/$stem.yaml
  t0=$(date +%s.%N); env $ENVV $BIN $OUT/$stem.yaml > $OUT/$stem.log 2>&1; rc=$?; t1=$(date +%s.%N)
  python3 - $OUT/$stem $stem $rc $(echo "$t1 - $t0" | bc) <<'PY'
import sys,re
st,name,rc,wall=sys.argv[1:5]
try:
    L=open(st+'.txt').read().splitlines(); h=next(l for l in L if l.startswith('Cycles_done')).split()
    r=dict(zip(h,map(float,[l for l in L if re.match(r'^\d+\s',l)][-1].split())))
    log=open(st+'.log',errors='replace').read()
    op=[abs(float(x)) for x in re.findall(r'FSMLEDGER.* open=(\S+)',log)]
    md=re.findall(r'max_depth=(\S+)',log)
    print(f"{name:22s} {int(r['solves_done']):5d} {int(r['coupling_passes_total']):6d} {r['total_recharge_added']:13.6e} {r['total_loss_to_ocean']:13.6e} {r['budget_residual']:13.6e} {r['budget_residual']/r['total_recharge_added']:11.3e} {float(md[-1]) if md else float('nan'):8.4f} {max(op) if op else float('nan'):11.3e} {float(wall):7.2f}")
except Exception as e: print(f"{name:22s} rc={rc} FAILED {e}")
PY
done; done; done
