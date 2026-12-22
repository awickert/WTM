#!/usr/bin/env bash
# mkcfg.sh <stem> <mode: adaptive|fixed> <total years> : Corsica, shipped defaults, cold start (table at the surface)
V=$(cd "$(dirname "$0")" && pwd); stem=$1; mode=$2; yrs=$3; YR=31536000
if [ $mode = adaptive ]; then TS="    mode: adaptive
    dt: $YR
    dt_min: \"315.36s\"
    error_tol: 0.01
    grow: 1.5
    shrink: 0.25
    grow_if_niter_leq: 8
    max_retries: 15
    norm: rms"; else TS="    mode: fixed
    dt: $YR"; fi
python3 - "$V" "$stem" "$yrs" "$TS" <<'PY'
import sys
V,stem,yrs,TS=sys.argv[1:5]
s=open(V+"/../_work_137/cfg_C4fix.yaml").read()
import re
def rep(pat,new):
    global s
    s2,n=re.subn(pat,new,s,count=1,flags=re.M|re.S); assert n==1,pat; s=s2
rep(r"^  initial_water_table: .*?$","  initial_water_table: saturated")
rep(r'^  total: .*?$','  total: "%dyr"'%int(yrs))
rep(r"^  report_interval: .*?$","  report_interval: 10")
rep(r"^  save_every_n_reports: .*?$","  save_every_n_reports: 9999")
rep(r"^  directory: .*?$","  directory: '%s/%s'"%(V,stem))
rep(r"^  run_log: .*?$","  run_log: '%s/%s.txt'"%(V,stem))
rep(r"^    mode: fixed.*?\n    dt: 31536000[^\n]*\n",TS+"\n")
if "trace:" not in s:
    rep(r"^  verbosity: normal.*?$","  verbosity: normal\n  trace:\n    dt: false\n    water_step: false\n    budget: false\n    fsm: true")
open(f"{V}/{stem}.yaml","w").write(s)
PY
