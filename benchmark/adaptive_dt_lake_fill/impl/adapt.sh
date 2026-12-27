#!/usr/bin/env bash
# adapt.sh <binary> <outdir>: adaptive and fixed arms at 0.5 yr against a fine impulse reference (1/1024 yr).
BIN=$1; OUT=$2; T=/home/awickert/models/WTM/tests/lake_fill; mkdir -p "$OUT"; export OMP_NUM_THREADS=1
: > "$OUT/walls.txt"
for fx in fill slug; do for eti in true false; do [ $eti = true ] && t2=false || t2=true
for spec in "ref impulse 1 fixed 1024" "f1 continuous 1 fixed 32" "f4 continuous 4 fixed 32" "a1 continuous 1 adaptive 32" "a4 continuous 4 adaptive 32"; do
  set -- $spec; stem=${fx}_${eti:0:1}_$1; n=$5; dt=$(python3 -c "print(31536000/$n)"); ri=$((n/8)); [ $4 = adaptive ] && ri=4
  sed -e "s|@INPUTS@|$T/inputs_$fx|g" -e "s|@WORK@|$OUT|g" -e "s|@STEM@|$stem|g" -e "s|@ROUTING@|$2|" -e "s|@ITER@|$3|" -e "s|@DT@|$dt|" \
      -e "s|@REPORT@|$ri|" -e "s|@TOTAL@|0.5yr|" -e "s|@ETI@|$eti|" -e "s|@T2@|$t2|" -e "s|@RR@|0|" $T/config.yaml > "$OUT/$stem.yaml"
  if [ $4 = adaptive ]; then python3 - "$OUT/$stem.yaml" <<'PY'
import sys
p=sys.argv[1]; s=open(p).read()
i=s.index("    mode: fixed"); j=s.index("dev:\n")
s=s[:i]+'''    mode: adaptive
    dt: 985500
    dt_min: "9.855s"
    error_tol: 0.5
    grow: 1.5
    shrink: 0.25
    grow_if_niter_leq: 8
    max_retries: 15
    norm: rms
'''+s[j:]
open(p,"w").write(s)
PY
  fi
  t0=$(date +%s.%N); "$BIN" "$OUT/$stem.yaml" > "$OUT/$stem.log" 2>&1; rc=$?; t1=$(date +%s.%N)
  echo "$stem rc=$rc wall_s=$(echo "$t1 - $t0" | bc)" >> "$OUT/walls.txt"
done; done; done
python3 - "$OUT" <<'PY'
import sys,glob,re,numpy as np,rasterio
sys.path.insert(0,'/home/awickert/models/WTM/tests')
from wtm_log import RunLog
O=sys.argv[1]
mask=rasterio.open('/home/awickert/models/WTM/tests/lake_fill/inputs_fill/lake_fill_t0_mask.tif').read(1)>0
walls=dict(l.split()[0::2] for l in open(O+'/walls.txt'))
print("REFERENCE: routing impulse, fixed dt 1/1024 yr, same fixture and ET model. ERROR: |wtd - reference| over the", int(mask.sum()), "land cells of the final (0.5 yr) raster, m.")
print("ARMS: f = fixed 32 steps per year, a = adaptive (error_tol 0.5, start dt 1/32 yr); 1 or 4 = coupling pass cap. ET: t = et_iterated (shipped; now evaporation.method: iterated), f = taper 2 (method: implicit_sink).")
print(f"{'arm':12s} {'rc':>10s} {'steps':>5s} {'rejects':>7s} {'max_err':>10s} {'median_err':>10s} {'wall_s':>6s}")
for fx in ("fill","slug"):
    for e in "tf":
        def last(st):
            f=sorted(glob.glob(f"{O}/{st}_0*.tif")); return rasterio.open(f[-1]).read(1).astype(float), f[-1]
        ref,rf=last(f"{fx}_{e}_ref")
        for a in ("ref","f1","f4","a1","a4"):
            st=f"{fx}_{e}_{a}"
            try:
                w,f=last(st); L=RunLog(f"{O}/{st}.txt"); d=np.abs(w-ref)[mask]
                ok = f.endswith(rf[-10:])
                print(f"{st:12s} {walls[st]:>10s} {int(L.last('solves_done')):5d} {int(L.last('rejects_done')):7d} {d.max():10.3e} {np.median(d):10.3e} {float(walls[st+'_w']) if False else 0:6.0f}" if False else f"{st:12s} {walls[st]:>10s} {int(L.last('solves_done')):5d} {int(L.last('rejects_done')):7d} {d.max():10.3e} {np.median(d):10.3e}" + ("" if ok else "  (different end time!)"))
            except Exception as ex: print(f"{st:12s} {walls.get(st,'?'):>10s} FAILED {ex}")
PY
grep -h "wall_s" "$OUT/walls.txt" | awk '{split($3,a,"="); s+=a[2]} END{printf "total wall %.1f s over %d runs\n", s, NR}'
