#!/bin/bash
# est_parts.sh <WTM_ESTDUMP file, all ranks concatenated>: per solve (call), for each part of the estimate
# (second=0: the integrator part, which may reject a step; second=1: the cells FillSpillMerge touched or the lake
# walk answers for, which may only withhold growth): its cells, the rms of the deviation (what DTTRACE eint/ecpl
# print), the largest deviation and its cell (i = column, j = row), and how many cells deviate by more than 0.1 m
# and 1 m of water. One pass over the file.
# columns: E call deltat loose i j starting_wtd yg x topo h_pred poro fsm_delta stage dev second walk_target
awk '{ c=$2; k=$16; n[c,k]++; s[c,k]+=$15*$15; if ($15>mx[c,k]) {mx[c,k]=$15; at[c,k]=$5" "$6}
       if ($15>0.1) a[c,k]++; if ($15>1) b[c,k]++; calls[c]=$3" loose="$4 }
     END { for (c in calls) for (k=0; k<=1; k++) if (n[c,k]>0)
             printf "call %d dt %s part second=%d cells %d rms %.6e max %.6e at i,j %s; > 0.1 m: %d, > 1 m: %d\n",
                    c, calls[c], k, n[c,k], sqrt(s[c,k]/n[c,k]), mx[c,k], at[c,k], a[c,k]+0, b[c,k]+0 }' "$1" | sort -n -k2
