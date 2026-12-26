#!/bin/bash -l
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=40gb
#SBATCH --time=8:00:00
#SBATCH --output=share-%x-%j.out
# Minneopa 30 m, 16 ranks, the branch build 2e00b1ab: tolerance_share 0.1 and 1.0, configured as minn.sbatch does.
# REF = the finished minn.sbatch directory holding the 0.01 arm (share) and the 0.01 m arm (stated).
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -uo pipefail
N=$HOME/models/WTM-intpass-merged; D=$HOME/models/WTM-data/intpass; REF=$D/$REFDIR
R=$D/share_${CASE}_$SLURM_JOB_ID; mkdir -p $R
source $N/scripts/msi_env.sh > /dev/null; export OMP_NUM_THREADS=1
echo "job $SLURM_JOB_ID node $(hostname) case $CASE; build $(git -C $N rev-parse --short HEAD); reference $REF"
for share in 0.1 1.0; do
  arm=share_$share; h=$R/$arm; mkdir -p $h
  if [ $CASE = eq ]; then
    $N/benchmark/minneopa/make_config.sh 3600 $h m 5000yr 50yr
    sed -i -e "s|^    dt: 31536000.*|    dt: 1728000|" -e "s|^    error_tol: 0.01|    error_tol: 1.0|" $h/m.yaml
  else
    $N/benchmark/minneopa/make_config.sh 3600 $h m 10yr 1yr
  fi
  sed -i "s|^    tolerance: 0.01 .*|    tolerance_share: $share|" $h/m.yaml
  grep -q "^    tolerance_share: $share" $h/m.yaml || { echo "SETUP FAILED $arm"; exit 2; }
  t0=$(date +%s)
  ( cd $h && srun --mpi=pmi2 -n 16 $N/build/wtm.x m.yaml > m.out 2> m.err ); rc=$?
  echo "$arm: exit $rc; wall $(( $(date +%s) - t0 )) s; load $(cut -d" " -f1-3 /proc/loadavg)"
  grep -a -h -E "^residual evaluations|coupling tolerance|coupling, first pass|quilibrium" $h/m.out $h/m.err | cut -c1-300 | sort | uniq -c | sed "s/^/  /"
  echo "  steps $(grep -a -c "^COUPLINGACCEPT" $h/m.out); passes: steps $(grep -a -o "^COUPLINGACCEPT step=[0-9]* passes=[0-9]*" $h/m.out | sed "s/.*passes=//" | sort -n | uniq -c | awk "{print \$2\": \"\$1\";\"}" | tr "\n" " ")"
  [ $rc = 0 ] || tail -5 $h/m.err
done
source $N/scripts/msi_env.sh test > /dev/null
for share in 0.1 1.0; do echo "== share 0.01 against share $share"; python3 $N/benchmark/minneopa/compare_land.py $REF/share $R/share_$share; done
