#!/bin/bash
# Reruns the step 2 runs that left no weights, two at a time (several p = 200, n = 10000 processes do not fit on one 32 GB card).
#   sbatch -p ws-ia -c 8 --mem=60G -t 6:00:00 --export=ALL,VARIANT=archive sigma_r3_rerun_failed.sbatch
#SBATCH -J sigma_r3b
#SBATCH --gres=gpu:1
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
set -uo pipefail
R=/home/jianxu.chen/cbio7401_sigma_repro/runs/sigma_r3
C=$R/code
PY=${PY_GPU:?set PY_GPU to the Python of the GPU environment, see README}
D=$R/data_$VARIANT
export PYTHONIOENCODING=utf-8 TQDM_MININTERVAL=60 OMP_NUM_THREADS=3
echo "start $(date -Is) on $(hostname) variant=$VARIANT"
n=0
for d in "$D"/*_s123; do
  ds=$(sed -n 's/.*"dataset_id": "\([^"]*\)".*/\1/p' "$d/repro_dataset.json")
  for s in 1 2 3 4 5; do
    w=$d/step2_s$s
    [ -f "$w/step2_structure_results/${ds}_adj_weighted.csv" ] && continue
    echo "[rerun] $(basename "$d") s$s"
    (cd "$w" && SIGMA_DATA_DIR=. SIGMA_DATASET_NAME="$ds" SIGMA_SEED="$s" \
       "$PY" "$C/sg_rma_step2_structure_discovery.py" > step2_rerun.log 2>&1; echo "[done rc=$?] $(basename "$d") s$s $(date -Is)") &
    n=$((n + 1))
    if [ $((n % 2)) -eq 0 ]; then wait; fi
  done
done
wait
echo "all done $(date -Is)"
