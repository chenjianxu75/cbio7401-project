#!/bin/bash
# Table 5, DECI with fewer training steps (search for the paper's DECI level, 2026-11-24): the same settings as deci_clip
# (causica defaults + gradient clipping 1.0 + NaN guard) with --max-steps 500, 1000 or 2000, on the eight datasets with p <= 100.
# Results: runs/sigma_r3/data_stated/<dataset>/baselines/deci_steps<N>/; finished tasks are skipped.
#SBATCH -J t5_deci_steps
#SBATCH -p ws-ia
#SBATCH -c 24
#SBATCH --mem=100G
#SBATCH -t 6:00:00
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
set -uo pipefail
R=/home/jianxu.chen/cbio7401_sigma_repro
PY=${PY_DECI:?set PY_DECI to the Python of the DECI environment, see README}
PAR=6
THREADS=4
export R PY THREADS PYTHONPATH=$R/pylib CUDA_VISIBLE_DEVICES="" TQDM_DISABLE=1 PYTHONIOENCODING=utf-8 PYTHONHASHSEED=0
cd "$R"
echo "start $(date -Is) on $(hostname)"
run_task() {
  name=$1; steps=$2; d="$R/runs/sigma_r3/data_stated/$name"; out="$d/baselines/deci_steps$steps"
  if [ -f "$out/result.json" ]; then echo "[skip] $name $steps"; return 0; fi
  mkdir -p "$out"
  ds=$(ls "$d" | sed -n 's/_data_imputed_vae.csv$//p')
  export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
  t0=$(date +%s)
  "$PY" code/baselines/run_deci_r3.py --grad-clip 1.0 --data "$d/${ds}_data_imputed_vae.csv" --truth "$d/${ds}_adj.csv" --out "$out" \
      --max-steps "$steps" --max-minutes 300 --threads "$THREADS" > "$out/run.log" 2>&1
  echo "[rc=$?] $name steps=$steps $(( $(date +%s) - t0 ))s $(grep -m1 -E '^deci' "$out/run.log")"
}
export -f run_task
for n in MidDim-S_s123 MidDim-D_s123 MidDim-P_s123 MidDim-C_s123 LowDim-L-k3_s123 LowDim-N-k3_s123 LowDim-P-k3_s123 LowDim-D-k3_s123; do
  for s in 2000 1000 500; do echo "$n $s"; done
done | xargs -P "$PAR" -L 1 bash -c 'run_task "$0" "$1"'
echo "all done $(date -Is)"
