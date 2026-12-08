#!/bin/bash
#SBATCH -J t5_bl_s123
#SBATCH -p ws-ia
#SBATCH -c 24
#SBATCH --mem=100G
#SBATCH -t 8:00:00
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
# Table 5 baselines on the paper's data (seed 123, stated settings): GraN-DAG (gcastle 1.0.3) and DECI with gradient clipping 1.0
# and the NaN guard (run_deci_r3.py), CPU only, library defaults as in the 2026-10-28 runs.
# $TASKS lists "<dataset folder> <method>" per line; PAR tasks run at once with THREADS threads each.
# Results: runs/sigma_r3/data_stated/<dataset>/baselines/<method>/{pred_adj.csv,result.json,run.log}; finished tasks are skipped.
set -uo pipefail
R=/home/jianxu.chen/cbio7401_sigma_repro
PY=${PY_DECI:?set PY_DECI to the Python of the DECI environment, see README}
TASKS=${TASKS:-$R/jobs_r5/t5_bl_s123_tasks.txt}
PAR=${PAR:-6}
THREADS=${THREADS:-4}
export R PY THREADS PYTHONPATH=$R/pylib CUDA_VISIBLE_DEVICES="" TQDM_DISABLE=1 PYTHONIOENCODING=utf-8 PYTHONHASHSEED=0
cd "$R"
"$PY" -c "import castle, causica, torch; print('castle', castle.__version__, 'torch', torch.__version__)" 2>&1 | grep -v -i warn
echo "start $(date -Is) on $(hostname) tasks=$TASKS par=$PAR threads=$THREADS"
run_task() {
  name=$1; method=$2; d="$R/runs/sigma_r3/data_stated/$name"; out="$d/baselines/$method"
  if [ -f "$out/result.json" ]; then echo "[skip] $name $method"; return 0; fi
  mkdir -p "$out"
  ds=$(ls "$d" | sed -n 's/_data_imputed_vae.csv$//p')
  export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
  t0=$(date +%s)
  if [ "$method" = deci_clip ]; then
    "$PY" code/baselines/run_deci_r3.py --grad-clip 1.0 --data "$d/${ds}_data_imputed_vae.csv" --truth "$d/${ds}_adj.csv" --out "$out" \
        --max-steps 20000 --max-minutes 300 --threads "$THREADS" > "$out/run.log" 2>&1
  else
    "$PY" code/baselines/run_discovery_baseline.py --method "$method" --data "$d/${ds}_data_imputed_vae.csv" \
        --truth "$d/${ds}_adj.csv" --out "$out" --seed 0 > "$out/run.log" 2>&1
  fi
  rc=$?
  echo "[rc=$rc] $name $method $(( $(date +%s) - t0 ))s $(grep -m1 -E '^(deci|grandag)' "$out/run.log")"
}
export -f run_task
grep -v '^#' "$TASKS" | sed '/^$/d' | xargs -P "$PAR" -L 1 bash -c 'run_task "$0" "$1"'
echo "all done $(date -Is)"
