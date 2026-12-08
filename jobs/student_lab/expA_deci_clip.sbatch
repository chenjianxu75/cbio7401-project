#!/bin/bash
#SBATCH -J expA_deci_clip
#SBATCH -p ws-ia
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -t 23:30:00
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
# Revision 3: method deci_clip = DECI with NaN guard + gradient clipping 1.0 (run_deci_r3.py).
# Experiment A baselines that are too slow for the laptop: GraN-DAG (gcastle 1.0.3, CPU) and DECI (causica 0.4.5).
# $TASKS lists "<dataset folder> <method>" per line; PAR tasks run at once with THREADS threads each.
# Results: data/table4/<dataset>/baselines/<method>/{pred_adj.csv,result.json,run.log}; finished tasks are skipped.
set -uo pipefail
R=/home/jianxu.chen/cbio7401_sigma_repro
PY=${PY_DECI:?set PY_DECI to the Python of the DECI environment, see README}
TASKS=${TASKS:-$R/jobs/expA_cpu_tasks.txt}
PAR=${PAR:-6}
THREADS=${THREADS:-4}
export R PY THREADS PYTHONPATH=$R/pylib CUDA_VISIBLE_DEVICES="" TQDM_DISABLE=1 PYTHONIOENCODING=utf-8 PYTHONHASHSEED=0
cd "$R"
"$PY" -c "import castle, causica, torch; print('castle', castle.__version__, 'torch', torch.__version__)" 2>&1 | grep -v -i warn
echo "start $(date -Is) on $(hostname) tasks=$TASKS par=$PAR threads=$THREADS"
run_task() {
  name=$1; method=$2; d="$R/data/table4/$name"; out="$d/baselines/$method"
  if [ -f "$out/result.json" ]; then echo "[skip] $name $method"; return 0; fi
  mkdir -p "$out"
  ds=$(ls "$d" | sed -n 's/_data_imputed_vae.csv$//p')
  export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
  t0=$(date +%s)
  if [ "$method" = deci_clip ]; then
    "$PY" code/baselines/run_deci_r3.py --grad-clip 1.0 --data "$d/${ds}_data_imputed_vae.csv" --truth "$d/${ds}_adj.csv" --out "$out" \
        --max-steps 20000 --max-minutes 1300 --threads "$THREADS" > "$out/run.log" 2>&1
  else
    "$PY" code/baselines/run_discovery_baseline.py --method "$method" --data "$d/${ds}_data_imputed_vae.csv" \
        --truth "$d/${ds}_adj.csv" --out "$out" --seed 0 > "$out/run.log" 2>&1
  fi
  rc=$?
  echo "[rc=$rc] $name $method $(( $(date +%s) - t0 ))s $(grep -m1 -E '^(deci|grandag):' "$out/run.log")"
}
export -f run_task
grep -v '^#' "$TASKS" | sed '/^$/d' | xargs -P "$PAR" -L 1 bash -c 'run_task "$0" "$1"'
echo "all done $(date -Is)"
