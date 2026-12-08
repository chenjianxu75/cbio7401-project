#!/bin/bash
# Table 5 baselines, more settings (2026-11-25): search toward the paper's per-dataset GraN-DAG and DECI values.
# $TASKS lists one task per line:
#   <dataset folder> grandag <input vae|mean> <seed>
#   <dataset folder> deci <input vae|mean> <steps> <seed> <lr scale> <guard every>
# <input>: vae = SIGMA's step-1 table (as every earlier run); mean = column-mean imputation of the raw data
# (runs/sigma_r3/data_stated_raw, code/make_meanimputed_inputs.py).
# GraN-DAG: run_grandag_w.py (library defaults, weighted adjacency saved). DECI: run_deci_r4.py (causica defaults, gradient clipping 1.0,
# NaN guard; seed, learning-rate scale and guard interval as given).
# Results: runs/sigma_r3/data_stated/<dataset>/baselines/{grandag_in<input>_s<seed>, deci_in<input>_st<steps>_s<seed>_lr<scale>_g<every>}/;
# finished tasks are skipped.
#SBATCH -J t5_more_bl
#SBATCH -p ws-ia
#SBATCH -c 24
#SBATCH --mem=100G
#SBATCH -t 10:00:00
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
set -uo pipefail
R=/home/jianxu.chen/cbio7401_sigma_repro
PY=${PY_DECI:?set PY_DECI to the Python of the DECI environment, see README}
TASKS=${TASKS:?set TASKS to a task list}
PAR=${PAR:-8}
THREADS=${THREADS:-3}
export R PY THREADS PYTHONPATH=$R/pylib CUDA_VISIBLE_DEVICES="" TQDM_DISABLE=1 PYTHONIOENCODING=utf-8 PYTHONHASHSEED=0
cd "$R"
echo "start $(date -Is) on $(hostname) tasks=$TASKS par=$PAR threads=$THREADS"
run_task() {
  name=$1; method=$2; inp=$3; d="$R/runs/sigma_r3/data_stated/$name"
  ds=$(ls "$d" | sed -n 's/_data_imputed_vae.csv$//p')
  if [ "$inp" = mean ]; then data="$R/runs/sigma_r3/data_stated_raw/$name/${ds}_data_imputed_mean.csv"; else data="$d/${ds}_data_imputed_vae.csv"; fi
  if [ "$method" = grandag ]; then
    seed=$4; out="$d/baselines/grandag_in${inp}_s${seed}"
  else
    steps=$4; seed=$5; lr=$6; every=$7; out="$d/baselines/deci_in${inp}_st${steps}_s${seed}_lr${lr}_g${every}"
  fi
  if [ -f "$out/result.json" ]; then echo "[skip] $out"; return 0; fi
  mkdir -p "$out"
  export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
  t0=$(date +%s)
  if [ "$method" = grandag ]; then
    "$PY" code/baselines/run_grandag_w.py --data "$data" --truth "$d/${ds}_adj.csv" --out "$out" --seed "$seed" --threads "$THREADS" \
        > "$out/run.log" 2>&1
  else
    "$PY" code/baselines/run_deci_r4.py --grad-clip 1.0 --data "$data" --truth "$d/${ds}_adj.csv" --out "$out" --max-steps "$steps" \
        --max-minutes 300 --threads "$THREADS" --seed "$seed" --lr-scale "$lr" --guard-every "$every" > "$out/run.log" 2>&1
  fi
  echo "[rc=$?] $name $method $inp ${*:4} $(( $(date +%s) - t0 ))s $(grep -m1 -E '^(deci|grandag)' "$out/run.log")"
}
export -f run_task
grep -v '^#' "$TASKS" | sed '/^$/d' | xargs -P "$PAR" -L 1 bash -c 'run_task "$@"' _
echo "all done $(date -Is)"
