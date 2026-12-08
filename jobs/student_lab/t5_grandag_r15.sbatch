#!/bin/bash
# Table 5 baselines (2026-11-25), round r15: more GraN-DAG seeds where the per-dataset gap to the paper is largest.
# After r12 and the local seeds, the closest acyclic GraN-DAG graphs are 0.079 (MidDim-D), 0.053 (MidDim-P) and 0.051 (MidDim-S)
# from the paper's cell; GraN-DAG results vary strongly with the seed. 12 runs at once, 2 threads each, library defaults
# (run_grandag_w.py, weighted adjacency saved), seeds not used before (the local run of 2026-11-25 covers MidDim-D VAE 6-9 and
# mean 4-7, MidDim-S/P mean 4-5).
# Results: runs/sigma_r3/data_stated/<dataset>/baselines/grandag_in<input>_s<seed>/; a task whose folder exists is skipped.
#SBATCH -J t5_grandag
#SBATCH -p ws-ia
#SBATCH -c 24
#SBATCH --mem=100G
#SBATCH -t 02:00:00
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
set -uo pipefail
R=/home/jianxu.chen/cbio7401_sigma_repro
PY=${PY_DECI:?set PY_DECI to the Python of the DECI environment, see README}
export R PY PYTHONPATH=$R/pylib CUDA_VISIBLE_DEVICES="" TQDM_DISABLE=1 PYTHONIOENCODING=utf-8 PYTHONHASHSEED=0
cd "$R"
echo "start $(date -Is) on $(hostname)"
paths() {  # <dataset folder> <input> -> d, ds, data
  d="$R/runs/sigma_r3/data_stated/$1"
  ds=$(ls "$d" | sed -n 's/_data_imputed_vae.csv$//p')
  if [ "$2" = mean ]; then data="$R/runs/sigma_r3/data_stated_raw/$1/${ds}_data_imputed_mean.csv"; else data="$d/${ds}_data_imputed_vae.csv"; fi
}
grandag_task() {
  name=$1; inp=$2; seed=$3; paths "$name" "$inp"; out="$d/baselines/grandag_in${inp}_s${seed}"
  if [ -e "$out" ]; then echo "[skip] $out exists"; return 0; fi
  if [ ! -f "$data" ]; then echo "[missing data] $data"; return 0; fi
  mkdir -p "$out"; t0=$(date +%s)
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$PY" code/baselines/run_grandag_w.py --data "$data" \
      --truth "$d/${ds}_adj.csv" --out "$out" --seed "$seed" --threads 2 > "$out/run.log" 2>&1
  echo "[rc=$?] $name grandag $inp $seed $(( $(date +%s) - t0 ))s $(grep -m1 '^grandag' "$out/run.log")"
}
export -f paths grandag_task
{ for s in 10 11 12 13; do echo "MidDim-D_s123 vae $s"; done
  for s in 8 9 10 11; do echo "MidDim-D_s123 mean $s"; done
  for s in 8 9; do echo "MidDim-S_s123 vae $s"; done
  for s in 8 9; do echo "MidDim-P_s123 vae $s"; done; } | xargs -P 12 -L 1 bash -c 'grandag_task "$@"' _
echo "all done $(date -Is)"
