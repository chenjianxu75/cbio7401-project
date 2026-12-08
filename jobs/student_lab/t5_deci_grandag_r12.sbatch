#!/bin/bash
# Table 5 baselines (2026-11-25), round r12: DECI at p = 200 in float64 (run_deci_r8.py; every float32 run there turned NaN, see
# the r6 docstring) and more GraN-DAG seeds where the per-dataset gap is largest (LowDim-D, MidDim-D).
# DECI lane: 4 runs at once (HigDim-S/D x VAE/mean input), 3000 steps, causica defaults, gradient clipping 1.0, seed 234, float64,
#   read-outs also at steps 500-2500 (sibling folders _at<step>), 5 threads each.
# GraN-DAG lane: 2 at once, 2 threads each (run_grandag_w.py, library defaults, weighted adjacency saved).
# Results: runs/sigma_r3/data_stated/<dataset>/baselines/{deci_in<input>_st3000_s234_lr1_g500_f64[_at<step>], grandag_in<input>_s<seed>}/;
# finished tasks are skipped.
#SBATCH -J t5_deci_gd
#SBATCH -p ws-ia
#SBATCH -c 24
#SBATCH --mem=100G
#SBATCH -t 04:00:00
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
deci_task() {
  name=$1; inp=$2; paths "$name" "$inp"; out="$d/baselines/deci_in${inp}_st3000_s234_lr1_g500_f64"
  if [ -f "$out/result.json" ]; then echo "[skip] $out"; return 0; fi
  mkdir -p "$out"; t0=$(date +%s)
  OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5 "$PY" code/baselines/run_deci_r8.py --grad-clip 1.0 --data "$data" \
      --truth "$d/${ds}_adj.csv" --out "$out" --max-steps 3000 --max-minutes 220 --threads 5 --seed 234 --lr-scale 1 \
      --guard-every 500 --float64 --print-every 250 --snapshots 500,1000,1500,2000,2500 > "$out/run.log" 2>&1
  echo "[rc=$?] $name deci $inp $(( $(date +%s) - t0 ))s $(grep -m1 '^deci:' "$out/run.log")"
}
grandag_task() {
  name=$1; inp=$2; seed=$3; paths "$name" "$inp"; out="$d/baselines/grandag_in${inp}_s${seed}"
  if [ -f "$out/result.json" ]; then echo "[skip] $out"; return 0; fi
  mkdir -p "$out"; t0=$(date +%s)
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$PY" code/baselines/run_grandag_w.py --data "$data" \
      --truth "$d/${ds}_adj.csv" --out "$out" --seed "$seed" --threads 2 > "$out/run.log" 2>&1
  echo "[rc=$?] $name grandag $inp $seed $(( $(date +%s) - t0 ))s $(grep -m1 '^grandag' "$out/run.log")"
}
export -f paths deci_task grandag_task
for t in "HigDim-S_s123 vae" "HigDim-S_s123 mean" "HigDim-D_s123 vae" "HigDim-D_s123 mean"; do
  bash -c "deci_task $t" &
done
{ for s in 4 5 6 7 8 9 10 11; do echo "LowDim-D-k3_s123 vae $s"; done
  for s in 2 3 4 5 6 7 8 9; do echo "LowDim-D-k3_s123 mean $s"; done
  for s in 4 5; do echo "MidDim-D_s123 vae $s"; done
  for s in 2 3; do echo "MidDim-D_s123 mean $s"; done; } | xargs -P 2 -L 1 bash -c 'grandag_task "$@"' _ &
wait
echo "all done $(date -Is)"
