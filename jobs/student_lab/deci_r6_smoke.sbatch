#!/bin/bash
# DECI at p = 200 (2026-11-25), second smoke test: run_deci_r6.py --float64 (r5's float64 path stopped on causica's float32 cast).
# HigDim-S and HigDim-D, VAE input, 60 steps, printing step, loss and finiteness every 5 steps; float32 HigDim-S as the control
# (r5 smoke: NaN near step 36). Results: runs/smoke_r10/<dataset>_vae_<f32|f64>/.
#SBATCH -J deci_r6_smoke
#SBATCH -p ws-ia
#SBATCH -c 24
#SBATCH --mem=60G
#SBATCH -t 00:40:00
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
set -uo pipefail
R=/home/jianxu.chen/cbio7401_sigma_repro
PY=${PY_DECI:?set PY_DECI to the Python of the DECI environment, see README}
export PYTHONPATH=$R/pylib CUDA_VISIBLE_DEVICES="" TQDM_DISABLE=1 PYTHONIOENCODING=utf-8 PYTHONHASHSEED=0
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
cd "$R"
echo "start $(date -Is) on $(hostname)"
for task in "HigDim-S f64" "HigDim-D f64" "HigDim-S f32"; do
  set -- $task; name=$1; prec=$2
  d=$R/runs/sigma_r3/data_stated/${name}_s123
  ds=$(ls "$d" | sed -n 's/_data_imputed_vae.csv$//p')
  out=$R/runs/smoke_r10/${name}_vae_$prec
  if [ -e "$out" ]; then echo "[skip] $out exists"; continue; fi
  mkdir -p "$out"
  flag=""; [ "$prec" = f64 ] && flag="--float64"
  "$PY" code/baselines/run_deci_r6.py --grad-clip 1.0 --data "$d/${ds}_data_imputed_vae.csv" --truth "$d/${ds}_adj.csv" \
      --out "$out" --max-steps 60 --max-minutes 30 --threads 8 --seed 234 --guard-every 50 --print-every 5 $flag \
      > "$out/run.log" 2>&1 &
done
wait
for out in $R/runs/smoke_r10/*; do
  echo "== $out"
  grep -E "^step|^deci:|^[A-Za-z]+Error" "$out/run.log" | cut -c1-220
done
echo "done $(date -Is)"
