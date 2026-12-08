#!/bin/bash
# DECI at p = 200 (2026-11-25): every r4 run on HigDim-S/D turned NaN in the first 50 steps. Test whether float64 avoids it:
# HigDim-S, VAE input, 60 steps, float32 and float64 side by side, printing step, loss and finiteness every 5 steps.
# Results: runs/smoke_r9/HigDim-S_vae_{f32,f64}/ (run.log, result.json when it finishes).
#SBATCH -J deci_r5_smoke
#SBATCH -p ws-ia
#SBATCH -c 16
#SBATCH --mem=40G
#SBATCH -t 00:40:00
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
set -uo pipefail
R=/home/jianxu.chen/cbio7401_sigma_repro
PY=${PY_DECI:?set PY_DECI to the Python of the DECI environment, see README}
export PYTHONPATH=$R/pylib CUDA_VISIBLE_DEVICES="" TQDM_DISABLE=1 PYTHONIOENCODING=utf-8 PYTHONHASHSEED=0
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
cd "$R"
echo "start $(date -Is) on $(hostname)"
d=$R/runs/sigma_r3/data_stated/HigDim-S_s123
ds=$(ls "$d" | sed -n 's/_data_imputed_vae.csv$//p')
for prec in f32 f64; do
  out=$R/runs/smoke_r9/HigDim-S_vae_$prec
  if [ -e "$out" ]; then echo "[skip] $out exists"; continue; fi
  mkdir -p "$out"
  flag=""; [ "$prec" = f64 ] && flag="--float64"
  "$PY" code/baselines/run_deci_r5.py --grad-clip 1.0 --data "$d/${ds}_data_imputed_vae.csv" --truth "$d/${ds}_adj.csv" \
      --out "$out" --max-steps 60 --max-minutes 30 --threads 8 --seed 234 --guard-every 50 --print-every 5 $flag \
      > "$out/run.log" 2>&1 &
done
wait
for prec in f32 f64; do
  echo "== $prec"
  grep -E "^step|^deci:|^[A-Za-z]+Error" "$R/runs/smoke_r9/HigDim-S_vae_$prec/run.log" | cut -c1-220
done
echo "done $(date -Is)"
