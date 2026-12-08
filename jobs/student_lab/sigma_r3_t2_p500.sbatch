#!/bin/bash
# Table 2 at p = 500 on data from the paper's seed family: seeds 123-125, kappa 2, ell 2, k 3, rho 0.5, n 6000 as stated.
# Step 1 (fast VAE loss, NaN fallback), step 2 at the Appendix F.1 settings with 3 gradient chunks. Scoring is done locally.
#SBATCH -J sigma_t2
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=80G
#SBATCH -t 6:00:00
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
set -uo pipefail
R=/home/jianxu.chen/cbio7401_sigma_repro/runs/sigma_r3
C=$R/code
PY=${PY_GPU:?set PY_GPU to the Python of the GPU environment, see README}
D=$R/data_t2
export PYTHONIOENCODING=utf-8 TQDM_MININTERVAL=120 OMP_NUM_THREADS=8 SIGMA_STEP1_FAST_LOSS=1 SIGMA_ACCUM_CHUNKS=3 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$C"
echo "start $(date -Is) on $(hostname)"
"$PY" make_datasets.py --table2 --p 500 --seeds 123-125 --out "$D" || { echo "[FAIL generate]"; exit 1; }
has_nan() { "$PY" -c "import pandas as pd,sys; sys.exit(0 if pd.read_csv('$1').isnull().values.any() else 1)"; }
for d in "$D"/T2-p500_s*; do
  ds=$(sed -n 's/.*"dataset_id": "\([^"]*\)".*/\1/p' "$d/repro_dataset.json")
  imp="$d/${ds}_data_imputed_vae.csv"
  export SIGMA_DATA_DIR=. SIGMA_DATASET_NAME="$ds" SIGMA_SEED=0
  (cd "$d" && "$PY" "$C/sg_rma_step1_imputation_vae.py" > step1.log 2>&1) || echo "[FAIL step1] $d"
  if has_nan "$imp"; then
    mv "$d/step1.log" "$d/step1_archived_nan.log"; mv "$imp" "$d/${ds}_data_imputed_vae_archived_nan.csv"
    (cd "$d" && SIGMA_STEP1_STANDARDIZE_FIX=1 "$PY" "$C/sg_rma_step1_imputation_vae.py" > step1.log 2>&1)
    echo "archived step 1 produced NaN; rerun with SIGMA_STEP1_STANDARDIZE_FIX=1" > "$d/STEP1_FALLBACK_USED"
    echo "[fallback step1] $d"
  fi
  (cd "$d" && "$PY" "$C/sg_rma_step2_structure_discovery.py" > step2.log 2>&1) || echo "[FAIL step2] $d"
  echo "[done] $(basename "$d") $(date -Is)"
done
echo "all done $(date -Is)"
