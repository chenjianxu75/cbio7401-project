#!/bin/bash
# SIGMA on the datasets recovered from the paper's descriptions (seed 123). VARIANT = stated | archive.
# Generate, step 1 (fast VAE loss, NaN fallback as before), step 2 at the Appendix F.1 settings, torch seeds 1-5.
#   sbatch -p gpu -c 16 --mem=80G -t 8:00:00 --export=ALL,VARIANT=stated sigma_r3_paperdata.sbatch
#SBATCH -J sigma_r3
#SBATCH --gres=gpu:1
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
set -uo pipefail
R=/home/jianxu.chen/cbio7401_sigma_repro/runs/sigma_r3
C=$R/code
PY=${PY_GPU:?set PY_GPU to the Python of the GPU environment, see README}
D=$R/data_$VARIANT
export PYTHONIOENCODING=utf-8 TQDM_MININTERVAL=60 OMP_NUM_THREADS=3 SIGMA_STEP1_FAST_LOSS=1
cd "$R"
echo "start $(date -Is) on $(hostname) variant=$VARIANT"
"$PY" "$C/make_paper_datasets.py" --config "$C/datasets_paper_seed123.json" --variant "$VARIANT" --out "$D" || { echo "[FAIL generate]"; exit 1; }

has_nan() { "$PY" -c "import pandas as pd,sys; sys.exit(0 if pd.read_csv('$1').isnull().values.any() else 1)"; }

step1() {
  local d=$1 ds imp
  ds=$(sed -n 's/.*"dataset_id": "\([^"]*\)".*/\1/p' "$d/repro_dataset.json")
  imp="$d/${ds}_data_imputed_vae.csv"
  if [ ! -f "$imp" ]; then
    (cd "$d" && SIGMA_DATA_DIR=. SIGMA_DATASET_NAME="$ds" SIGMA_SEED=0 "$PY" "$C/sg_rma_step1_imputation_vae.py" > step1.log 2>&1) \
      || { echo "[FAIL step1] $d"; return 1; }
  fi
  if has_nan "$imp"; then
    mv "$d/step1.log" "$d/step1_archived_nan.log"; mv "$imp" "$d/${ds}_data_imputed_vae_archived_nan.csv"
    (cd "$d" && SIGMA_DATA_DIR=. SIGMA_DATASET_NAME="$ds" SIGMA_SEED=0 SIGMA_STEP1_STANDARDIZE_FIX=1 \
       "$PY" "$C/sg_rma_step1_imputation_vae.py" > step1.log 2>&1)
    echo "archived step 1 produced NaN; rerun with SIGMA_STEP1_STANDARDIZE_FIX=1" > "$d/STEP1_FALLBACK_USED"
    echo "[fallback step1] $d"
    if has_nan "$imp"; then echo "[FAIL step1 fallback NaN] $d"; return 1; fi
  fi
  echo "[step1 done] $(basename "$d") $(date -Is)"
}

n=0
for d in "$D"/*_s123; do
  step1 "$d" &
  n=$((n + 1))
  if [ $((n % 5)) -eq 0 ]; then wait; fi
done
wait

run_seed() {
  local s=$1 d ds w
  for d in "$D"/*_s123; do
    ds=$(sed -n 's/.*"dataset_id": "\([^"]*\)".*/\1/p' "$d/repro_dataset.json")
    w=$d/step2_s$s
    mkdir -p "$w"
    ln -sf "$d/${ds}_data_imputed_vae.csv" "$d/${ds}_adj.csv" "$w/"
    (cd "$w" && SIGMA_DATA_DIR=. SIGMA_DATASET_NAME="$ds" SIGMA_SEED="$s" \
       "$PY" "$C/sg_rma_step2_structure_discovery.py" > step2.log 2>&1) || echo "[FAIL step2] $d s$s"
    echo "[step2 done] $(basename "$d") s$s $(date -Is)"
  done
}
for s in 1 2 3 4 5; do run_seed "$s" & done
wait
echo "all done $(date -Is)"
