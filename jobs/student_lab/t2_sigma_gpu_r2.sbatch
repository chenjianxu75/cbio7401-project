#!/bin/bash
#SBATCH -J t2_sigma_r2
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=85G
#SBATCH -t 08:00:00
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
# Table 2, revision 2: as t2_sigma_gpu.sbatch, with code from code_r2/ (step 1 uses the vectorised VAE loss,
# SIGMA_STEP1_FAST_LOSS=1, checked equal to the archived per-column loss) and the step-1 NaN fallback
# (rerun with SIGMA_STEP1_STANDARDIZE_FIX=1 when the archived step 1 leaves NaNs).
set -uo pipefail
R=/home/jianxu.chen/cbio7401_sigma_repro
C=$R/code_r2
PY=${PY_GPU:?set PY_GPU to the Python of the GPU environment, see README}
LIST=${LIST:-$R/jobs/t2_list.txt}
export SIGMA_ACCUM_CHUNKS=${ACCUM:-3} SIGMA_SEED=0 SIGMA_STEP1_FAST_LOSS=1 PYTHONIOENCODING=utf-8 TQDM_MININTERVAL=60 OMP_NUM_THREADS=8
cd "$R"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
echo "start $(date -Is) on $(hostname) list=$LIST accum=$SIGMA_ACCUM_CHUNKS"
has_nan() { "$PY" -c "import pandas as pd,sys; sys.exit(0 if pd.read_csv('$1').isnull().values.any() else 1)"; }
for name in $(grep -v '^#' "$LIST"); do
  d="$R/data/table2/$name"
  ds=$(sed -n 's/.*"dataset_id": "\([^"]*\)".*/\1/p' "$d/repro_dataset.json")
  export SIGMA_DATA_DIR=. SIGMA_DATASET_NAME="$ds"
  imp="$d/${ds}_data_imputed_vae.csv"
  t0=$(date +%s)
  if [ ! -f "$imp" ]; then
    (cd "$d" && "$PY" "$C/sigma/sg_rma_step1_imputation_vae.py" > step1.log 2>&1) || { echo "[FAIL step1] $name"; continue; }
  fi
  if [ -f "$imp" ] && has_nan "$imp"; then
    mv "$d/step1.log" "$d/step1_archived_nan.log"; mv "$imp" "$d/${ds}_data_imputed_vae_archived_nan.csv"
    (cd "$d" && SIGMA_STEP1_STANDARDIZE_FIX=1 "$PY" "$C/sigma/sg_rma_step1_imputation_vae.py" > step1.log 2>&1)
    echo "archived step 1 produced NaN; rerun with SIGMA_STEP1_STANDARDIZE_FIX=1" > "$d/STEP1_FALLBACK_USED"
    echo "[fallback step1] $name"
    if has_nan "$imp"; then echo "[FAIL step1 fallback NaN] $name"; continue; fi
  fi
  t1=$(date +%s)
  if [ ! -f "$d/step2_structure_results/${ds}_adj_weighted.csv" ]; then
    (cd "$d" && "$PY" "$C/sigma/sg_rma_step2_structure_discovery.py" > step2.log 2>&1) || { echo "[FAIL step2] $name"; continue; }
  fi
  t2=$(date +%s)
  "$PY" "$C/sigma/eval_sigma_discovery.py" --dataset-dir "$d" --paths > "$d/eval.log" 2>&1 || echo "[FAIL eval] $name"
  t3=$(date +%s)
  echo "[done] $name step1=$((t1-t0))s step2=$((t2-t1))s eval=$((t3-t2))s"
  grep -E 'fixed_tau|posterior_maj|oracle_tau' "$d/eval.log"
done
echo "all done $(date -Is)"
