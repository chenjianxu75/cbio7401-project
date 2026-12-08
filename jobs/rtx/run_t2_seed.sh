#!/bin/bash
# Table 2 on the shared RTX server (no scheduler): one dataset folder per call, on one GPU chosen by the caller
# (least used card with enough free memory). Steps as on the clusters: step 1 (fast VAE loss, NaN fallback),
# step 2 (batched Flow-SEM, paper settings, full-batch gradient in ACCUM slices), read-outs with Path F1.
#   nohup bash jobs/run_t2_seed.sh <gpu> <dataset folder> [accum] > logs/<name>.log 2>&1 &
set -uo pipefail
GPU=$1; NAME=$2; ACCUM=${3:-12}
R=/mnt/hdd2/Jianxu/projects/cbio7401_sigma_repro
C=$R/code
PY=${PY_GPU:?set PY_GPU to the Python of the GPU environment, see README}
export CUDA_VISIBLE_DEVICES=$GPU SIGMA_ACCUM_CHUNKS=$ACCUM SIGMA_SEED=0 SIGMA_STEP1_FAST_LOSS=1 \
       SIGMA_FLOWSEM_IMPL=batched PYTHONIOENCODING=utf-8 TQDM_MININTERVAL=120 OMP_NUM_THREADS=8 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
d="$R/data/table2/$NAME"
ds=$(sed -n 's/.*"dataset_id": "\([^"]*\)".*/\1/p' "$d/repro_dataset.json")
export SIGMA_DATA_DIR=. SIGMA_DATASET_NAME="$ds"
imp="$d/${ds}_data_imputed_vae.csv"
has_nan() { "$PY" -c "import pandas as pd,sys; sys.exit(0 if pd.read_csv('$1').isnull().values.any() else 1)"; }
echo "start $(date -Is) $NAME gpu=$GPU accum=$ACCUM"
t0=$(date +%s)
if [ ! -f "$imp" ]; then
  (cd "$d" && "$PY" "$C/sigma/sg_rma_step1_imputation_vae.py" > step1.log 2>&1) || { echo "[FAIL step1] $NAME"; exit 1; }
fi
if has_nan "$imp"; then
  mv "$d/step1.log" "$d/step1_archived_nan.log"; mv "$imp" "$d/${ds}_data_imputed_vae_archived_nan.csv"
  (cd "$d" && SIGMA_STEP1_STANDARDIZE_FIX=1 "$PY" "$C/sigma/sg_rma_step1_imputation_vae.py" > step1.log 2>&1)
  echo "archived step 1 produced NaN; rerun with SIGMA_STEP1_STANDARDIZE_FIX=1" > "$d/STEP1_FALLBACK_USED"
  echo "[fallback step1] $NAME"
  if has_nan "$imp"; then echo "[FAIL step1 fallback NaN] $NAME"; exit 1; fi
fi
t1=$(date +%s)
if [ ! -f "$d/step2_structure_results/${ds}_adj_weighted.csv" ]; then
  (cd "$d" && "$PY" "$C/sigma/sg_rma_step2_structure_discovery.py" > step2.log 2>&1) || { echo "[FAIL step2] $NAME"; exit 1; }
fi
t2=$(date +%s)
"$PY" "$C/sigma/eval_sigma_discovery.py" --dataset-dir "$d" --paths > "$d/eval.log" 2>&1 || echo "[FAIL eval] $NAME"
t3=$(date +%s)
echo "[done gpu$GPU] $NAME step1=$((t1-t0))s step2=$((t2-t1))s eval=$((t3-t2))s $(date -Is)"
grep -E 'fixed_tau|posterior_maj|oracle_tau' "$d/eval.log"
