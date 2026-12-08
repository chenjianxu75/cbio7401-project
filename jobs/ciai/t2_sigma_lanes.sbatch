#!/bin/bash
#SBATCH -J t2_sigma_lanes
#SBATCH -p cscc-gpu-p
#SBATCH -q cscc-gpu-qos
#SBATCH --gres=gpu:2
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 23:00:00
#SBATCH --exclude=gpu-49,gpu-51,gpu-54,gpu-55
#SBATCH -o /nfs-stor/%u/logs/%x_%j.out
# Table 2 (p >= 1000): SIGMA step 1 (fast VAE loss), step 2 (batched Flow-SEM, paper settings, full-batch gradient via
# ACCUM slices) and the read-outs. Two lanes, one per allocated GPU; lane k processes the folders listed in LIST<k>.
set -uo pipefail
R=/nfs-stor/jianxu.chen/projects/cbio7401_sigma_repro
C=$R/code
PY=${PY_GPU:?set PY_GPU to the Python of the GPU environment, see README}
export SIGMA_ACCUM_CHUNKS=${ACCUM:-48} SIGMA_SEED=0 SIGMA_STEP1_FAST_LOSS=1 SIGMA_FLOWSEM_IMPL=batched \
       PYTHONIOENCODING=utf-8 TQDM_MININTERVAL=120 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$R"
echo "start $(date -Is) on $(hostname) accum=$SIGMA_ACCUM_CHUNKS"
"$PY" -c "import torch; print('torch', torch.__version__, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
has_nan() { "$PY" -c "import pandas as pd,sys; sys.exit(0 if pd.read_csv('$1').isnull().values.any() else 1)"; }
lane() {
  gpu=$1; list=$2
  for name in $(grep -v '^#' "$list"); do
    d="$R/data/table2/$name"
    ds=$(sed -n 's/.*"dataset_id": "\([^"]*\)".*/\1/p' "$d/repro_dataset.json")
    imp="$d/${ds}_data_imputed_vae.csv"
    t0=$(date +%s)
    if [ ! -f "$imp" ]; then
      (cd "$d" && CUDA_VISIBLE_DEVICES=$gpu SIGMA_DATA_DIR=. SIGMA_DATASET_NAME="$ds" "$PY" "$C/sigma/sg_rma_step1_imputation_vae.py" > step1.log 2>&1) || { echo "[FAIL step1] $name"; continue; }
    fi
    if [ -f "$imp" ] && has_nan "$imp"; then
      mv "$d/step1.log" "$d/step1_archived_nan.log"; mv "$imp" "$d/${ds}_data_imputed_vae_archived_nan.csv"
      (cd "$d" && CUDA_VISIBLE_DEVICES=$gpu SIGMA_DATA_DIR=. SIGMA_DATASET_NAME="$ds" SIGMA_STEP1_STANDARDIZE_FIX=1 "$PY" "$C/sigma/sg_rma_step1_imputation_vae.py" > step1.log 2>&1)
      echo "archived step 1 produced NaN; rerun with SIGMA_STEP1_STANDARDIZE_FIX=1" > "$d/STEP1_FALLBACK_USED"
      echo "[fallback step1] $name"
      if has_nan "$imp"; then echo "[FAIL step1 fallback NaN] $name"; continue; fi
    fi
    t1=$(date +%s)
    if [ ! -f "$d/step2_structure_results/${ds}_adj_weighted.csv" ]; then
      (cd "$d" && CUDA_VISIBLE_DEVICES=$gpu SIGMA_DATA_DIR=. SIGMA_DATASET_NAME="$ds" "$PY" "$C/sigma/sg_rma_step2_structure_discovery.py" > step2.log 2>&1) || { echo "[FAIL step2] $name"; continue; }
    fi
    t2=$(date +%s)
    "$PY" "$C/sigma/eval_sigma_discovery.py" --dataset-dir "$d" --paths > "$d/eval.log" 2>&1 || echo "[FAIL eval] $name"
    t3=$(date +%s)
    echo "[done gpu$gpu] $name step1=$((t1-t0))s step2=$((t2-t1))s eval=$((t3-t2))s"
    grep -E 'fixed_tau|posterior_maj|oracle_tau' "$d/eval.log"
  done
}
lane 0 "$LIST0" > "$R/logs/lane0_${SLURM_JOB_ID}.log" 2>&1 &
lane 1 "$LIST1" > "$R/logs/lane1_${SLURM_JOB_ID}.log" 2>&1 &
wait
echo "all done $(date -Is)"
