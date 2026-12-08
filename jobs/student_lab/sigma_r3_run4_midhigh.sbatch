#!/bin/bash
# Step 3 of the plan: archived run 4's logged settings, early stopping off, where the Appendix settings stay below the paper
# on orientation F1: MidDim-C (p = 50) and MidDim-S (p = 100), seed-123 data as stated in the paper, torch seeds 1-3.
#SBATCH -J sigma_r4
#SBATCH -p ws-ia
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -t 23:00:00
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
set -uo pipefail
R=/home/jianxu.chen/cbio7401_sigma_repro/runs/sigma_r3
C=$R/code
PY=${PY_GPU:?set PY_GPU to the Python of the GPU environment, see README}
export PYTHONIOENCODING=utf-8 TQDM_MININTERVAL=300 OMP_NUM_THREADS=1
export SIGMA_LR=1e-5 SIGMA_ALPHA=0.01 SIGMA_LAMBDA_INIT=1 SIGMA_LAMBDA_FACTOR=5 SIGMA_LAMBDA_MAX=1e6 SIGMA_EPOCHS=150000 \
       SIGMA_PATIENCE=200000 SIGMA_HIDDEN_MULT=3 SIGMA_MLP_LAYERS=3
echo "start $(date -Is) on $(hostname)"
for name in MidDim-C MidDim-S; do
  d=$R/data_stated/${name}_s123
  ds=$(sed -n 's/.*"dataset_id": "\([^"]*\)".*/\1/p' "$d/repro_dataset.json")
  for s in 1 2 3; do
    w=$d/run4_s$s
    mkdir -p "$w"
    ln -sf "$d/${ds}_data_imputed_vae.csv" "$d/${ds}_adj.csv" "$w/"
    (cd "$w" && SIGMA_DATA_DIR=. SIGMA_DATASET_NAME="$ds" SIGMA_SEED="$s" "$PY" "$C/sg_rma_step2_structure_discovery.py" > step2.log 2>&1; \
       echo "[done rc=$?] $name s$s $(date -Is)") &
  done
done
wait
echo "all done $(date -Is)"
