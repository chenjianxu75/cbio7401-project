#!/bin/bash
# A: Table 5 spread over training seeds. Step 2 at the Appendix F.1 settings (the defaults of the patched script), archived
# per-node model, on each of the ten Table 4 imputed tables, torch seeds 1-5. (Seed 0 is the earlier run in data/table4.)
#SBATCH -J sigma_a
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=60G
#SBATCH -t 4:00:00
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
set -uo pipefail
P=/home/jianxu.chen/cbio7401_sigma_repro
R=$P/runs/sigma_r2
PY=${PY_GPU:?set PY_GPU to the Python of the GPU environment, see README}
export PYTHONIOENCODING=utf-8 TQDM_MININTERVAL=60 OMP_NUM_THREADS=3
DATASETS="LowDim-L LowDim-N LowDim-P LowDim-D MidDim-C MidDim-S MidDim-D MidDim-P HigDim-S HigDim-D"

run_seed() {
  local s=$1 ds src id d
  for ds in $DATASETS; do
    src=$P/data/table4/${ds}_s2025
    id=$(sed -n 's/.*"dataset_id": "\([^"]*\)".*/\1/p' "$src/repro_dataset.json")
    d=$R/out_a/$ds/s$s
    mkdir -p "$d"
    ln -sf "$src/${id}_data_imputed_vae.csv" "$src/${id}_adj.csv" "$d/"
    (cd "$d" && SIGMA_DATA_DIR=. SIGMA_DATASET_NAME="$id" SIGMA_SEED="$s" \
       "$PY" "$R/code/sg_rma_step2_structure_discovery.py" > step2.log 2>&1) || echo "[FAIL] $ds s$s"
    echo "[done] $ds s$s $(date -Is)"
  done
}

cd "$R"
echo "start $(date -Is) on $(hostname)"
for s in 1 2 3 4 5; do run_seed "$s" & done
wait
echo "all done $(date -Is)"
