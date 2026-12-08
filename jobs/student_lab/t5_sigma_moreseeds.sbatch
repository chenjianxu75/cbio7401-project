#!/bin/bash
# Table 5, more training seeds: SIGMA step 2 at the Appendix settings on the ten main datasets of the paper's data (seed 123,
# stated), torch seeds 6-15, with the same step-2 script and imputed tables as seeds 1-5 (runs/sigma_r3). Two waves of five
# seeds on one GPU, as in sigma_r3_paperdata.sbatch. New folders step2_s6 ... step2_s15; seeds 1-5 are not touched.
#SBATCH -J t5_moreseeds
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=80G
#SBATCH -t 8:00:00
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
set -uo pipefail
R=/home/jianxu.chen/cbio7401_sigma_repro/runs/sigma_r3
C=$R/code
PY=${PY_GPU:?set PY_GPU to the Python of the GPU environment, see README}
D=$R/data_stated
export PYTHONIOENCODING=utf-8 TQDM_MININTERVAL=60 OMP_NUM_THREADS=3
cd "$R"
echo "start $(date -Is) on $(hostname)"
DATASETS="LowDim-L-k3 LowDim-N-k3 LowDim-P-k3 LowDim-D-k3 MidDim-C MidDim-S MidDim-D MidDim-P HigDim-S HigDim-D"
run_seed() {
  local s=$1 name d ds w
  for name in $DATASETS; do
    d=$D/${name}_s123
    ds=$(sed -n 's/.*"dataset_id": "\([^"]*\)".*/\1/p' "$d/repro_dataset.json")
    w=$d/step2_s$s
    if [ -e "$w" ]; then echo "[skip] $name s$s exists"; continue; fi
    mkdir -p "$w"
    ln -s "$d/${ds}_data_imputed_vae.csv" "$d/${ds}_adj.csv" "$w/"
    (cd "$w" && SIGMA_DATA_DIR=. SIGMA_DATASET_NAME="$ds" SIGMA_SEED="$s" \
       "$PY" "$C/sg_rma_step2_structure_discovery.py" > step2.log 2>&1) || echo "[FAIL step2] $name s$s"
    echo "[step2 done] $name s$s $(date -Is)"
  done
}
for s in 6 7 8 9 10; do run_seed "$s" & done
wait
for s in 11 12 13 14 15; do run_seed "$s" & done
wait
echo "all done $(date -Is)"
