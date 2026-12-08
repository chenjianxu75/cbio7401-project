#!/bin/bash
#SBATCH -J t2_sigma
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=85G
#SBATCH -t 08:00:00
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
# Table 2: SIGMA step 1 (VAE), step 2 (Flow-SEM, paper settings; full-batch gradient via ACCUM slices) and the
# discovery / Path F1 read-outs for every dataset folder named in $LIST (under data/table2). Skips finished stages.
set -uo pipefail
R=/home/jianxu.chen/cbio7401_sigma_repro
PY=${PY_GPU:?set PY_GPU to the Python of the GPU environment, see README}
LIST=${LIST:-$R/jobs/t2_list.txt}
export SIGMA_ACCUM_CHUNKS=${ACCUM:-3} SIGMA_SEED=0 PYTHONIOENCODING=utf-8 TQDM_MININTERVAL=60 OMP_NUM_THREADS=8
cd "$R"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
echo "start $(date -Is) on $(hostname) list=$LIST accum=$SIGMA_ACCUM_CHUNKS"
for name in $(grep -v '^#' "$LIST"); do
  d="$R/data/table2/$name"
  ds=$(sed -n 's/.*"dataset_id": "\([^"]*\)".*/\1/p' "$d/repro_dataset.json")
  export SIGMA_DATA_DIR=. SIGMA_DATASET_NAME="$ds"
  t0=$(date +%s)
  if [ ! -f "$d/${ds}_data_imputed_vae.csv" ]; then
    (cd "$d" && "$PY" "$R/code/sigma/sg_rma_step1_imputation_vae.py" > step1.log 2>&1) || { echo "[FAIL step1] $name"; continue; }
  fi
  t1=$(date +%s)
  if [ ! -f "$d/step2_structure_results/${ds}_adj_weighted.csv" ]; then
    (cd "$d" && "$PY" "$R/code/sigma/sg_rma_step2_structure_discovery.py" > step2.log 2>&1) || { echo "[FAIL step2] $name"; continue; }
  fi
  t2=$(date +%s)
  "$PY" code/sigma/eval_sigma_discovery.py --dataset-dir "$d" --paths > "$d/eval.log" 2>&1 || echo "[FAIL eval] $name"
  t3=$(date +%s)
  echo "[done] $name step1=$((t1-t0))s step2=$((t2-t1))s eval=$((t3-t2))s"
  grep -E 'fixed_tau|posterior_maj|oracle_tau' "$d/eval.log"
done
echo "all done $(date -Is)"
