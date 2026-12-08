#!/bin/bash
# Table 2 exploration (2026-11-02): SIGMA's step 2 on reduced variable sets of the 13 p = 500 datasets (code/t2sub_run.py), CPU only.
#SBATCH -J t2sub
#SBATCH -p ws-ia
#SBATCH -c 20
#SBATCH --mem=60G
#SBATCH -t 4:00:00
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
set -uo pipefail
P=/home/jianxu.chen/cbio7401_sigma_repro
C=$P/runs/t2sub/code
PY=${PY_GPU:?set PY_GPU to the Python of the GPU environment, see README}
export PYTHONIOENCODING=utf-8 TQDM_MININTERVAL=60 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
echo "start $(date -Is) on $(hostname)"
"$PY" "$C/t2sub_run.py" --out "$P/runs/t2sub/runs" --step2 "$C/sg_rma_step2_structure_discovery.py" --workers 20 \
  "$P"/data/table2/T2-p500_s{1,2,3,4,5,6,7,8,9,10} "$P"/runs/sigma_r3/data_t2/T2-p500_s{123,124,125}
echo "all done $(date -Is)"
