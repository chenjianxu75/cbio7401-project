#!/bin/bash
# Table 2, reduced-variable runs: seeds 4-13 added at p = 1000 and p = 2000 (same sets, step-1 tables and settings as t2sub_v2;
# sets already built are reused unchanged). New folders s4 ... s13; seeds 1-3 are not touched.
#SBATCH -J t2sub_v2_more
#SBATCH -p ws-ia
#SBATCH -c 24
#SBATCH --mem=100G
#SBATCH -t 6:00:00
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
set -uo pipefail
R=/home/jianxu.chen/cbio7401_sigma_repro
C=$R/runs/t2sub_v2/code_r2
PY=${PY_GPU:?set PY_GPU to the Python of the GPU environment, see README}
export PYTHONIOENCODING=utf-8 TQDM_MININTERVAL=60 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
cd "$R"
echo "start $(date -Is) on $(hostname)"
DS=$(ls -d $R/data/table2/T2-p1000_s* $R/data/table2/T2-p2000_s*)
"$PY" "$C/t2sub_v2_run.py" --out "$R/runs/t2sub_v2/runs" --step1 "$R/runs/t2sub_v2/code/sg_rma_step1_imputation_vae.py" \
    --step2 "$R/runs/t2sub_v2/code/sg_rma_step2_structure_discovery.py" --workers 24 --seeds 4,5,6,7,8,9,10,11,12,13 $DS
echo "all done $(date -Is)"
