#!/bin/bash
# Paper Dataset 1 control: retrain the archived stage2_explore.py, unchanged, at the logged settings of archived run 4,
# on the archived imputed data. Each process differs only in its torch seed.
#   sbatch --export=ALL,SEEDS="1 2 3" archive_run4_repeat.sbatch
#SBATCH -J r4_repeat
#SBATCH -p ws-ia
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=50G
#SBATCH -t 23:30:00
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
set -uo pipefail
R=/home/jianxu.chen/cbio7401_sigma_repro/runs/archive_run4_repeat
PY=${PY_GPU:?set PY_GPU to the Python of the GPU environment, see README}
export PYTHONIOENCODING=utf-8 TQDM_MININTERVAL=300 OMP_NUM_THREADS=3
cd "$R"
echo "start $(date -Is) on $(hostname) seeds=$SEEDS"
for s in $SEEDS; do
  "$PY" code/run_stage2_seeded.py "$s" code/stage2_explore.py --data_dir data --output_dir_base out \
    --run_id "run4_rep_s$s" --device cuda --lr 1e-5 --alpha 0.01 --lambda_init 1 --lambda_factor 5 --lambda_max 1e6 \
    --epochs 150000 --patience 500 --h_thresh 1e-8 --batch_size 0 --hidden_mult 3 --mlp_layers 3 --clip_grad 1 \
    --threshold 0.03 > "log_s$s.txt" 2>&1 &
done
wait
echo "all done $(date -Is)"
