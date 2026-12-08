#!/bin/bash
# H: archived stage2_explore.py at run 4's logged settings on the archived data, GPU, early stopping switched off with
# the script's own --patience argument (larger than --epochs). Torch seeds 1-3, the same as the early-stopped GPU runs.
#SBATCH -J sigma_h
#SBATCH -p ws-ia
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH --mem=30G
#SBATCH -t 6:00:00
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
set -uo pipefail
P=/home/jianxu.chen/cbio7401_sigma_repro/runs
R=$P/sigma_r2
PY=${PY_GPU:?set PY_GPU to the Python of the GPU environment, see README}
export PYTHONIOENCODING=utf-8 TQDM_MININTERVAL=300 OMP_NUM_THREADS=2
cd "$R"
echo "start $(date -Is) on $(hostname)"
for s in 1 2 3; do
  "$PY" code/run_stage2_seeded.py "$s" code/stage2_explore.py --data_dir "$P/archive_run4_repeat/data" \
    --output_dir_base out_h --run_id "gpu_nostop_s$s" --device cuda --lr 1e-5 --alpha 0.01 --lambda_init 1 \
    --lambda_factor 5 --lambda_max 1e6 --epochs 150000 --patience 200000 --h_thresh 1e-8 --batch_size 0 --hidden_mult 3 \
    --mlp_layers 3 --clip_grad 1 --threshold 0.03 > "h_s$s.log" 2>&1 &
done
wait
echo "all done $(date -Is)"
