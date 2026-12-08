#!/bin/bash
# F: archived stage2_explore.py at run 4's logged settings on the archived data, CPU, eight more torch seeds (4-11).
# Seeds 1-3 are in runs/pilot_r1 (out_cpu).
#SBATCH -J sigma_f
#SBATCH -p ws-ia
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
set -uo pipefail
P=/home/jianxu.chen/cbio7401_sigma_repro/runs
R=$P/sigma_r2
PY=${PY_GPU:?set PY_GPU to the Python of the GPU environment, see README}
export PYTHONIOENCODING=utf-8 TQDM_MININTERVAL=300 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=''
cd "$R"
echo "start $(date -Is) on $(hostname)"
for s in 4 5 6 7 8 9 10 11; do
  "$PY" code/run_stage2_seeded.py "$s" code/stage2_explore.py --data_dir "$P/archive_run4_repeat/data" \
    --output_dir_base out_f --run_id "cpu_run4_s$s" --device cpu --lr 1e-5 --alpha 0.01 --lambda_init 1 \
    --lambda_factor 5 --lambda_max 1e6 --epochs 150000 --patience 500 --h_thresh 1e-8 --batch_size 0 --hidden_mult 3 \
    --mlp_layers 3 --clip_grad 1 --threshold 0.03 > "f_s$s.log" 2>&1 &
done
wait
echo "all done $(date -Is)"
