#!/bin/bash
# Pilot, GPU part: (1) speed and memory at each p; (2) archived stage2_explore.py at the logged run 4 settings on our
# Table 4 LowDim-L, three torch seeds.
#SBATCH -J pilot_gpu
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=80G
#SBATCH -t 4:00:00
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
set -uo pipefail
P=/home/jianxu.chen/cbio7401_sigma_repro
R=$P/runs/pilot_r1
PY=${PY_GPU:?set PY_GPU to the Python of the GPU environment, see README}
export PYTHONIOENCODING=utf-8 TQDM_MININTERVAL=120 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$R"
echo "start $(date -Is) on $(hostname)"
"$PY" code/bench_flowsem.py --stage2 code/stage2_explore.py --batched-dir code --out bench_flowsem.csv > bench.log 2>&1
echo "bench done $(date -Is)"
D=$P/data/table4/LowDim-L_s2025
for s in 1 2 3; do
  "$PY" code/run_stage2_seeded.py "$s" code/stage2_explore.py --data_dir "$D" \
    --dataset_name dataset_p20_n6000_k3_par1_chn3_seed2025 --output_dir_base out_lowdimL --run_id "lowdimL_run4_s$s" \
    --device cuda --lr 1e-5 --alpha 0.01 --lambda_init 1 --lambda_factor 5 --lambda_max 1e6 --epochs 150000 \
    --patience 500 --h_thresh 1e-8 --batch_size 0 --hidden_mult 3 --mlp_layers 3 --clip_grad 1 --threshold 0.03 \
    > "lowdimL_s$s.log" 2>&1 &
done
wait
echo "all done $(date -Is)"
