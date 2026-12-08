#!/bin/bash
# G: archived stage2_explore.py at run 4's logged settings on our four p = 20 Table 4 datasets, CPU, torch seeds 1-3.
# Cross-check: the archived data, torch seed 1, on this machine's CPU (seed 1 on student-lab is in runs/pilot_r1).
# One thread per run: more threads do not speed this up on this EPYC. No GPU is used.
#   setsid nohup bash code/sigma_r2_g_cpu.sh > g_driver.log 2>&1 < /dev/null &
set -uo pipefail
R=/mnt/hdd2/Jianxu/projects/cbio7401_sigma_repro/runs/sigma_cpu_r1
PY=${PY_GPU:?set PY_GPU to the Python of the GPU environment, see README}
export PYTHONIOENCODING=utf-8 TQDM_MININTERVAL=300 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
cd "$R"
run4="--lr 1e-5 --alpha 0.01 --lambda_init 1 --lambda_factor 5 --lambda_max 1e6 --epochs 150000 --patience 500 --h_thresh 1e-8 --batch_size 0 --hidden_mult 3 --mlp_layers 3 --clip_grad 1 --threshold 0.03"
echo "start $(date -Is) on $(hostname)"
for spec in LowDim-L:dataset_p20_n6000_k3_par1_chn3_seed2025 LowDim-N:dataset_p20_n6000_k3_par1_chn3_seed2025 \
            LowDim-P:dataset_p20_n6000_k3_par2_chn2_seed2025 LowDim-D:dataset_p20_n6000_k3_par1_chn6_seed2025; do
  ds=${spec%%:*}; name=${spec#*:}
  for s in 1 2 3; do
    nohup "$PY" code/run_stage2_seeded.py "$s" code/stage2_explore.py --data_dir "data_g/$ds" --dataset_name "$name" \
      --output_dir_base out_g --run_id "${ds}_s$s" --device cpu $run4 > "g_${ds}_s$s.log" 2>&1 &
  done
done
nohup "$PY" code/run_stage2_seeded.py 1 code/stage2_explore.py --data_dir data --output_dir_base out_cross \
  --run_id rtx_cpu_s1 --device cpu $run4 > cross_s1.log 2>&1 &
wait
echo "all done $(date -Is)" | tee ALL_DONE
