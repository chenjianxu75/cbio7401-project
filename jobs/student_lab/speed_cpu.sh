#!/bin/bash
# CPU speed of the archived stage2_explore.py at run 4 settings, by thread count (300 epochs each).
P=/home/jianxu.chen/cbio7401_sigma_repro/runs
PY=${PY_GPU:?set PY_GPU to the Python of the GPU environment, see README}
export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=''
cd "$P/pilot_r1"
hostname
lscpu | grep 'Model name'
for t in 1 2 4; do
  OMP_NUM_THREADS=$t MKL_NUM_THREADS=$t "$PY" code/run_stage2_seeded.py 1 code/stage2_explore.py \
    --data_dir "$P/archive_run4_repeat/data" --output_dir_base "/tmp/sigma_speed_$t" --run_id "t$t" --device cpu \
    --lr 1e-5 --alpha 0.01 --lambda_init 1 --lambda_factor 5 --lambda_max 1e6 --epochs 300 --patience 500 \
    --h_thresh 1e-8 --batch_size 0 --hidden_mult 3 --mlp_layers 3 --clip_grad 1 --threshold 0.03 > "/tmp/sp_$t.log" 2>&1
  echo "threads=$t $(tr '\r' '\n' < "/tmp/sp_$t.log" | grep -a -o -E '300/300 \[[^,]*, *[0-9.]+(it/s|s/it)' | tail -n 1)"
done
