#!/bin/bash
# Pilot, CPU part: the archived runs were all on CPU ("..._cpu"), and float32 rounding of h(W) differs by device.
# Archived stage2_explore.py, logged run 4 settings, archived data, three torch seeds, CPU.
#SBATCH -J pilot_cpu
#SBATCH -p ws-ia
#SBATCH -c 12
#SBATCH --mem=40G
#SBATCH -t 23:30:00
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
set -uo pipefail
P=/home/jianxu.chen/cbio7401_sigma_repro
R=$P/runs/pilot_r1
PY=${PY_GPU:?set PY_GPU to the Python of the GPU environment, see README}
export PYTHONIOENCODING=utf-8 TQDM_MININTERVAL=300 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$R"
echo "start $(date -Is) on $(hostname)"
for s in 1 2 3; do
  "$PY" code/run_stage2_seeded.py "$s" code/stage2_explore.py --data_dir "$P/runs/archive_run4_repeat/data" \
    --output_dir_base out_cpu --run_id "cpu_run4_s$s" --device cpu --lr 1e-5 --alpha 0.01 --lambda_init 1 \
    --lambda_factor 5 --lambda_max 1e6 --epochs 150000 --patience 500 --h_thresh 1e-8 --batch_size 0 --hidden_mult 3 \
    --mlp_layers 3 --clip_grad 1 --threshold 0.03 > "cpu_s$s.log" 2>&1 &
done
wait
echo "all done $(date -Is)"
