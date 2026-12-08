#!/bin/bash
# Table 2 at p = 500 / 1000 / 2000 with a reduced set of variables (special treatment, t2sub_v2_run.py): generate the p = 1000 and
# p = 2000 datasets (deterministic in the seed; existing folders are skipped), then step 1 and step 2 on the roles and scr20 sets,
# without and with the treatment / outcome mask, seeds 1-3. CPU only.
#SBATCH -J t2sub_v2
#SBATCH -p ws-ia
#SBATCH -c 24
#SBATCH --mem=100G
#SBATCH -t 8:00:00
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
set -uo pipefail
R=/home/jianxu.chen/cbio7401_sigma_repro
C=$R/runs/t2sub_v2/code
PY=${PY_GPU:?set PY_GPU to the Python of the GPU environment, see README}
export PYTHONIOENCODING=utf-8 TQDM_MININTERVAL=60 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
cd "$R"
echo "start $(date -Is) on $(hostname)"
for p in 1000 2000; do
  for s in 1 2 3 4 5 6 7 8 9 10; do
    "$PY" "$C/make_datasets.py" --table2 --p $p --seeds $s --out "$R/data/table2" > "$R/runs/t2sub_v2/gen_p${p}_s${s}.log" 2>&1 &
  done
  wait
  echo "generated p=$p $(date -Is): $(ls -d $R/data/table2/T2-p${p}_s* | wc -l) folders"
done
DS=$(ls -d $R/data/table2/T2-p500_s* $R/runs/sigma_r3/data_t2/T2-p500_s* $R/data/table2/T2-p1000_s* $R/data/table2/T2-p2000_s*)
echo "datasets: $(echo $DS | wc -w)"
"$PY" "$C/t2sub_v2_run.py" --out "$R/runs/t2sub_v2/runs" --step1 "$C/sg_rma_step1_imputation_vae.py" \
    --step2 "$C/sg_rma_step2_structure_discovery.py" --workers 24 $DS
echo "all done $(date -Is)"
