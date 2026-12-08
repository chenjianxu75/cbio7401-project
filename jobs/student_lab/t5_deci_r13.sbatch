#!/bin/bash
# Table 5 baselines (2026-11-25), round r13: DECI at p = 200 with the edge-existence logits initialised at -1.1 (run_deci_r9.py;
# 25 expected parents per node at the start, as causica's default gives at p = 100). The r12 runs (default init, float64) had edge
# probabilities near 0.05 with no information (AUROC 0.50) at steps 1000 and 1500.
# 4 runs at once (HigDim-S/D x VAE/mean input), float32, 3000 steps, causica defaults otherwise, gradient clipping 1.0, seed 234,
# read-outs also at steps 500-2500 (sibling folders _at<step>), 6 threads each.
# Results: runs/sigma_r3/data_stated/<dataset>/baselines/deci_in<input>_st3000_s234_lr1_g500_init-1.1[_at<step>]/; finished runs are skipped.
#SBATCH -J t5_deci_r13
#SBATCH -p ws-ia
#SBATCH -c 24
#SBATCH --mem=100G
#SBATCH -t 04:00:00
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
set -uo pipefail
R=/home/jianxu.chen/cbio7401_sigma_repro
PY=${PY_DECI:?set PY_DECI to the Python of the DECI environment, see README}
export R PY PYTHONPATH=$R/pylib CUDA_VISIBLE_DEVICES="" TQDM_DISABLE=1 PYTHONIOENCODING=utf-8 PYTHONHASHSEED=0
cd "$R"
echo "start $(date -Is) on $(hostname)"
deci_task() {
  name=$1; inp=$2; d="$R/runs/sigma_r3/data_stated/$name"
  ds=$(ls "$d" | sed -n 's/_data_imputed_vae.csv$//p')
  if [ "$inp" = mean ]; then data="$R/runs/sigma_r3/data_stated_raw/$name/${ds}_data_imputed_mean.csv"; else data="$d/${ds}_data_imputed_vae.csv"; fi
  out="$d/baselines/deci_in${inp}_st3000_s234_lr1_g500_init-1.1"
  if [ -f "$out/result.json" ]; then echo "[skip] $out"; return 0; fi
  mkdir -p "$out"; t0=$(date +%s)
  OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 "$PY" code/baselines/run_deci_r9.py --grad-clip 1.0 --data "$data" \
      --truth "$d/${ds}_adj.csv" --out "$out" --max-steps 3000 --max-minutes 220 --threads 6 --seed 234 --lr-scale 1 \
      --guard-every 500 --init-exist-logit -1.1 --print-every 250 --snapshots 500,1000,1500,2000,2500 > "$out/run.log" 2>&1
  echo "[rc=$?] $name deci $inp $(( $(date +%s) - t0 ))s $(grep -m1 '^deci:' "$out/run.log")"
}
export -f deci_task
for t in "HigDim-S_s123 vae" "HigDim-S_s123 mean" "HigDim-D_s123 vae" "HigDim-D_s123 mean"; do
  bash -c "deci_task $t" &
done
wait
echo "all done $(date -Is)"
