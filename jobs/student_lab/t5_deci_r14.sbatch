#!/bin/bash
# Table 5 baselines (2026-11-25), round r14: DECI at p = 200 with a sparser start (run_deci_r9.py --init-exist-logit).
# r13 (float32, logits -1.1, i.e. 25 expected parents per node at the start) turned NaN between steps 5 and 30 on all four runs,
# before the NaN guard had kept a state. Two ways round it, VAE input, HigDim-S and HigDim-D:
#   f64  float64 and logits -1.1 (float64 does not overflow: r12 smoke test), NaN guard every 500 steps;
#   f32  float32 and logits -3 (sigmoid(-3) * 0.5 = 0.024, about 5 expected parents; the DAG penalty starts near e^5), guard every 100.
# 3000 steps, causica defaults otherwise, gradient clipping 1.0, seed 234, read-outs also at steps 500-2500 (_at<step>), 6 threads each.
# Results: runs/sigma_r3/data_stated/<dataset>/baselines/deci_invae_st3000_s234_lr1_g<guard>_init<logit>_<f32|f64>[_at<step>]/.
#SBATCH -J t5_deci_r14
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
  name=$1; prec=$2; init=$3; guard=$4; d="$R/runs/sigma_r3/data_stated/$name"
  ds=$(ls "$d" | sed -n 's/_data_imputed_vae.csv$//p')
  out="$d/baselines/deci_invae_st3000_s234_lr1_g${guard}_init${init}_${prec}"
  if [ -f "$out/result.json" ]; then echo "[skip] $out"; return 0; fi
  mkdir -p "$out"; t0=$(date +%s)
  flag=""; [ "$prec" = f64 ] && flag="--float64"
  OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 "$PY" code/baselines/run_deci_r9.py --grad-clip 1.0 \
      --data "$d/${ds}_data_imputed_vae.csv" --truth "$d/${ds}_adj.csv" --out "$out" --max-steps 3000 --max-minutes 220 \
      --threads 6 --seed 234 --lr-scale 1 --guard-every "$guard" --init-exist-logit "$init" $flag --print-every 100 \
      --snapshots 500,1000,1500,2000,2500 > "$out/run.log" 2>&1
  echo "[rc=$?] $name deci $prec init $init $(( $(date +%s) - t0 ))s $(grep -m1 '^deci:' "$out/run.log")"
}
export -f deci_task
for t in "HigDim-S_s123 f32 -3 100" "HigDim-D_s123 f32 -3 100" "HigDim-S_s123 f64 -1.1 500" "HigDim-D_s123 f64 -1.1 500"; do
  bash -c "deci_task $t" &
done
wait
echo "all done $(date -Is)"
