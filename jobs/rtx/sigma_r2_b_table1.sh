#!/bin/bash
# B: Table 1 on the archived dataset, retrained from the archived inputs. Archived steps 4 and 5, unchanged, with the logged
# step-4 configuration (5 folds, 50 epochs, lr 1e-4, batch 128, hidden 128, weight decay 1e-5, mean_std; all are the
# script defaults), the archived 100 DAG samples and the two pathways of the paper. Three repeats differ in PYTHONHASHSEED,
# which drives the fold seeds; the archived run does not record its own. 32 workers each. No GPU.
#   setsid nohup bash code/sigma_r2_b_table1.sh > b_driver.log 2>&1 < /dev/null &
set -uo pipefail
R=/mnt/hdd2/Jianxu/projects/cbio7401_sigma_repro/runs/sigma_cpu_r1/table1_archive
PY=${PY_GPU:?set PY_GPU to the Python of the GPU environment, see README}
NAME=dataset_p20_n1000_k2_par1_chn1_seed123
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONIOENCODING=utf-8
cd "$R"
echo "start $(date -Is) on $(hostname)"

run_rep() {
  local h=$1 d=$R/rep_h$h
  mkdir -p "$d"
  ln -sf "$R"/input/* "$d/"
  PYTHONHASHSEED=$h "$PY" code/sg_rma_step4_auxiliary_estimation_temp.py --base_dir "$d" \
    --imputed_data_file "${NAME}_data_imputed_vae.csv" --stable_paths_file stable_paths_reconstructed.json \
    --dag_samples_file "${NAME}_dag_samples_100.npz" --metadata_file "${NAME}_metadata.json" \
    --output_suffix _fresh --parallel --max_workers 32 > "$d/step4.log" 2>&1 || echo "[FAIL step4] h=$h"
  echo "[step4 done] h=$h $(date -Is)"
  PYTHONHASHSEED=$h "$PY" code/sg_rma_step5_effect_estimation.py --base_dir "$d" \
    --step4_pred_file "step4_aux_results_${NAME}_fresh/${NAME}_step4_predictions_final.json" \
    --stable_paths_file stable_paths_reconstructed.json --imputed_data_file "${NAME}_data_imputed_vae.csv" \
    --metadata_file "${NAME}_metadata.json" --output_suffix _fresh > "$d/step5.log" 2>&1 || echo "[FAIL step5] h=$h"
  echo "[step5 done] h=$h $(date -Is)"
}

for h in 0 1 2; do run_rep "$h" & done
wait
echo "all done $(date -Is)" | tee ALL_DONE
