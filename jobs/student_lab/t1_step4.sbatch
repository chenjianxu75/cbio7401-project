#!/bin/bash
#SBATCH -J t1_step4
#SBATCH -p ws-ia
#SBATCH -c 24
#SBATCH --mem=100G
#SBATCH -t 23:00:00
#SBATCH -o /home/jianxu.chen/cbio7401_sigma_repro/logs/%x_%j.out
# Table 1 (LowDim-L): SIGMA step 4 (archived sg_rma_step4_auxiliary_estimation_temp.py, unchanged) for the three
# selected pathways over all supporting DAGs of the 1000-DAG posterior sample, 24 CPU worker processes.
set -euo pipefail
R=/home/jianxu.chen/cbio7401_sigma_repro
PY=${PY_DECI:?set PY_DECI to the Python of the DECI environment, see README}
D=$R/data/table4/LowDim-L_s2025
DS=dataset_p20_n6000_k3_par1_chn3_seed2025
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES="" PYTHONIOENCODING=utf-8
cd "$R"
echo "start $(date -Is) on $(hostname), $(nproc) cpus"
"$PY" code/sigma/sg_rma_step4_auxiliary_estimation_temp.py \
  --base_dir "$D" --imputed_data_file "${DS}_data_imputed_vae.csv" \
  --stable_paths_file table1/selected_paths.json \
  --dag_samples_file "step2_structure_results/dag_samples_for_bma/${DS}_dag_samples_1000.npz" \
  --metadata_file "${DS}_metadata.json" --output_suffix _table1 --parallel --max_workers 24
echo "step4 done $(date -Is)"
