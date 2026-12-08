#!/bin/bash
#SBATCH -J deci_expA
#SBATCH -p cscc-cpu-p
#SBATCH -q cscc-cpu-qos
#SBATCH -c 60
#SBATCH --mem=100G
#SBATCH -t 23:00:00
#SBATCH --exclude=cn-04
#SBATCH -o /nfs-stor/%u/logs/%x_%j.out
# Experiment A, DECI baseline: one causica fit per dataset listed in $LIST (dataset folder names under data/table4),
# PAR fits at a time with THREADS threads each. Results: data/table4/<name>/baselines/deci/.
set -uo pipefail
R=/nfs-stor/$USER/projects/cbio7401_sigma_repro
PY=${PY_DECI:?set PY_DECI to the Python of the DECI environment, see README}
LIST=${LIST:-$R/jobs/deci_list.txt}
PAR=${PAR:-5}
THREADS=${THREADS:-12}
MAXSTEPS=${MAXSTEPS:-20000}
cd "$R"
echo "start $(date -Is) on $(hostname), list=$LIST par=$PAR threads=$THREADS maxsteps=$MAXSTEPS"
run_one() {
  name="$1"; d="$R/data/table4/$name"; out="$d/baselines/deci"
  if [ -f "$out/result.json" ]; then echo "[skip] $name"; return 0; fi
  mkdir -p "$out"
  ds=$(ls "$d" | sed -n 's/_data_imputed_vae.csv$//p')
  t0=$(date +%s)
  "$PY" code/baselines/run_deci.py --data "$d/${ds}_data_imputed_vae.csv" --truth "$d/${ds}_adj.csv" \
      --out "$out" --max-steps "$MAXSTEPS" --max-minutes 1260 --threads "$THREADS" > "$out/run.log" 2>&1
  rc=$?
  echo "[rc=$rc] $name $(( $(date +%s) - t0 ))s $(grep -m1 '^deci:' "$out/run.log")"
}
export -f run_one
export R PY THREADS MAXSTEPS
grep -v '^#' "$LIST" | sed '/^$/d' | xargs -P "$PAR" -I{} bash -c 'run_one {}'
echo "all done $(date -Is)"
