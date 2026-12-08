# Reproducing SIGMA (NeurIPS 2025)

Code for a CBIO7401 course project at MBZUAI (Fall 2026). It reruns the synthetic experiments of *Decoding Causal
Structure: End-to-End Mediation Pathways Inference* (SIGMA, NeurIPS 2025; [citation](#citation)): causal discovery (the
paper's Fig. 2 and Table 5), pathway effects (Table 1) and scale (Table 2). The results and their discussion are in the
project report. Every difference from the paper and from the authors' archived code is listed, with its reason, in
[`docs/DEVIATIONS.md`](docs/DEVIATIONS.md).

## SIGMA's code is not included

The runs used the SIGMA authors' archived code, which has not been released. This repository holds only the scripts
written for the reproduction (dataset-generation wrappers, baselines, drivers, scoring, aggregation and analyses), the
cluster job scripts and the aggregated results. To rerun the SIGMA parts:

1. Request the code from the paper's corresponding authors. `docs/sigma_archive_sha256.json` lists the archive files
   used here with their sha256, so you can check that you have the same version.
2. Put the archive, unchanged, in `code/sigma_original/`: four scripts load it from there (`table1_baselines_archive.py`,
   `table1_deepmed_sweep.py`, `table1_per_dag.py`, `tests/check_regenerate_archive_dataset.py`).
3. Put a second copy in `code/sigma/`, next to the four scripts already there, and apply the changes listed in
   `docs/DEVIATIONS.md`. The remaining scripts and most job scripts use this copy; the jobs that rerun the archived
   exploration script expect it, unchanged, at `code/stage2_explore.py`.

The batched re-implementation of Flow-SEM used at p >= 1000 (`flowsem_batched.py`, switched on with
`SIGMA_FLOWSEM_IMPL=batched`) is derived from SIGMA's code and is not included either. The dataset generator is part of
SIGMA's code, so generating data also needs it.

## Layout

```
code/sigma/            our scripts around SIGMA's code: dataset generation (make_datasets.py, make_paper_datasets.py),
                       scoring of SIGMA's graphs (eval_sigma_discovery.py) and Monte Carlo ground truth for pathway
                       effects (path_ground_truth.py); SIGMA's patched scripts go here (the unchanged archive goes
                       in code/sigma_original/)
code/baselines/        PC, NOTEARS, ICA-LiNGAM, GraN-DAG and DECI drivers; DeepMed-style mediation baselines (Table 1)
code/common/           graph metrics
code/tests/            checks that the vectorised VAE loss matches the archived step 1 and that the archived generator
                       regenerates the archived dataset (both need SIGMA's code)
code/*.py              drivers, scoring, aggregation and further analyses; each file's docstring says what it reads
                       and writes
configs/               generator settings of the datasets
jobs/                  Slurm and shell scripts used on two Slurm clusters (student_lab, ciai) and a shared GPU server
                       without a scheduler (rtx)
results/               aggregated results (CSV and Markdown)
envs/                  package versions of the three environments
docs/DEVIATIONS.md     differences from the paper and the archive
docs/sigma_archive_sha256.json   the archive files used, with sha256
```

## Experiments and scripts

| Paper item | What is rerun | Main scripts | Results |
|---|---|---|---|
| Fig. 2, Table 5 (discovery) | SIGMA and five baselines on the ten datasets regenerated from the paper's descriptions (seed 123) | `code/sigma/make_paper_datasets.py`, `jobs/student_lab/sigma_r3_paperdata.sbatch`, `jobs/student_lab/t5_sigma_moreseeds.sbatch`, `jobs/student_lab/t5_bl_s123_cpu.sbatch`, `code/run_expA_baselines.py`, `code/aggregate_sigma_r3.py`, `code/score_baselines_s123.py` | `results/sigma_r3_*`, `results/baselines_s123_*` |
| Table 1 (effects) | SIGMA steps 4-5 on the archived dataset, the archived baseline script, and SIGMA on new data from the generator | `jobs/rtx/sigma_r2_b_table1.sh`, `jobs/student_lab/t1_step4.sbatch`, `code/aggregate_sigma_r2.py`, `code/aggregate_table1.py`, `code/table1_baselines_archive.py` | `results/table1*` |
| Table 2 (scale) | SIGMA at p = 500, 1000 and 2000 on data from the generator | `code/sigma/make_datasets.py --table2`, `jobs/student_lab/t2_sigma_gpu_r2.sbatch`, `jobs/student_lab/sigma_r3_t2_p500.sbatch`, `jobs/ciai/t2_sigma_lanes.sbatch`, `jobs/rtx/run_t2_seed.sh`, `code/table2_path_definitions.py` | `results/table2*` |

The further analyses (`baseline_*.py`, `table1_p2_*.py`, `table1_per_dag.py`, `table1_deepmed_sweep.py`, `table2_*.py`,
`table5_*.py`, `t2sub_*.py`, `readout_best_tau.py`, `score_archive_*.py`, `search_paper_dataset_args.py`) explore
settings, read-outs and metric definitions against the printed numbers; each docstring states what is searched.

## Environments

| Environment | Used for | Python | Packages |
|---|---|---|---|
| local | data generation, PC, NOTEARS, ICA-LiNGAM, scoring, aggregation | 3.9.13 | `envs/local.txt`; gcastle in a separate venv (`envs/gcastle.txt`) |
| GPU | SIGMA steps 1-2 | 3.12.14 | `envs/gpu.txt` (torch 2.7.1+cu126) |
| DECI | DECI, GraN-DAG, SIGMA steps 4-5 | 3.10.21 | `envs/deci.txt` (torch 2.0.0 CPU, causica 0.4.5); gcastle 1.0.3 installed into `$R/pylib`, which the job scripts put on `PYTHONPATH` |

The job scripts take the two cluster interpreters from environment variables, so set them in the shell you submit from
(`sbatch` passes the environment on):

```bash
export PY_GPU=/path/to/gpu-env/bin/python
export PY_DECI=/path/to/deci-env/bin/python
```

The project roots in the job scripts (`R=...`) are the paths used for the report; change them to yours. Each script's
header says what it runs, on which inputs and with which `sbatch` options. Jobs that set `C=$R/code_r2` ran an earlier
deployed copy of `code/`, which lacked two optional switches that are off by default (both listed in
`docs/DEVIATIONS.md`).

## Rerunning

With SIGMA's code in place, from the repository root (on Windows the scripts were run with `py -3.9`):

```bash
# datasets (written under runs/ and data/, which are not tracked)
python code/sigma/make_paper_datasets.py --config configs/datasets_paper_seed123.json --variant stated --out runs/sigma_r3/data_stated
python code/sigma/make_datasets.py --table2 --p 500 --seeds 1-10 --out data/table2

# SIGMA, GraN-DAG and DECI: the scripts in jobs/; PC, NOTEARS and ICA-LiNGAM locally
python code/run_expA_baselines.py --root runs/sigma_r3/data_stated --methods pc,notears,icalingam

# scores and tables (read the run outputs, write results/)
python code/aggregate_sigma_r3.py
python code/score_baselines_s123.py
python code/aggregate_table1.py
python code/table2_path_definitions.py
```

`code/fetch_results.ps1` copies finished outputs back from the clusters and never overwrites a local file.

## Not included

- SIGMA's archived code, and the batched Flow-SEM derived from it with its timing benchmark (see above).
- Datasets and run outputs (about 6 GB). Once SIGMA's code is in place, the commands above and the job scripts
  regenerate them.
- The authors' archived data and logged runs. The scripts that read them (`score_archive_*.py`, `sigma_metrics_paper.py`,
  `table1_baselines_archive.py`, `table1_deepmed_sweep.py`, `table5_selection_readout.py`,
  `tests/check_regenerate_archive_dataset.py`) take the archive's location from a constant at the top of the file.
- The project report.

## Citation

```bibtex
@inproceedings{li2025sigma,
  author    = {Li, Yulong and Liu, Xiwei and Tang, Feilong and Hu, Ming and Su, Jionglong and Ge, Zongyuan and Razzak, Imran and Segal, Eran},
  title     = {Decoding Causal Structure: End-to-End Mediation Pathways Inference},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {38},
  year      = {2025}
}
```

## Third-party code

`code/baselines/notears_linear.py` is `linear.py` from the official NOTEARS repository
([xunzheng/notears](https://github.com/xunzheng/notears)), under the Apache License 2.0; its header gives the commit and
hash.
