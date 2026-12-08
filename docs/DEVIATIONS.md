# Deviations, choices and patches

Every place where the reproduction had to choose something the paper does not state, or had to change the archived
code. Code changes are marked `[REPRO PATCH]` in `code/sigma/`; `code/sigma_original/` is untouched.

## Data (paper Section 2, Appendix E, Table 4)

| Item | Paper | Reproduction |
|---|---|---|
| Generator | "randomly sampled DAG (ER) + SEM" | the archived `data_generate.py` (the generator the archived pipeline reads), patched only to expose rho and to write the complete table |
| n | 6000 | 6000 (the archived example dataset has 10,000 rows although named `n1000`) |
| Average in-degree k = 3 | "average in-degree" | `avg_degree` as the archived function expects; its edge probability k/(p-1) gives a mean in-degree of about 1.6 (p >= 50) to 2.1 (p = 20). Matching the variables named in Appendix E gives k = 3 for p >= 100 and k = 2 for p = 50; both match at p = 20 (`code/search_paper_dataset_args.py`), so both are run there |
| rho_nonlin in {0, 0.5} | per Table 4 | passed to the patched `prop_nonlinear` (hard-coded 0.4 in the archive). rho = 0 still has the generator's 10% interaction / moderation terms |
| kappa, ell | Table 4 (kappa in {1,2}, ell in {2,3,6}); Appendix F.1 swaps the two ranges | `configs/datasets_paper_seed123.json`, recovered from the variables named in Appendix E: the paper's ell behaves like the number of nodes on the chain (ell = 6 is `max_chain_mediators` = 4), and some kappa differ from Table 4. Runs of 2026-10-28 used Table 4 literally (ell -> `max_chain_mediators`). Table 2 stays literal (kappa 2, ell 2) because Appendix E names no variables for it |
| NDE / NIE ranges | "target SD ranges" [0.2,0.4] / [0.15,0.3] | passed as the generator's raw-effect targets (it has no SD targets); realised effects can fall outside |
| Categorical children | - | archived generator adds the same shift to every category logit, so categorical children carry no parent signal (kept as is) |
| Seeds | not stated | generator seed 123 for the paper's datasets: it gives the treatment and outcome named in Appendix E for all nine described datasets and 34 of the 37 named mediators, and regenerates the archived dataset exactly. Runs of 2026-10-28, and the baselines so far, used seed 2025. Table 2: seeds 1-10, and 123-125 at p = 500 |
| Table 5 "Dataset k" | no mapping given | Dataset k = row k of Table 4 (Fig. 2 also shows names that are not in Table 4: HigDim-C, HigDim-P) |

## SIGMA pipeline

| Step | Issue | What we did |
|---|---|---|
| 1 VAE imputation | archived `__main__` never seeds torch | seed 0 (`SIGMA_SEED`) |
| 1 | node-type keys ('6') do not match column names ('V6'), so the intended standardization never happens; on heavy-tailed data (MidDim-C, Table 2 p=500 seed 1, ...) the VAE overflows and the imputed table is NaN | archived behaviour kept wherever it works; where it yields NaN the run is repeated with `SIGMA_STEP1_STANDARDIZE_FIX=1` (standardizes as intended) and a `STEP1_FALLBACK_USED` marker is written |
| 1 | per-column Python loss loop is ~20 s/epoch at p = 500 | `SIGMA_STEP1_FAST_LOSS=1`: vectorised loss, equal to the loop (rel. diff <= 3e-7, gradients <= 8e-7; `code/tests/check_step1_fast_loss.py`); used for every step-1 run started after 2026-10-28 15:10 (recorded in `sigma_timing.json` / job logs) |
| 2 Flow-SEM | archived `__main__` uses 350k epochs, lr 1e-5, lambda0 1, alpha 0, patience 1000 | paper Appendix F.1 values (= the function defaults): 1000 epochs, lr 1e-3, lambda0 0.1 x10 to 1e5, h 1e-8, alpha 0.01, clip 1, patience 100, 2-layer MLP, hidden multiplier 2, full batch |
| 2 | p = 500 full batch does not fit a 32 GB GPU | `SIGMA_ACCUM_CHUNKS`: the full batch is split for memory and the gradients accumulated; identical update (max |dW| 5.6e-9 after 20 epochs) |
| 2 | at p = 1000 the per-node loop launches ~10^6 kernels per epoch | `SIGMA_FLOWSEM_IMPL=batched` (`flowsem_batched.py`): same parameters / likelihood with stacked weights; loss identical, gradients <= 5e-7 (`code/tests/check_flowsem_batched.py`); used only for p >= 1000 |
| 2 | dense model needs about 2p^3 parameters (p = 2000: 1.6e10 parameters, about 256 GB with Adam) | p = 2000 cannot be run as specified on any available GPU; reported as infeasible |
| 2 | Table 2 exploration only (2026-11-02): background knowledge for the treatment and outcome | `SIGMA_NO_PARENTS` / `SIGMA_NO_CHILDREN` zero rows / columns of W (in the model, row i holds node i's parents); off by default, where the code gives the same W as before bit for bit (checked on a small case); used only by `code/t2sub_run.py` |
| 2b | edge probability sigmoid(|W|) is 0.5-0.6 because |W| < 0.5; top-3 per row | unchanged (1000 samples, seed 42) |
| W orientation | the model uses W[i, j] for "x_j feeds node i" (j -> i); all archived downstream scripts read i -> j | archived reading kept as primary; the transposed reading is reported as a diagnostic |
| Graph read-out for Fig. 2 | not stated; the archive's only scorer picks tau on a grid by maximising causal accuracy against the truth, but the printed "Dataset 1" values correspond to the tau with the best orientation F1 | primary from 2026-11-01: the best-orientation-F1 tau on the archive's 100-point grid (`np.linspace(0.001, 0.1, 100)`), the rule that gives the paper's Dataset 1 row exactly; it uses the truth, so it is an upper bound. Also reported: fixed tau = 0.03 (step 2 default). The runs of 2026-10-28 also list the posterior-majority graph of the 1000 DAG samples and the archive's oracle tau. Two other readings also give the Dataset 1 row exactly: causal accuracy at its own best tau, and the best of the archive's eight step-2 configurations (Dataset 1 is that best run). Both are in `results/table5_selection_readout.csv` |
| 3 Path stability | main text tau = 0.15, Appendix F.1 says 5% | step 3 run with 0.05 (keeps everything); Path F1 reported at 0.15 and 0.05 |
| 4 / 5 | `step4_..._temp.py` (binary and continuous X) and `sg_rma_step5_effect_estimation.py`, unchanged | run with 24 CPU workers on student-lab, `PYTHONHASHSEED=0` (fold seeds use `hash()`) |

## Metrics

* Adjacency F1, orientation F1, causal accuracy as in DECI (Geffner et al. 2022), the trio the paper cites:
  `code/common/metrics.py`. An undirected or 2-cycle edge counts as unoriented (half credit in causal accuracy).
  The archive's `calculate_metrics` (directed TP regardless of the reverse edge) is also stored for SIGMA.
* From 2026-11-01 SIGMA is scored with the definitions recovered from the paper's Dataset 1 row (`code/sigma_metrics_paper.py`): adjacency
  and orientation F1 as in the archive's `calculate_metrics`, causal accuracy = balanced accuracy of directed edges over the off-diagonal
  entries, (TPR + TNR) / 2. The archive's scorer computes directed recall under that name (0.6296 on Dataset 1, paper 0.7695). The
  baselines still have the earlier metrics and will need these when they are rerun.
* Path F1 (Table 2) is not defined in the paper or the archive. We use the F1 between the set of true simple
  X -> ... -> Y paths (>= 3 nodes, <= 10 edges, as step 3 enumerates) and the predicted set (paths of a read-out graph,
  or paths with PSS >= tau over the posterior samples). `code/table2_path_definitions.py` scores other readings; these are guesses.

## Baselines

* Not specified in the paper. Library defaults: PC (causal-learn, Fisher-z, alpha 0.05), NOTEARS linear (official
  code, lambda1 0.1, w-threshold 0.3), ICA-LiNGAM (lingam), GraN-DAG (gcastle 1.0.3 defaults, 100k iterations, CPU),
  DECI (causica 0.4.5 default Gaussian config, 20k steps). All read SIGMA's step-1 imputed table, z-scored.
* DECI: with causica 0.4.5 defaults it diverged to NaN at about step 5,000 on every dataset with p >= 50.
  - The divergence step is the same with and without clipping, so it looks schedule-driven, not data-driven.
  - The primary DECI column therefore uses the same defaults plus gradient clipping 1.0 (the value SIGMA's own step 2
    uses) and a guard that restores the last finite parameter state (saved every 500 steps) when training diverges.
    `stopped_by` and `diverged_at_step` are recorded in each `result.json`.
  - The plain-default runs are kept as `baselines/deci`; for p >= 50 they end with an empty graph.
  - On HigDim-S and HigDim-D (p = 200) the clipped run also turned NaN, before the guard's first snapshot at step 500,
    so there was no finite trained state to restore and no graph (`run.log` ends in a ValueError from a NaN
    location parameter). These two DECI cells are empty and the DECI mean is over the other 8 datasets (column `n`).
* 2026-11-24: all five rerun on the paper's data (seed 123, stated settings) with the same defaults, scored with the paper's metrics.
  - PC, NOTEARS and ICA-LiNGAM ran locally; GraN-DAG and DECI (clip 1.0 + guard) ran on student-lab CPU, job 322339.
  - Results: `results/baselines_s123_*.csv`.
* Table 1, the paper's own baselines: the archived `table2.py` unchanged, on the archived DAE-imputed data it names.
  - Its DeepMed is unseeded, so torch seeds and the archive's data files are swept (`code/table1_deepmed_sweep.py`).
  - Its SEs are random placeholders and cannot be reproduced.
* GraN-DAG: run on CPU (student-lab) for all datasets; an earlier laptop GPU run on LowDim-L is kept as
  `grandag_laptop_gpu_run` (adjacency F1 0.40 vs 0.33 on CPU: GraN-DAG is not deterministic across devices).
* Table 1 baselines: the archived `table2.py` fits plug-in regressions without covariates and draws its SEs at random
  (`np.random.uniform`); it prints that the SEs are placeholders. We implement the DeepMed estimator (efficient
  influence function, 5-fold cross-fitting) with DNN / Lasso / RF / GBM nuisances; adjustment set = true parents of
  A, M, Y that are not descendants of A (also run without covariates, and on the complete data).

## Table 2 runs

* p = 500 (student-lab, RTX 5000 Ada 32 GB): seeds 1-10 in one job. Seed 3: step 2 hit a NaN/Inf loss at epoch 994
  and the archived code stops without writing W, so that seed has no graph; it is listed as a failure, not re-run
  with other settings.
* p = 500, seeds 123-125 (student-lab job 259205, 2026-11-01): same settings, about 32 min per seed, no NaN and no step 1 fallback.
* Exploration, not the paper's procedure (student-lab job 261587, 2026-11-02, CPU): step 2 at the Appendix settings on reduced variable
  sets of the 13 p = 500 datasets: X, Y and the mediators; X, Y and the 18 or 48 variables most correlated with them. Each with and without
  the treatment / outcome mask, three seeds, 234 runs, none failed. Results in `results/table2_conditions.md`.
* p = 1000 (RTX PRO 6000, 96 GB; short-job rule: idle cards, a few hours at most): seeds 1-2 finished. The step 2
  processes of seeds 3 and 4 received SIGTERM at epochs 602 and 860 (not from our scripts; no out-of-memory event)
  and have no result. Seeds 5-10 were not run for lack of compute.
* p = 2000: not run (see the parameter count above).
* `aggregate_table2.py` lists every dataset without a result and the reason, from the copied cluster logs.

## Table 1 design

* The archived Table 1 pathways (V5->V19->V16, V12->V10->V6) belong to the archived dataset whose step-3 output is
  lost. Fresh reproduction: on our LowDim-L, SIGMA's two highest-PSS 3-node pathways (V10->V8->V2, V10->V8->V14)
  and the highest-PSS pathway that is true in the generating graph (V9->V14->V6).
* Ground truth: Monte Carlo (100,000 draws) with the generator's own simulator and the F.2 definition (only M held at
  its counterfactual value); verified to reproduce the generator's stored total-effect truth exactly.
* Bias = estimate - truth. (The paper's Pathway-1 numbers equal truth - estimate.)
