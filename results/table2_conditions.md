# Table 2 (p = 500): which conditions give the paper's magnitude when only X, M and Y are scored

2026-11-02. Every row scores the generator's X, Y and mediators (7-9 nodes, about 10 true edges). Mean (SE over datasets).
Rows 1, 2, 8 and 9: the 12 datasets with a whole-graph SIGMA run. Rows 3-7: all 13 datasets (seeds 1-10 and 123-125), three training seeds
each. Sources: `results/table2_subgraph_explore_summary.csv`, `results/table2_subset_summary.csv`, `results/table2_subset_tau_curves.csv`.

| # | Condition | Adj F1 | Orient F1 | Path F1, whole paths | Path F1, edges on paths | PSS Path F1 (>= 0.15) |
|---|---|---|---|---|---|---|
| | **paper** | **0.603 (0.044)** | **0.541 (0.051)** | **0.587 (0.047)** | | |
| 1 | SIGMA on all 500 variables (as run so far), tau with best orientation F1 on the subgraph | 0.654 (0.020) | 0.477 (0.025) | 0.207 | 0.539 | none (no DAG sample) |
| 2 | row 1, directions set by roles (edges leave X, enter Y) | 0.681 (0.027) | 0.652 (0.026) | 0.318 | 0.629 | none |
| 3 | 20 screened variables + "X has no parents, Y no children" in training, tau = 0.03 | 0.602 (0.040) | 0.570 (0.039) | 0.293 | 0.351 | 0.187 |
| 4 | row 3, tau by the paper's rule on the 20 variables | 0.578 (0.040) | 0.552 (0.036) | 0.198 | 0.240 | 0.187 |
| 5 | row 3, each metric at its own best tau (upper bound) | 0.699 | 0.667 | 0.459 | | |
| 6 | X, M, Y only + the same knowledge, tau = 0.03 | 0.638 (0.041) | 0.577 (0.045) | 0.316 | 0.378 | 0.387 |
| 7 | 50 screened variables, no knowledge, directions by roles, tau on the subgraph | 0.719 (0.031) | 0.692 (0.034) | 0.418 | 0.588 | 0.021 |
| 8 | trivial graph: every pair connected, both directions | 0.620 | 0.367 | 0.019 | 0.438 | |
| 9 | trivial graph: X -> every M -> Y, plus X -> Y | 0.823 | 0.823 | 0.597 | 0.806 | |

- Screening: X and Y plus the variables with the largest absolute correlation with X or Y in the step-1 imputed table. The 20-variable set
  keeps 4.5 of the 5.3 mediators on average, the 50-variable set 5.0.
- "Knowledge" is a training mask (`SIGMA_NO_PARENTS` / `SIGMA_NO_CHILDREN`, step 2): the treatment gets no parents and the outcome no
  children. Those runs are read in the model's own convention (W[i, j] as j -> i).
- PSS Path F1 follows the paper's pipeline: 1000 DAGs drawn with step 2b's rule, X -> Y paths with frequency >= 0.15. It needs the reduced
  sets; on all 500 variables step 2b draws no acyclic sample.
- About 90 combinations were scored (`code/table2_subgraph_explore.py`, `code/table2_subset_score.py`), so a close match is weak evidence.
- On so few nodes the trivial row 8 already reaches adjacency F1 0.62; orientation F1 and Path F1 carry the information.
- Training time: 25 s (X, M, Y), 80 s (20 variables) and 440 s (50 variables) per run on one CPU core, against about 30 min on a GPU for all 500.
- Closest on all three metrics at once (`code/table2_conditions_check.py`: 318 condition x Path F1 definition pairs, ranked by the largest
  distance in paper SEs): row 1 with Path F1 over edges on paths, 0.654 / 0.477 / 0.539, each within 1.3 paper SEs. This is SIGMA as already
  run on all 500 variables, with no change, read by the Table 5 rule on the subgraph. Its tau is 0.001-0.012, so on average 87% of the
  subgraph's node pairs are adjacent (all of them in 5 of 12 datasets): its adjacency F1 is close to the complete graph's (row 8), its
  orientation and Path F1 are above row 8.
- 2026-11-24, wider search with fixed tau up to 0.5 (`code/table2_sparse_select.py`, 8064 read-outs; `results/table2_sparse_select.csv`):
  - Closest: the whole-graph runs at fixed tau = 0.010, directions by roles, Path F1 over the edges on paths: 0.615 (0.029) / 0.573 (0.032) /
    0.560 (0.029), within 0.7 paper SEs on every metric.
  - The same rule at p = 1000 (2 datasets): 0.524 / 0.482 / 0.364 (paper 0.548 / 0.479 / 0.521).
  - With whole paths, the best is 1.46 paper SEs away (X/M/Y + mask, each run at its best-Path-F1 tau: 0.637 / 0.615 / 0.519).
- With whole paths no pair comes within 3 paper SEs on all three metrics; the closest is 0.698 / 0.675 / 0.443 (20 screened variables, no
  knowledge, directions by roles, subgraph tau).
