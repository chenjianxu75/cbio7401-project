"""The paper's Table 5 metrics as recovered from its "Dataset 1" row (archived run 4 weights, 0.5263 / 0.4474 / 0.7695).

Adjacency F1 and orientation F1 follow the archive's calculate_metrics. Causal accuracy is the balanced accuracy of directed
edges over the off-diagonal entries, (TPR + TNR) / 2. evaluate_thresholds.py in the archive computes directed recall under the
same name, which gives 0.6296 on Dataset 1, not the 0.7695 printed.

    py -3.9 code/sigma_metrics_paper.py     checks the Dataset 1 row, the threshold rule, and our runs with the rule
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path(r'C:\Users\17811\Desktop\NIPS\NIPS_BMA_EIF_3NODE (2) (1)\NIPS_BMA_EIF_3NODE\synthetic_data_output_revised')
NAME = 'dataset_p20_n1000_k2_par1_chn1_seed123'
GRID = np.round(np.arange(0.001, 0.1001, 0.0001), 4)      # the archive's range, finer than its 100-point grid


def metrics(w: np.ndarray, gt: np.ndarray, tau: float) -> tuple:
    """(adjacency F1, orientation F1, causal accuracy = balanced accuracy of directed edges, directed recall)"""
    b = w > tau
    t = gt.astype(bool)
    off = ~np.eye(len(gt), dtype=bool)
    lu, gu = b | b.T, t | t.T
    tp, fp, fn = np.sum(lu & gu) // 2, np.sum(lu & ~gu) // 2, np.sum(~lu & gu) // 2
    tpd, fpd, fnd, tnd = np.sum(b & t), np.sum(b & ~t & off), np.sum(~b & t), np.sum(~b & ~t & off)
    f1 = lambda a, c, d: 2 * a / (2 * a + c + d) if a else 0.0  # noqa: E731
    tpr, tnr = tpd / (tpd + fnd) if tpd + fnd else 0.0, tnd / (tnd + fpd) if tnd + fpd else 0.0
    return f1(tp, fp, fn), f1(tpd, fpd, fnd), (tpr + tnr) / 2, tpr


def read_w(f: Path) -> np.ndarray:
    w = np.abs(pd.read_csv(f, index_col=0).to_numpy(float))
    np.fill_diagonal(w, 0)
    return w


def best_by(w: np.ndarray, gt: np.ndarray, column: int) -> tuple:
    """Read-out with the tau that maximises one metric on the grid: (tau, adj, ori, ca, recall). Ties go to the largest tau."""
    g = np.array([metrics(w, gt, t) for t in GRID])
    best = g[:, column].max()
    i = np.where(g[:, column] >= best - 1e-12)[0]
    return (GRID[i[-1]], *g[i[-1]], GRID[i[0]])


def main():
    w = read_w(ARCHIVE / 'step2_structure_results' / f'{NAME}_adj_weighted.csv')
    gt = np.loadtxt(ARCHIVE / f'{NAME}_adj.csv', delimiter=',').astype(int)
    print('Dataset 1, archived weights, tau = 0.0148:', np.round(metrics(w, gt, 0.0148), 4), '| paper 0.5263 0.4474 0.7695')
    for label, col in (('causal accuracy', 2), ('orientation F1', 1), ('adjacency F1', 0)):
        tau, a, o, c, r, tau0 = best_by(w, gt, col)
        print(f'  tau maximising {label:16s}: {tau0:.4f}-{tau:.4f}  adj {a:.4f} ori {o:.4f} ca {c:.4f}')


if __name__ == '__main__':
    main()
