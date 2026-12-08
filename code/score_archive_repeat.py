"""Score step-2 weights trained on the archived Dataset 1 with the archive's metric (read-only).

Scans runs/archive_dataset1/<run>/ for *_adj_weighted.csv and reports each as-is and transposed, at the fixed tau = 0.03
and at the tau with the best orientation F1 on the archive's grid (uses the truth). Reference: archived run 4 gives
0.441 / 0.339 and 0.526 / 0.447; paper Table 5 prints 0.5263 / 0.4474 / 0.7695.

    py -3.9 code/score_archive_repeat.py [--root <folder of runs> --truth <adj.csv> --out <csv>]
Writes results/archive_dataset1_repeat.csv by default.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'code' / 'sigma'))
from readout_best_tau import GRID, scores  # noqa: E402

TRUTH = ROOT / 'runs' / 'archive_dataset1' / 'dataset_p20_n1000_k2_par1_chn1_seed123_adj.csv'


def row(run: str, w: np.ndarray, gt: np.ndarray, reading: str) -> dict:
    grid = np.array([scores((w > t).astype(int), gt) for t in GRID])
    i, f = int(grid[:, 1].argmax()), scores((w > 0.03).astype(int), gt)
    return dict(run=run, reading=reading, fixed_adj=f[0], fixed_ori=f[1], fixed_ca=f[2], best_tau=GRID[i], best_adj=grid[i, 0],
                best_ori=grid[i, 1], best_ca=grid[i, 2], ca_max=grid[:, 2].max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(ROOT / 'runs' / 'archive_dataset1'))
    ap.add_argument('--truth', default=str(TRUTH))
    ap.add_argument('--out', default=str(ROOT / 'results' / 'archive_dataset1_repeat.csv'))
    args = ap.parse_args()
    gt = np.loadtxt(args.truth, delimiter=',').astype(int)
    rows = []
    for f in sorted(Path(args.root).glob('*/*_adj_weighted.csv')):
        w = np.abs(pd.read_csv(f, index_col=0).to_numpy(float))
        np.fill_diagonal(w, 0)
        rows += [row(f.parent.name, w, gt, 'as-is'), row(f.parent.name, w.T, gt, 'transposed')]
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(df.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
