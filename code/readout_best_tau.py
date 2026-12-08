"""SIGMA graphs read the way paper Table 5 "Dataset 1" was read: tau chosen with the truth (no training here).

Rule: on the archive's own grid (evaluate_thresholds.py, 0.001 to 0.1 in 100 steps) take the tau with the highest
orientation F1. On the archived weights (run 4) this gives adjacency F1 0.5263 and orientation F1 0.4474, the values
Table 5 prints. The rule uses the true graph, so it is an upper bound, not something a user could apply; the fixed
tau = 0.03 read-out stays in results/expA_table5.md and results/table2.md.

    py -3.9 code/readout_best_tau.py
Writes results/readout_best_tau.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code' / 'sigma'))
sys.path.insert(0, str(ROOT / 'code'))
from aggregate_expA import PAPER, DATASETS  # noqa: E402
from aggregate_table2 import PAPER as PAPER_T2  # noqa: E402
from eval_sigma_discovery import xy_paths  # noqa: E402

GRID = np.linspace(0.001, 0.1, 100)


def scores(b: np.ndarray, gt: np.ndarray):
    """Archive definitions (calculate_metrics): adjacency F1, orientation F1, causal accuracy = directed recall."""
    lu, gu = (b + b.T) > 0, (gt + gt.T) > 0
    tp, fp, fn = np.sum(lu & gu) // 2, np.sum(lu & ~gu) // 2, np.sum(~lu & gu) // 2
    tpd, fpd, fnd = np.sum((b == 1) & (gt == 1)), np.sum((b == 1) & (gt == 0)), np.sum((b == 0) & (gt == 1))
    f1 = lambda t, a, c: 2 * t / (2 * t + a + c) if t else 0.0  # noqa: E731
    return f1(tp, fp, fn), f1(tpd, fpd, fnd), tpd / gt.sum()


def load(d: Path):
    rec = json.loads((d / 'repro_dataset.json').read_text())
    name = rec['dataset_id']
    w = np.abs(pd.read_csv(d / 'step2_structure_results' / f'{name}_adj_weighted.csv', index_col=0).to_numpy(float))
    np.fill_diagonal(w, 0)
    return rec, w, np.loadtxt(d / f'{name}_adj.csv', delimiter=',').astype(int)


def readouts(w: np.ndarray, gt: np.ndarray) -> dict:
    grid = np.array([scores((w > t).astype(int), gt) for t in GRID])
    i, k = int(grid[:, 1].argmax()), int(grid[:, 2].argmax())
    fixed = scores((w > 0.03).astype(int), gt)
    return dict(p=gt.shape[0], fixed_adj=fixed[0], fixed_ori=fixed[1], fixed_ca=fixed[2], tau=GRID[i], adj=grid[i, 0],
                ori=grid[i, 1], ca=grid[i, 2], ca_best=grid[k, 2], ca_best_tau=GRID[k],
                edges_pred=int((w > GRID[i]).sum()))


def main():
    rows = []
    sigma_paper = PAPER['SIGMA']
    for j, ds in enumerate(DATASETS):
        rec, w, gt = load(ROOT / 'data' / 'table4' / f'{ds}_s2025')
        rows.append(dict(table='T5', dataset=ds, **readouts(w, gt), paper_adj=sigma_paper[0][j],
                         paper_ori=sigma_paper[1][j], paper_ca=sigma_paper[2][j]))
    for d in sorted((ROOT / 'data' / 'table2').glob('T2-p*_s*')):
        if not (d / 'sigma_discovery_eval.json').exists():
            continue
        rec, w, gt = load(d)
        r = readouts(w, gt)
        x, y = rec['stats']['roles']['X'], rec['stats']['roles']['Y']
        true_paths, _ = xy_paths(gt, x, y)
        pred = (w > r['tau']).astype(int)
        r['true_paths'] = len(true_paths)
        r['true_paths_in_graph'] = sum(all(pred[u, v] for u, v in zip(q, q[1:])) for q in true_paths)
        pp = PAPER_T2[r['p']]
        rows.append(dict(table='T2', dataset=d.name, **r, paper_adj=pp['adj'][0], paper_ori=pp['ori'][0], paper_ca=np.nan))
    df = pd.DataFrame(rows)
    res = ROOT / 'results'
    df.to_csv(res / 'readout_best_tau.csv', index=False)
    show = ['dataset', 'p', 'tau', 'adj', 'ori', 'ca', 'ca_best', 'paper_adj', 'paper_ori', 'paper_ca', 'fixed_adj', 'fixed_ori']
    pd.set_option('display.width', 220)
    print(df[df.table == 'T5'][show].round(3).to_string(index=False))
    vals = ['fixed_adj', 'fixed_ori', 'adj', 'paper_adj', 'ori', 'paper_ori', 'ca', 'ca_best', 'paper_ca']
    print('\nTable 5 by p:\n', df[df.table == 'T5'].groupby('p')[vals].mean().round(3).to_string())
    print('\nTable 5 all:\n', df[df.table == 'T5'][vals].mean().round(3).to_string())
    t2 = df[df.table == 'T2']
    print('\nTable 2 by p:\n', t2.groupby('p')[['fixed_adj', 'fixed_ori', 'tau', 'adj', 'paper_adj', 'ori', 'paper_ori', 'true_paths', 'true_paths_in_graph']].mean().round(3).to_string())
    print(t2[['dataset', 'tau', 'adj', 'ori', 'edges_pred', 'true_paths', 'true_paths_in_graph']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
