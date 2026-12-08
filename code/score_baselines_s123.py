"""Table 5 baselines on the paper's data (seed 123, stated settings), scored with the paper's metrics (sigma_metrics_paper.metrics).

Read-outs:
    graph     each method's own output graph (pred_adj.csv): PC's CPDAG with undirected edges in both directions, NOTEARS
              thresholded at 0.3, ICA-LiNGAM non-zero entries, GraN-DAG's DAG, DECI's ENCO-mode graph
    best_tau  for methods with a weighted output (NOTEARS and ICA-LiNGAM |W|, DECI edge probabilities): the threshold of best
              orientation F1, chosen with the truth, as for SIGMA; causal accuracy at its own best threshold
Datasets at p = 20 use the k = 3 variants as in the SIGMA table; the k = 2 variants are reported separately.

    py -3.9 code/score_baselines_s123.py
Writes results/baselines_s123_per_dataset.csv and results/baselines_s123_summary.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from aggregate_expA import DATASETS, PAPER  # noqa: E402
from sigma_metrics_paper import metrics  # noqa: E402

METHODS = {'pc': 'PC', 'notears': 'NOTEARS', 'icalingam': 'ICA-LiNGAM', 'grandag': 'GraN-DAG', 'deci_clip': 'DECI'}
WEIGHTS = {'notears': 'pred_weights.csv', 'icalingam': 'pred_weights.csv', 'deci_clip': 'pred_probabilities.csv'}


def best_tau(w: np.ndarray, gt: np.ndarray) -> tuple:
    v = np.unique(w[w > 0])
    grid = np.unique(np.quantile(v, np.linspace(0, 1, 200))) - 1e-12 if len(v) else np.array([0.5])
    g = np.array([metrics(w, gt, t) for t in grid])
    i = int(g[:, 1].argmax())
    return g[i, 0], g[i, 1], g[:, 2].max()


def main():
    rows = []
    for d in sorted((ROOT / 'runs' / 'sigma_r3' / 'data_stated').glob('*_s123')):
        rec = json.loads((d / 'repro_dataset.json').read_text())
        gt = np.loadtxt(d / f"{rec['dataset_id']}_adj.csv", delimiter=',').astype(int)
        name = d.name[:-5]
        base = name.replace('-k3', '')
        variant = 'k3' if name.endswith('-k3') else ('k2' if base.startswith('LowDim') else 'main')
        for m, label in METHODS.items():
            out = d / 'baselines' / m
            if not (out / 'pred_adj.csv').exists():
                continue
            res = json.loads((out / 'result.json').read_text()) if (out / 'result.json').exists() else {}
            pred = np.abs(pd.read_csv(out / 'pred_adj.csv', index_col=0).to_numpy(float))
            np.fill_diagonal(pred, 0)
            a, o, c, _ = metrics(pred, gt, 0.5)
            j = DATASETS.index(base)
            row = dict(dataset=base, variant=variant, method=label, adj=a, ori=o, ca=c, edges=int((pred > 0.5).sum()),
                       paper_adj=PAPER[label][0][j], paper_ori=PAPER[label][1][j], paper_ca=PAPER[label][2][j],
                       runtime_sec=res.get('runtime_sec'), stopped_by=res.get('stopped_by'))
            if m in WEIGHTS and (out / WEIGHTS[m]).exists():
                w = np.abs(pd.read_csv(out / WEIGHTS[m], index_col=0).to_numpy(float))
                np.fill_diagonal(w, 0)
                if np.isfinite(w).all():
                    row.update(zip(('bt_adj', 'bt_ori', 'bt_ca'), best_tau(w, gt)))
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / 'results' / 'baselines_s123_per_dataset.csv', index=False)
    main10 = t[t.variant != 'k2']
    cols = ['adj', 'ori', 'ca', 'bt_adj', 'bt_ori', 'bt_ca', 'paper_adj', 'paper_ori', 'paper_ca']
    s = main10.groupby('method', sort=False)[[c for c in cols if c in main10]].mean()
    s['datasets'] = main10.groupby('method', sort=False).size()
    s.to_csv(ROOT / 'results' / 'baselines_s123_summary.csv')
    pd.set_option('display.width', 220)
    print('Means over the ten datasets (p = 20 with k = 3):')
    print(s.round(3).to_string())


if __name__ == '__main__':
    main()
