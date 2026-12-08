"""Table 2 (p = 500): which read-out of the wide tau curves (table2_tau_curves_wide.py) reaches the paper on all three metrics?

Per configuration (set, mask, reading, orientation) and rule:
    fixed_tau      one tau for every run; mean over seeds, then over datasets
    path_tau       each run at the tau of its best Path F1 (largest such tau); mean over seeds
    best_path_run  each dataset: the seed and tau with the best Path F1
    ori_tau        each run at the tau of its best orientation F1 (largest such tau); mean over seeds
    best_ori_run   each dataset: the seed and tau with the best orientation F1
Score: the largest distance from the paper over the three metrics, in paper standard errors (adj 0.044, ori 0.051, path 0.047).

    py -3.9 code/table2_sparse_select.py
Writes results/table2_sparse_select.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER = dict(adj=(0.603, 0.044), ori=(0.541, 0.051), path=(0.587, 0.047))
KEYS = ['set', 'mask', 'reading', 'orient']


def summarise(per_ds: pd.DataFrame, pathdef: str) -> dict:
    m, se = per_ds.mean(), per_ds.sem()
    z = max(abs(m.adj - PAPER['adj'][0]) / PAPER['adj'][1], abs(m.ori - PAPER['ori'][0]) / PAPER['ori'][1],
            abs(m[pathdef] - PAPER['path'][0]) / PAPER['path'][1])
    return dict(adj=m.adj, adj_se=se.adj, ori=m.ori, ori_se=se.ori, path=m[pathdef], path_se=se[pathdef], zmax=z, datasets=len(per_ds))


def pick(g: pd.DataFrame, col: str) -> pd.DataFrame:
    """Row with the best `col` per run (dataset, seed); ties go to the largest tau (the sparsest graph)."""
    g = g.sort_values(['dataset', 'seed', col, 'tau'], ascending=[True, True, False, False])
    return g.groupby(['dataset', 'seed']).head(1)


def main():
    t = pd.read_csv(ROOT / 'results' / 'table2_tau_curves_wide.csv.gz')
    out = []
    for k, g in t.groupby(KEYS):
        cfg = dict(zip(KEYS, k))
        for pathdef in ('path', 'path_edges'):
            cols = ['adj', 'ori', pathdef] if pathdef == 'path_edges' else ['adj', 'ori', 'path']
            for tau, gt in g.groupby('tau'):
                per = gt.groupby(['dataset', 'seed'])[cols].mean().groupby('dataset').mean()
                out.append(dict(cfg, rule='fixed_tau', tau=tau, pathdef=pathdef, **summarise(per, pathdef)))
            for rule, col in (('path_tau', pathdef), ('ori_tau', 'ori')):
                runs = pick(g, col)
                per = runs.groupby('dataset')[cols].mean()
                out.append(dict(cfg, rule=rule, tau=runs.tau.mean(), pathdef=pathdef, **summarise(per, pathdef)))
                best = runs.sort_values(['dataset', col], ascending=[True, False]).groupby('dataset').head(1).set_index('dataset')[cols]
                out.append(dict(cfg, rule='best_' + rule.split('_')[0] + '_run', tau=runs.tau.mean(), pathdef=pathdef, **summarise(best, pathdef)))
    o = pd.DataFrame(out).sort_values('zmax')
    o.to_csv(ROOT / 'results' / 'table2_sparse_select.csv', index=False)
    pd.set_option('display.width', 250)
    show = KEYS + ['rule', 'tau', 'pathdef', 'adj', 'adj_se', 'ori', 'ori_se', 'path', 'path_se', 'zmax', 'datasets']
    print('closest, whole-path Path F1:')
    print(o[o.pathdef == 'path'][show].head(15).round(3).to_string(index=False))
    print('\nclosest, Path F1 over edges on paths:')
    print(o[o.pathdef == 'path_edges'][show].head(8).round(3).to_string(index=False))
    print('\nconfigurations scored:', len(o), '| paper 0.603 (0.044) / 0.541 (0.051) / 0.587 (0.047)')


if __name__ == '__main__':
    main()
