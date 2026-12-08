"""Table 2 (p = 500), X/M/Y subgraph: which scored condition is closest to the paper on all three metrics at once, and how dense is it?

Reads the two summary tables (no new training or scoring) and ranks every condition x Path F1 definition by its largest distance to the
paper, in paper standard errors. For whole-graph SIGMA read as the archive reads W, with the tau of best orientation F1 on the subgraph,
it also counts how many node pairs of the subgraph are adjacent at that tau.

    py -3.9 code/table2_conditions_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'code' / 'sigma'))
from sigma_metrics_paper import metrics, read_w  # noqa: E402

GRID = np.linspace(0.001, 0.1, 100)
ROOTS = (ROOT / 'data' / 'table2', ROOT / 'runs' / 'sigma_r3' / 'data_t2')
PAPER = dict(adj=(0.603, 0.044), ori=(0.541, 0.051), path=(0.587, 0.047))


def ranked() -> pd.DataFrame:
    rows = []
    t = pd.read_csv(ROOT / 'results' / 'table2_subgraph_explore_summary.csv')
    for _, r in t[t.p == 500].iterrows():
        for col in ('path_mean', 'path_edges_mean'):
            rows.append(dict(condition='all 500 variables, ' + r.condition, path_def=col, adj=r.adj_mean, ori=r.ori_mean, path=r[col]))
    t = pd.read_csv(ROOT / 'results' / 'table2_subset_summary.csv')
    for _, r in t.iterrows():
        for col in ('path_mean', 'path_edges_mean', 'pss_path_015_mean', 'pss_path_005_mean'):
            rows.append(dict(condition=' '.join(str(r[k]) for k in ('set', 'mask', 'reading', 'orient', 'tau_rule')), path_def=col,
                             adj=r.adj_mean, ori=r.ori_mean, path=r[col]))
    d = pd.DataFrame(rows).fillna({'path': 0.0})
    for m, (v, se) in PAPER.items():
        d[f'z_{m}'] = (d[m] - v).abs() / se
    d['z_max'] = d[['z_adj', 'z_ori', 'z_path']].max(axis=1)
    return d.sort_values('z_max')


def density() -> pd.DataFrame:
    rows = []
    for root in ROOTS:
        for ds in sorted(root.glob('T2-p500_s*')):
            rec = json.loads((ds / 'repro_dataset.json').read_text())
            name, roles = rec['dataset_id'], rec['stats']['roles']
            f = ds / 'step2_structure_results' / f'{name}_adj_weighted.csv'
            if not f.exists():
                continue
            gt = np.loadtxt(ds / f'{name}_adj.csv', delimiter=',').astype(int)
            nodes = sorted({roles['X'], roles['Y'], *(roles.get('M') or [])})
            ms, gs = read_w(f)[np.ix_(nodes, nodes)], gt[np.ix_(nodes, nodes)]
            tau = GRID[int(np.argmax([metrics(ms, gs, t)[1] for t in GRID]))]
            k, d = len(nodes), ms > tau
            np.fill_diagonal(d, False)
            pairs = int(np.triu(d | d.T, 1).sum())
            rows.append(dict(run=ds.name, nodes=k, tau=tau, directed_kept=int(d.sum()), directed_possible=k * (k - 1), pairs_adjacent=pairs,
                             pairs_possible=k * (k - 1) // 2, true_edges=int(gs.sum())))
    return pd.DataFrame(rows)


def main():
    d = ranked()
    pd.set_option('display.width', 220)
    print(f'{len(d)} condition x Path F1 definition pairs; closest to the paper on all three at once:')
    print(d.head(10).round(3).to_string(index=False))
    print('\nclosest with whole paths:')
    print(d[d.path_def == 'path_mean'].head(3).round(3).to_string(index=False))
    s = density()
    print('\nall 500 variables, archive reading, tau with best orientation F1 on the subgraph:')
    print(s.to_string(index=False))
    full = (s.pairs_adjacent == s.pairs_possible).sum()
    print(f'mean share of pairs adjacent {(s.pairs_adjacent / s.pairs_possible).mean():.2f}; all pairs adjacent in {full} of {len(s)}')


if __name__ == '__main__':
    main()
