"""Table 5 baselines at the settings found by code/baseline_match_paper.py: the gap to the paper on each dataset, not only on the mean.

Settings (one per method, chosen on the paper's means by code/baseline_match_paper.py):
    PC          max_k = 0, alpha 0.001, undirected edges dropped
    NOTEARS     threshold 0.4 on |W|
    ICA-LiNGAM  threshold 0.45 on |B|
    DECI        1000 steps (clipping 1.0), probability threshold 0.5 (no graph at p = 200)
    GraN-DAG    library defaults (results/baselines_s123_per_dataset.csv)

    py -3.9 code/baseline_match_per_dataset.py
Writes results/baseline_match_per_dataset.csv and prints, per method, how many datasets lie within 0.05 / 0.10 of the paper on all
three metrics, the largest gap, and on how many datasets causal accuracy is above the paper's.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PICK = {'PC': 'pc_maxk0_a0.001, undirected_dropped', 'NOTEARS': 'threshold 0.4', 'ICA-LiNGAM': 'threshold 0.45',
        'DECI': 'steps1000, threshold 0.5'}
COLS = ['method', 'setting', 'dataset', 'adj', 'ori', 'ca', 'paper_adj', 'paper_ori', 'paper_ca']


def main():
    m = pd.read_csv(ROOT / 'results' / 'baseline_match_paper.csv')
    parts = [m[(m.method == k) & (m.setting == s)][COLS] for k, s in PICK.items()]
    b = pd.read_csv(ROOT / 'results' / 'baselines_s123_per_dataset.csv')
    g = b[(b.method == 'GraN-DAG') & b.variant.isin(['main', 'k3'])].assign(setting='defaults')   # the LowDim main datasets are k = 3
    parts.append(g[COLS])
    t = pd.concat(parts, ignore_index=True)
    for k in ('adj', 'ori', 'ca'):
        t[f'diff_{k}'] = t[k] - t[f'paper_{k}']
    t['gap'] = t[['diff_adj', 'diff_ori', 'diff_ca']].abs().max(axis=1)
    t.to_csv(ROOT / 'results' / 'baseline_match_per_dataset.csv', index=False)
    s = t.groupby('method').agg(datasets=('gap', 'size'), within_005=('gap', lambda x: int((x <= 0.05).sum())),
                                within_010=('gap', lambda x: int((x <= 0.10).sum())), largest_gap=('gap', 'max'),
                                ca_above_paper=('diff_ca', lambda x: int((x > 0).sum())))
    s['dataset_of_largest_gap'] = t.loc[t.groupby('method').gap.idxmax()].set_index('method').dataset
    pd.set_option('display.width', 200)
    print(s.round(3).to_string())
    print()
    print(t.pivot(index='dataset', columns='method', values='gap').round(3).to_string())


if __name__ == '__main__':
    main()
