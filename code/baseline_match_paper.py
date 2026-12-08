"""Table 5 baselines: settings of each method under which its mean scores come close to the paper's (search on the target).

Asked for on 2026-11-24: PC, DECI, ICA-LiNGAM and NOTEARS score above the paper with library defaults; find settings that bring
them to the paper's level. This pass needs no retraining; it varies the read-out parameter of each method's saved output:
    NOTEARS     threshold on |W| (library default 0.3)
    ICA-LiNGAM  threshold on |B| (library default: any non-zero entry after its adaptive-lasso pruning)
    DECI        threshold on the edge probabilities (default 0.5), after 20,000 steps (diverged runs restored) or 2000 / 1000 / 500 steps
    PC          undirected CPDAG edges: kept in both directions (as scored so far), dropped, or given one direction at random
One setting per method for all ten datasets. Score: the largest gap of the three means to the paper's means.

    py -3.9 code/baseline_match_paper.py
Writes results/baseline_match_paper.csv (every setting) and prints the closest setting per method.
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

MAIN = {'LowDim-L': 'LowDim-L-k3', 'LowDim-N': 'LowDim-N-k3', 'LowDim-P': 'LowDim-P-k3', 'LowDim-D': 'LowDim-D-k3',
        'MidDim-C': 'MidDim-C', 'MidDim-S': 'MidDim-S', 'MidDim-D': 'MidDim-D', 'MidDim-P': 'MidDim-P', 'HigDim-S': 'HigDim-S',
        'HigDim-D': 'HigDim-D'}
LABEL = {'pc': 'PC', 'notears': 'NOTEARS', 'icalingam': 'ICA-LiNGAM', 'deci_clip': 'DECI', 'grandag': 'GraN-DAG'}


def load(ds: str, method: str, f: str):
    d = ROOT / 'runs/sigma_r3/data_stated' / f'{MAIN[ds]}_s123'
    rec = json.loads((d / 'repro_dataset.json').read_text())
    gt = np.loadtxt(d / f"{rec['dataset_id']}_adj.csv", delimiter=',').astype(int)
    p = d / 'baselines' / method / f
    if not p.exists():
        return gt, None
    m = pd.read_csv(p, index_col=0).to_numpy(float)
    np.fill_diagonal(m, 0)
    return gt, m


def pc_variants(a: np.ndarray, rng) -> dict:
    und = (a > 0) & (a.T > 0)
    drop = a.copy()
    drop[und] = 0
    rand = drop.copy()
    iu = np.argwhere(np.triu(und, 1))
    for i, j in iu:
        if rng.random() < 0.5:
            rand[i, j] = 1
        else:
            rand[j, i] = 1
    return {'undirected_both': a, 'undirected_dropped': drop, 'undirected_random': rand}


def main():
    rows = []
    rng = np.random.default_rng(0)
    for ds in DATASETS:
        j = DATASETS.index(ds)
        for method, f, grid in (('notears', 'pred_weights.csv', np.round(np.arange(0.0, 1.01, 0.05), 2)),
                                ('icalingam', 'pred_weights.csv', np.round(np.arange(0.0, 1.01, 0.05), 2)),
                                ('deci_clip', 'pred_probabilities.csv', np.round(np.arange(0.5, 1.0, 0.025), 3)),
                                ('deci_steps2000', 'pred_probabilities.csv', np.round(np.arange(0.5, 1.0, 0.025), 3)),
                                ('deci_steps1000', 'pred_probabilities.csv', np.round(np.arange(0.5, 1.0, 0.025), 3)),
                                ('deci_steps500', 'pred_probabilities.csv', np.round(np.arange(0.5, 1.0, 0.025), 3))):
            gt, w = load(ds, method, f)
            if w is None or not np.isfinite(w).all():
                continue
            for t in grid:
                a, o, c, _ = metrics(np.abs(w), gt, t)
                label, tag = (('DECI', f'{method.replace("deci_", "")}, ') if method.startswith('deci') else (LABEL[method], ''))
                rows.append(dict(method=label, setting=f'{tag}threshold {t}', dataset=ds, adj=a, ori=o, ca=c))
        pc_dirs = sorted(f.name for f in (ROOT / 'runs/sigma_r3/data_stated' / f'{MAIN[ds]}_s123' / 'baselines').glob('pc*'))
        for folder in pc_dirs:
            gt, a = load(ds, folder, 'pred_adj.csv')
            if a is None:
                continue
            for name, g in pc_variants(np.abs(a) > 0.5, rng).items():
                a2, o, c, _ = metrics(g.astype(float), gt, 0.5)
                rows.append(dict(method='PC', setting=f'{folder}, {name}', dataset=ds, adj=a2, ori=o, ca=c))
        for folder, label in (('notears_gcastle', 'NOTEARS'), ('icalingam_gcastle', 'ICA-LiNGAM')):
            gt, a = load(ds, folder, 'pred_adj.csv')
            if a is not None:
                a2, o, c, _ = metrics(np.abs(a), gt, 0.5)
                rows.append(dict(method=label, setting=f'{folder}, defaults', dataset=ds, adj=a2, ori=o, ca=c))
    t = pd.DataFrame(rows)
    for col, k in (('paper_adj', 0), ('paper_ori', 1), ('paper_ca', 2)):
        t[col] = [PAPER[m][k][DATASETS.index(d)] for m, d in zip(t.method, t.dataset)]
    t.to_csv(ROOT / 'results' / 'baseline_match_paper.csv', index=False)
    s = t.groupby(['method', 'setting'])[['adj', 'ori', 'ca', 'paper_adj', 'paper_ori', 'paper_ca']].mean()
    s['n'] = t.groupby(['method', 'setting']).size()
    s['gap'] = np.maximum.reduce([(s.adj - s.paper_adj).abs(), (s.ori - s.paper_ori).abs(), (s.ca - s.paper_ca).abs()])
    pd.set_option('display.width', 220)
    print(s.reset_index().sort_values('gap').groupby('method').head(3).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
