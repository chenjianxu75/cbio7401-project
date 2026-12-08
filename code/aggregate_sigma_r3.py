"""SIGMA on the datasets recovered from the paper (seed 123), read with the paper's rule, against paper Table 5.

Read-out: the tau of highest orientation F1 on the archive's 100-point grid; causal accuracy = balanced accuracy of directed
edges. These give the "Dataset 1" row exactly from the archived weights. The fixed tau = 0.03 is reported beside it.

    py -3.9 code/aggregate_sigma_r3.py [--root runs/sigma_r3]
Reads <root>/data_<variant>/<name>_s123/step2_s<k>/step2_structure_results/*_adj_weighted.csv.
Writes results/sigma_r3_per_seed.csv and results/sigma_r3_summary.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'code' / 'sigma'))
from aggregate_expA import DATASETS, PAPER  # noqa: E402
from sigma_metrics_paper import metrics, read_w  # noqa: E402

GRID = np.linspace(0.001, 0.1, 100)
pd.set_option('display.width', 220)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(ROOT / 'runs' / 'sigma_r3'))
    args = ap.parse_args()
    paper = {ds: (PAPER['SIGMA'][0][j], PAPER['SIGMA'][1][j], PAPER['SIGMA'][2][j]) for j, ds in enumerate(DATASETS)}
    rows = []
    for vdir in sorted(Path(args.root).glob('data_*')):
        for d in sorted(vdir.glob('*_s123')):
            name = d.name[:-5]
            rec = json.loads((d / 'repro_dataset.json').read_text())
            gt = np.loadtxt(d / f"{rec['dataset_id']}_adj.csv", delimiter=',').astype(int)
            for f in sorted(d.glob('step2_s*/step2_structure_results/*_adj_weighted.csv')):
                w = read_w(f)
                g = np.array([metrics(w, gt, t) for t in GRID])
                i = int(g[:, 1].argmax())
                fx = metrics(w, gt, 0.03)
                gT = np.array([metrics(w.T, gt, t) for t in GRID])
                rows.append(dict(variant=vdir.name[5:], dataset=name, base=name.replace('-k3', ''), p=gt.shape[0], seed=int(f.parts[-3][7:]),
                                 fallback=(d / 'STEP1_FALLBACK_USED').exists(), tau=GRID[i], adj=g[i, 0], ori=g[i, 1], ca=g[i, 2],
                                 fixed_adj=fx[0], fixed_ori=fx[1], fixed_ca=fx[2], ori_T=gT[:, 1].max()))
    df = pd.DataFrame(rows)
    res = ROOT / 'results'
    df.to_csv(res / 'sigma_r3_per_seed.csv', index=False)
    g = df.groupby(['variant', 'dataset', 'base', 'p'], sort=False)
    s = g[['tau', 'adj', 'ori', 'ca', 'fixed_adj', 'fixed_ori', 'ori_T']].mean()
    s['n'] = g.size()
    for c in ('adj', 'ori', 'ca'):
        s[c + '_min'], s[c + '_max'] = g[c].min(), g[c].max()
    s = s.reset_index()
    for k, c in enumerate(('adj', 'ori', 'ca')):
        s['paper_' + c] = [paper[b][k] for b in s.base]
        s['in_' + c] = (s[c + '_min'] <= s['paper_' + c]) & (s['paper_' + c] <= s[c + '_max'])
    s.to_csv(res / 'sigma_r3_summary.csv', index=False)
    print(s[['variant', 'dataset', 'p', 'n', 'adj', 'paper_adj', 'ori', 'ori_min', 'ori_max', 'paper_ori', 'ca', 'paper_ca', 'ori_T', 'fixed_adj', 'fixed_ori', 'tau']].round(3).to_string(index=False))
    for v, t in s.groupby('variant'):
        for label, sel in (('k = 2 at p = 20', ~t.dataset.str.endswith('-k3')), ('k = 3 at p = 20', ~t.dataset.isin(['LowDim-L', 'LowDim-N', 'LowDim-P', 'LowDim-D']))):
            u = t[sel]
            print(f'\n=== {v}, {label}: datasets {len(u)}, mean adj {u.adj.mean():.3f} (paper {u.paper_adj.mean():.3f}), ori {u.ori.mean():.3f} (paper {u.paper_ori.mean():.3f}), ca {u.ca.mean():.3f} (paper {u.paper_ca.mean():.3f}); '
                  f'paper inside seed range: adj {int(u.in_adj.sum())}, ori {int(u.in_ori.sum())}, ca {int(u.in_ca.sum())}; '
                  f'mean abs gap: adj {np.abs(u.adj - u.paper_adj).mean():.3f}, ori {np.abs(u.ori - u.paper_ori).mean():.3f}, ca {np.abs(u.ca - u.paper_ca).mean():.3f}')
            print(u.groupby('p')[['adj', 'paper_adj', 'ori', 'paper_ori', 'ca', 'paper_ca', 'fixed_adj', 'fixed_ori']].mean().round(3).to_string())


if __name__ == '__main__':
    main()
