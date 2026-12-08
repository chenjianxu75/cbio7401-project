"""Step 3 of the plan: archived run 4's logged settings (early stopping off) on MidDim-C and MidDim-S, seed-123 data as stated,
against the Appendix-settings runs on the same data and against paper Table 5. Same read-out as aggregate_sigma_r3.py.

    py -3.9 code/score_run4_midhigh.py
Reads runs/sigma_r3/data_stated/<name>_s123/run4_s<k>/ and step2_s<k>/. Writes results/sigma_r4_run4_midhigh.csv.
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
from aggregate_expA import DATASETS, PAPER  # noqa: E402
from sigma_metrics_paper import metrics, read_w  # noqa: E402

GRID = np.linspace(0.001, 0.1, 100)


def main():
    paper = {ds: (PAPER['SIGMA'][0][j], PAPER['SIGMA'][1][j], PAPER['SIGMA'][2][j]) for j, ds in enumerate(DATASETS)}
    rows = []
    for name in ('MidDim-C', 'MidDim-S'):
        d = ROOT / 'runs' / 'sigma_r3' / 'data_stated' / f'{name}_s123'
        rec = json.loads((d / 'repro_dataset.json').read_text())
        gt = np.loadtxt(d / f"{rec['dataset_id']}_adj.csv", delimiter=',').astype(int)
        for settings, sub in (('run 4', 'run4_s'), ('Appendix', 'step2_s')):
            for f in sorted(d.glob(f'{sub}*/step2_structure_results/*_adj_weighted.csv')):
                w = read_w(f)
                g = np.array([metrics(w, gt, t) for t in GRID])
                i = int(g[:, 1].argmax())
                fx = metrics(w, gt, 0.03)
                ori_t = max(metrics(w.T, gt, t)[1] for t in GRID)
                rows.append(dict(dataset=name, settings=settings, seed=int(f.parts[-3][len(sub):]), tau=GRID[i], adj=g[i, 0], ori=g[i, 1],
                                 ca=g[i, 2], fixed_adj=fx[0], fixed_ori=fx[1], ori_transposed=ori_t))
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / 'results' / 'sigma_r4_run4_midhigh.csv', index=False)
    pd.set_option('display.width', 200)
    print(t.round(3).to_string(index=False))
    s = t.groupby(['dataset', 'settings'])[['adj', 'ori', 'ca', 'fixed_adj', 'fixed_ori', 'ori_transposed']].agg(['mean', 'min', 'max'])
    print(s.round(3).to_string())
    for name in ('MidDim-C', 'MidDim-S'):
        print(name, 'paper adj / ori / ca:', paper[name])


if __name__ == '__main__':
    main()
