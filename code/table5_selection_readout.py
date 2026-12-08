"""Table 5 (SIGMA): does selecting the best run, as the archive's step-2 sweep suggests, close the orientation / causal-accuracy gap?

No training. Two inputs:
- the eight archived step-2 runs of the exploration sweep on the archived dataset (stage2_explore.py; Dataset 1 of Table 5 is run 4);
- our runs on the ten datasets recovered from the paper (seed 123, stated settings, Appendix hyper-parameters, five torch seeds).

Read-outs (all choose tau with the true graph on the archive's 100-point grid):
    mean      mean over seeds; adjacency / orientation F1 and causal accuracy at the tau of best orientation F1 (primary so far)
    mean_ca   the same, causal accuracy at its own best tau
    best_run  the seed with the best orientation F1; causal accuracy at its own best tau

    py -3.9 code/table5_selection_readout.py
Writes results/table5_archived_sweep.csv and results/table5_selection_readout.csv.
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
SWEEP = Path(r'C:/Users/17811/Desktop/NIPS/NIPS_BMA_EIF_3NODE (2) (1)/NIPS_BMA_EIF_3NODE/step2_runs/step2_results')
DATASETS = ['LowDim-L-k3', 'LowDim-N-k3', 'LowDim-P-k3', 'LowDim-D-k3', 'MidDim-C', 'MidDim-S', 'MidDim-D', 'MidDim-P',
            'HigDim-S', 'HigDim-D']


def curve(w: np.ndarray, gt: np.ndarray) -> dict:
    g = np.array([metrics(w, gt, t) for t in GRID])
    i = int(g[:, 1].argmax())
    return dict(adj=g[i, 0], ori=g[i, 1], ca=g[i, 2], ca_own=g[:, 2].max(), tau=GRID[i])


def main():
    gt1 = np.loadtxt(ROOT / 'runs/archive_dataset1/dataset_p20_n1000_k2_par1_chn1_seed123_adj.csv', delimiter=',').astype(int)
    sweep = pd.DataFrame([dict(run=d.name, **curve(read_w(next(d.glob('*_adj_weighted.csv'))), gt1))
                          for d in sorted(SWEEP.iterdir()) if any(d.glob('*_adj_weighted.csv'))])
    sweep.to_csv(ROOT / 'results/table5_archived_sweep.csv', index=False)
    print('Archived sweep on Dataset 1 (paper 0.5263 / 0.4474 / 0.7695):')
    print(sweep.sort_values('ori', ascending=False).round(4).to_string(index=False))

    paper = pd.read_csv(ROOT / 'results/sigma_r3_summary.csv').query("variant == 'stated'").set_index('dataset')
    rows = []
    for name in DATASETS:
        d = ROOT / 'runs/sigma_r3/data_stated' / f'{name}_s123'
        rec = json.loads((d / 'repro_dataset.json').read_text())
        gt = np.loadtxt(d / f"{rec['dataset_id']}_adj.csv", delimiter=',').astype(int)
        for f in sorted(d.glob('step2_s*/step2_structure_results/*_adj_weighted.csv')):
            rows.append(dict(dataset=name, seed=f.parts[-3], **curve(read_w(f), gt)))
    runs = pd.DataFrame(rows)
    best = runs.loc[runs.groupby('dataset').ori.idxmax()].set_index('dataset')
    mean = runs.groupby('dataset')[['adj', 'ori', 'ca', 'ca_own']].mean()
    out = []
    for name in DATASETS:
        p = paper.loc[name]
        base = dict(dataset=name, paper_adj=p.paper_adj, paper_ori=p.paper_ori, paper_ca=p.paper_ca)
        out.append(dict(base, readout='mean', adj=mean.loc[name, 'adj'], ori=mean.loc[name, 'ori'], ca=mean.loc[name, 'ca']))
        out.append(dict(base, readout='mean_ca', adj=mean.loc[name, 'adj'], ori=mean.loc[name, 'ori'], ca=mean.loc[name, 'ca_own']))
        out.append(dict(base, readout='best_run', adj=best.loc[name, 'adj'], ori=best.loc[name, 'ori'], ca=best.loc[name, 'ca_own'],
                        seed=best.loc[name, 'seed']))
    out = pd.DataFrame(out)
    out.to_csv(ROOT / 'results/table5_selection_readout.csv', index=False)
    s = out.groupby('readout', sort=False)[['adj', 'paper_adj', 'ori', 'paper_ori', 'ca', 'paper_ca']].mean()
    s['mean_abs_gap'] = out.assign(g=lambda t: ((t.adj - t.paper_adj).abs() + (t.ori - t.paper_ori).abs() + (t.ca - t.paper_ca).abs()) / 3) \
        .groupby('readout', sort=False).g.mean()
    print('\nMeans over the ten datasets:')
    print(s.round(3).to_string())


if __name__ == '__main__':
    main()
