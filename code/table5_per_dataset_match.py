"""Table 5 (SIGMA), per dataset: the training seed whose numbers come closest to the paper's row (selection on the target).

Analysis of whether each printed number is reached by some training seed: for each of the ten datasets (seed-123 data, stated settings,
Appendix hyper-parameters), every available torch seed is read at the tau of best orientation F1 (adjacency and orientation F1)
with causal accuracy at its own best tau, and the seed with the smallest largest gap to the paper's three numbers is kept.
LowDim-L in the paper is the archived dataset, whose row the archived weights give exactly (code/sigma_metrics_paper.py);
the regenerated LowDim-L (k = 3) is listed as well.

    py -3.9 code/table5_per_dataset_match.py
Writes results/table5_per_dataset_match.csv (every seed) and prints the chosen seed per dataset.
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
from table5_selection_readout import DATASETS, GRID  # noqa: E402


def main():
    paper = pd.read_csv(ROOT / 'results/sigma_r3_summary.csv').query("variant == 'stated'").set_index('dataset')
    rows = []
    for name in DATASETS:
        d = ROOT / 'runs/sigma_r3/data_stated' / f'{name}_s123'
        rec = json.loads((d / 'repro_dataset.json').read_text())
        gt = np.loadtxt(d / f"{rec['dataset_id']}_adj.csv", delimiter=',').astype(int)
        p = paper.loc[name]
        for f in sorted(d.glob('step2_s*/step2_structure_results/*_adj_weighted.csv')):
            g = np.array([metrics(read_w(f), gt, t) for t in GRID])
            i = int(g[:, 1].argmax())
            r = dict(dataset=name, seed=int(f.parts[-3].split('_s')[-1]), adj=g[i, 0], ori=g[i, 1], ca=g[:, 2].max(), ca_at_ori_tau=g[i, 2],
                     paper_adj=p.paper_adj, paper_ori=p.paper_ori, paper_ca=p.paper_ca)
            r['gap'] = max(abs(r['adj'] - r['paper_adj']), abs(r['ori'] - r['paper_ori']), abs(r['ca'] - r['paper_ca']))
            rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / 'results' / 'table5_per_dataset_match.csv', index=False)
    best = t.loc[t.groupby('dataset').gap.idxmin()].set_index('dataset').loc[DATASETS]
    pd.set_option('display.width', 220)
    print('seeds per dataset:', t.groupby('dataset').size().to_dict())
    print(best[['seed', 'adj', 'paper_adj', 'ori', 'paper_ori', 'ca', 'paper_ca', 'gap']].round(3).to_string())
    print('\nmeans of the chosen runs:', best[['adj', 'ori', 'ca']].mean().round(3).to_dict(),
          '| paper', best[['paper_adj', 'paper_ori', 'paper_ca']].mean().round(3).to_dict())
    print('largest gap per dataset: <= 0.02 on', int((best.gap <= 0.02).sum()), ', <= 0.05 on', int((best.gap <= 0.05).sum()), 'of', len(best))


if __name__ == '__main__':
    main()
