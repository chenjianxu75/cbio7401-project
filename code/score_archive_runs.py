"""Score the eight logged step-2 runs in the archive on the archived dataset (read-only; no training).

Shows which logged run the archived weights come from, and what each run gives at the fixed tau = 0.03, at the tau of
paper Table 5 "Dataset 1" (0.0148), and at the best tau on a fine grid (that one uses the truth).
Metrics follow the archive's calculate_metrics (evaluate_thresholds.py).

    py -3.9 code/score_archive_runs.py [--archive <folder>]
Writes results/archive_step2_runs.csv.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = r'C:\Users\17811\Desktop\NIPS\NIPS_BMA_EIF_3NODE (2) (1)\NIPS_BMA_EIF_3NODE'
NAME = 'dataset_p20_n1000_k2_par1_chn1_seed123'
GRID = np.round(np.arange(0.0005, 0.2, 0.0001), 4)


def sha(f: Path) -> str:
    return hashlib.sha256(f.read_bytes()).hexdigest()


def archive_metrics(w: np.ndarray, truth: np.ndarray, tau: float):
    """(adjacency F1, orientation F1, causal accuracy = directed recall)"""
    b = (w > tau).astype(int)
    lu, gu = (b + b.T) > 0, (truth + truth.T) > 0
    tp, fp, fn = np.sum(lu & gu) // 2, np.sum(lu & ~gu) // 2, np.sum(~lu & gu) // 2
    tpd = np.sum((b == 1) & (truth == 1))
    fpd, fnd = np.sum((b == 1) & (truth == 0)), np.sum((b == 0) & (truth == 1))
    f1 = lambda t, a, c: 2 * t / (2 * t + a + c) if t else 0.0  # noqa: E731
    return f1(tp, fp, fn), f1(tpd, fpd, fnd), tpd / truth.sum()


def logged_args(log: Path) -> dict:
    """The run logs are cut off after '"TP":' (json.dump failed on a numpy int), so parse only the args block."""
    m = re.search(r'"args":\s*(\{.*?\})', log.read_text(encoding='utf-8', errors='replace'), re.S)
    return json.loads(m.group(1)) if m else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--archive', default=DEFAULT)
    args = ap.parse_args()
    a = Path(args.archive)
    out = a / 'synthetic_data_output_revised'
    truth = np.loadtxt(out / f'{NAME}_adj.csv', delimiter=',').astype(int)
    archived = sha(out / 'step2_structure_results' / f'{NAME}_adj_weighted.csv')
    rows = []
    for d in sorted((a / 'step2_runs' / 'step2_results').iterdir(), key=lambda q: q.name):
        f = d / f'{NAME}_adj_weighted.csv'
        w = np.abs(pd.read_csv(f, index_col=0).to_numpy(float))
        np.fill_diagonal(w, 0)
        cfg = logged_args(d / f'{NAME}_results_log.json')
        r = dict(run=d.name, is_archived_W=sha(f) == archived, **{k: cfg.get(k) for k in (
            'lr', 'alpha', 'lambda_init', 'lambda_factor', 'lambda_max', 'epochs', 'patience', 'hidden_mult',
            'mlp_layers', 'device')})
        for tag, tau in (('tau0.03', 0.03), ('tau0.0148', 0.0148)):
            r[f'adj_{tag}'], r[f'ori_{tag}'], r[f'ca_{tag}'] = archive_metrics(w, truth, tau)
        grid = np.array([archive_metrics(w, truth, t) for t in GRID])
        r['best_adj'], r['best_adj_tau'] = grid[:, 0].max(), GRID[grid[:, 0].argmax()]
        r['best_ori'], r['best_ori_tau'] = grid[:, 1].max(), GRID[grid[:, 1].argmax()]
        rows.append(r)
    df = pd.DataFrame(rows)
    res = ROOT / 'results'
    res.mkdir(exist_ok=True)
    df.to_csv(res / 'archive_step2_runs.csv', index=False)
    show = ['run', 'is_archived_W', 'adj_tau0.03', 'ori_tau0.03', 'adj_tau0.0148', 'ori_tau0.0148', 'ca_tau0.0148',
            'best_adj', 'best_ori']
    print(df[show].round(4).to_string(index=False))
    print(f'\ntrue edges: {int(truth.sum())}; paper causal accuracy 0.7695 x edges = {0.7695 * truth.sum():.3f}')


if __name__ == '__main__':
    main()
