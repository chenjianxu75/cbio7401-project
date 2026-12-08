"""Collect the SIGMA-first runs of 2026-11-01 (no training here).

A: Table 5 over training seeds (runs/expA_multiseed/<dataset>/s<k>, seed 0 = data/table4).
B: Table 1 retrained on the archived dataset (runs/table1_archive/rep_h<k>) vs the archived output and the paper.

    py -3.9 code/aggregate_sigma_r2.py
Writes results/expA_multiseed_per_seed.csv, results/expA_multiseed_summary.csv and results/table1_archive_fresh.csv.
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
from readout_best_tau import GRID, scores  # noqa: E402

pd.set_option('display.width', 240)


def read_w(f: Path) -> np.ndarray:
    w = np.abs(pd.read_csv(f, index_col=0).to_numpy(float))
    np.fill_diagonal(w, 0)
    return w


def one(w: np.ndarray, gt: np.ndarray) -> dict:
    """Fixed tau, and the tau with the best orientation F1 on the archive's grid, as-is and transposed."""
    out = {}
    for tag, m in (('', w), ('_T', w.T)):
        g = np.array([scores((m > t).astype(int), gt) for t in GRID])
        i, f = int(g[:, 1].argmax()), scores((m > 0.03).astype(int), gt)
        out.update({f'fixed_adj{tag}': f[0], f'fixed_ori{tag}': f[1], f'fixed_ca{tag}': f[2], f'tau{tag}': GRID[i],
                    f'adj{tag}': g[i, 0], f'ori{tag}': g[i, 1], f'ca{tag}': g[i, 2], f'ca_max{tag}': g[:, 2].max()})
    return out


def experiment_a() -> None:
    rows = []
    for j, ds in enumerate(DATASETS):
        src = ROOT / 'data' / 'table4' / f'{ds}_s2025'
        name = json.loads((src / 'repro_dataset.json').read_text())['dataset_id']
        gt = np.loadtxt(src / f'{name}_adj.csv', delimiter=',').astype(int)
        files = [(0, src / 'step2_structure_results' / f'{name}_adj_weighted.csv')]
        files += [(k, ROOT / 'runs' / 'expA_multiseed' / ds / f's{k}' / 'step2_structure_results' / f'{name}_adj_weighted.csv')
                  for k in range(1, 6)]
        for k, f in files:
            if f.exists():
                rows.append(dict(dataset=ds, p=gt.shape[0], seed=k, **one(read_w(f), gt), paper_adj=PAPER['SIGMA'][0][j],
                                 paper_ori=PAPER['SIGMA'][1][j], paper_ca=PAPER['SIGMA'][2][j]))
    df = pd.DataFrame(rows)
    res = ROOT / 'results'
    df.to_csv(res / 'expA_multiseed_per_seed.csv', index=False)
    cols = ['fixed_adj', 'fixed_ori', 'adj', 'ori', 'ca', 'ca_max', 'ori_T', 'adj_T', 'paper_adj', 'paper_ori', 'paper_ca']
    g = df.groupby(['dataset', 'p'], sort=False)
    s = g[cols].mean()
    s['n'] = g.size()
    for c in ('adj', 'ori', 'ca_max', 'ori_T'):
        s[c + '_sd'] = g[c].std(ddof=1)
        s[c + '_min'], s[c + '_max'] = g[c].min(), g[c].max()
    s.reset_index().to_csv(res / 'expA_multiseed_summary.csv', index=False)
    print('=== A: per dataset, mean over seeds (sd)')
    print(s[['n', 'adj', 'adj_sd', 'paper_adj', 'ori', 'ori_sd', 'ori_min', 'ori_max', 'paper_ori', 'ori_T', 'ca', 'ca_max', 'ca_max_sd',
             'paper_ca', 'fixed_adj', 'fixed_ori']].round(3).to_string())
    print('\n=== A: by p')
    print(s.groupby('p')[['adj', 'paper_adj', 'ori', 'paper_ori', 'ori_T', 'ca', 'ca_max', 'paper_ca', 'fixed_adj', 'fixed_ori']].mean().round(3).to_string())
    print('\n=== A: all ten')
    print(s[['adj', 'paper_adj', 'ori', 'paper_ori', 'ori_T', 'ca', 'ca_max', 'paper_ca', 'fixed_adj', 'fixed_ori']].mean().round(3).to_string())
    m = df.groupby('seed')[['adj', 'ori', 'ori_T', 'ca_max']].mean().round(3)
    print('\n=== A: mean over the ten datasets, per seed\n', m.to_string())
    within = pd.DataFrame({'adj_in_range': (s.adj_min <= s.paper_adj) & (s.paper_adj <= s.adj_max),
                           'ori_in_range': (s.ori_min <= s.paper_ori) & (s.paper_ori <= s.ori_max)})
    print('\npaper value inside the range over seeds: adjacency', int(within.adj_in_range.sum()), 'of 10; orientation', int(within.ori_in_range.sum()), 'of 10')
    print('reading with the better orientation by dataset (mean): as-is', int((s.ori >= s.ori_T).sum()), 'transposed', int((s.ori_T > s.ori).sum()))


PAPER_T1 = {  # paper Table 1, SIGMA rows: bias, SE, CI
    ('V5 -> V19 -> V16', 'NDE'): (-0.0066, 0.0063, -0.0136, 0.0112), ('V5 -> V19 -> V16', 'NIE'): (0.0811, 0.0078, 0.1480, 0.1873),
    ('V5 -> V19 -> V16', 'TE'): (0.0746, 0.0078, 0.1479, 0.1873), ('V12 -> V10 -> V6', 'NDE'): (0.0007, 0.0057, -0.0623, 0.0829),
    ('V12 -> V10 -> V6', 'NIE'): (-0.0231, 0.0139, 0.0689, 0.2662), ('V12 -> V10 -> V6', 'TE'): (-0.0224, 0.0122, 0.3014, 0.3491)}
TRUTH_T1 = {  # as hard-coded in the archived table2.py
    ('V5 -> V19 -> V16', 'NDE'): -0.0078, ('V5 -> V19 -> V16', 'NIE'): 0.2500, ('V5 -> V19 -> V16', 'TE'): 0.2422,
    ('V12 -> V10 -> V6', 'NDE'): 0.0261, ('V12 -> V10 -> V6', 'NIE'): 0.2767, ('V12 -> V10 -> V6', 'TE'): 0.3028}


def experiment_b() -> None:
    base = ROOT / 'runs' / 'table1_archive'
    arch = pd.read_csv(ROOT / 'runs' / 'archive_replay_table1' / 'archived_step5_bma_effects_2025-05-15.csv')
    print('\n=== B: columns of step 5 output:', list(arch.columns))
    frames = [('archived', arch)]
    for f in sorted(base.glob('rep_h*/step5_bma_effects.csv')):
        frames.append((f.parent.name, pd.read_csv(f)))
    path_col = next(c for c in arch.columns if 'path' in c.lower())
    rows = []
    for label, d in frames:
        for _, r in d.iterrows():
            for eff in ('NDE', 'NIE', 'TE'):
                est = next((c for c in d.columns if c.lower() in (f'bma_{eff}'.lower(), f'{eff}_bma'.lower(), f'{eff}'.lower(), f'bma_{eff}_estimate'.lower())), None)
                se = next((c for c in d.columns if c.lower() in (f'bma_{eff}_se'.lower(), f'{eff}_se'.lower(), f'{eff}_bma_se'.lower(), f'bma_se_{eff}'.lower())), None)
                if est is None:
                    continue
                key = (str(r[path_col]), eff)
                rows.append(dict(source=label, path=key[0], effect=eff, estimate=r[est], se=r[se] if se else np.nan,
                                 truth_table2=TRUTH_T1.get(key, np.nan), bias_truth_minus_est=TRUTH_T1.get(key, np.nan) - r[est],
                                 paper_bias=PAPER_T1.get(key, (np.nan,) * 4)[0], paper_se=PAPER_T1.get(key, (np.nan,) * 4)[1]))
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / 'results' / 'table1_archive_fresh.csv', index=False)
    print(t.round(4).to_string(index=False))


if __name__ == '__main__':
    experiment_a()
    experiment_b()
