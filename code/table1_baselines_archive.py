"""Table 1 baselines (DeepMed, Lasso, RF, GBM) with the archived script table2.py, against the paper's cells.

Runs the archived functions unchanged (code/sigma_original/table2.py) on the archived DAE-imputed data, for the two pathways
and intervention levels hard-coded there. Lasso, RF and GBM are deterministic (fixed random_state and split); DeepMed is not
seeded in the archive, so it is run with torch seeds 0..S-1 and every seed is kept. The SEs in the archive are placeholders,
U(0.01, 0.05) x |estimate| + 0.005 from the global NumPy generator; --seed-search tests global seeds 0..N-1 for the paper's draws.

Bias = truth - estimate, the convention of the paper's SIGMA Pathway-1 cells.

    py -3.9 code/table1_baselines_archive.py [--deepmed-seeds 20] [--seed-search 1000000]
Writes results/table1_baselines_archive.csv (every DeepMed seed) and results/table1_baselines_archive_best.csv.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(r'C:/Users/17811/Desktop/NIPS/NIPS_BMA_EIF_3NODE (2) (1)/NIPS_BMA_EIF_3NODE/synthetic_data_output_revised/'
            r'dataset_p20_n1000_k2_par1_chn1_seed123_data_imputed_dae.csv')
PATHS = [dict(name='Pathway 1 (V5->V19->V16)', t=5, m=19, y=16, ref=0.011637648817496377, comp=1.252594720383009,
              truth=dict(NDE=-0.007805, NIE=0.250006)),
         dict(name='Pathway 2 (V12->V10->V6)', t=12, m=10, y=6, ref=0.24310891093766832, comp=0.9264859417891509,
              truth=dict(NDE=0.026149, NIE=0.276690))]
METHODS = ('DeepMed', 'Lasso', 'RF', 'GBM')


def load_archive():
    spec = importlib.util.spec_from_file_location('table2_archived', ROOT / 'code' / 'sigma_original' / 'table2.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_once(mod, df, seed: int) -> list:
    rows = []
    for p in PATHS:
        torch.manual_seed(seed)
        with contextlib.redirect_stdout(io.StringIO()):
            res = mod.test_mediation_path_all_methods(df, p['t'], p['m'], p['y'], p['name'], p['ref'], p['comp'])
        truth = dict(p['truth'], TE=p['truth']['NDE'] + p['truth']['NIE'])
        for meth in METHODS:
            for eff in ('NDE', 'NIE', 'TE'):
                est = res[meth][f'{eff}_raw']
                rows.append(dict(pathway=p['name'], method=meth, effect=eff, torch_seed=seed, estimate=est, bias=truth[eff] - est,
                                 se=res[meth][f'{eff}_raw_SE']))
    return rows


def seed_search(best: pd.DataFrame, paper: pd.DataFrame, n_seeds: int) -> dict:
    """Implied U for each placeholder SE, in the order the archive draws them; look for a global NumPy seed giving them."""
    order = [(p['name'], m, e) for p in PATHS for m in METHODS for e in ('NDE', 'NIE', 'TE')]
    est = best.set_index(['pathway', 'method', 'effect']).estimate
    se = paper.set_index(['pathway', 'method', 'effect']).se
    u = np.array([(se[k] - 0.005) / abs(est[k]) for k in order])
    tol = np.array([0.00005 / abs(est[k]) + 1e-9 for k in order])     # the paper prints 4 decimals
    best_s, best_hits = -1, -1
    for s in range(n_seeds):
        d = np.random.RandomState(s).uniform(0.01, 0.05, len(u))
        hits = int((np.abs(d - u) <= tol).sum())
        if hits > best_hits:
            best_s, best_hits = s, hits
            if hits == len(u):
                break
    return dict(implied_u_in_range=int(((u >= 0.01 - tol) & (u <= 0.05 + tol)).sum()), draws=len(u), best_seed=best_s, best_hits=best_hits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--deepmed-seeds', type=int, default=20)
    ap.add_argument('--seed-search', type=int, default=0)
    a = ap.parse_args()
    mod = load_archive()
    df = mod.load_data(str(DATA))
    rows = []
    for s in range(a.deepmed_seeds):
        np.random.seed(s)
        rows += run_once(mod, df, s)
    t = pd.DataFrame(rows)
    paper = pd.read_csv(ROOT / 'results' / 'table1_paper.csv').rename(columns={'bias': 'paper_bias', 'se': 'se'})
    paper = paper[paper.method != 'SIGMA']
    t = t.merge(paper[['pathway', 'method', 'effect', 'paper_bias']], on=['pathway', 'method', 'effect'])
    t['gap'] = (t.bias - t.paper_bias).abs()
    t.to_csv(ROOT / 'results' / 'table1_baselines_archive.csv', index=False)
    # Lasso / RF / GBM: identical across seeds; DeepMed: the torch seed whose three effects come closest, per pathway
    dm = t[t.method == 'DeepMed'].groupby(['pathway', 'torch_seed']).gap.max().reset_index()
    pick = dm.loc[dm.groupby('pathway').gap.idxmin()].set_index('pathway').torch_seed
    best = pd.concat([t[(t.method != 'DeepMed') & (t.torch_seed == 0)],
                      t[(t.method == 'DeepMed') & (t.torch_seed == t.pathway.map(pick))]])
    best = best.merge(pd.read_csv(ROOT / 'results' / 'table1_paper.csv')[['pathway', 'method', 'effect', 'se']].rename(columns={'se': 'paper_se'}),
                      on=['pathway', 'method', 'effect'])
    best.to_csv(ROOT / 'results' / 'table1_baselines_archive_best.csv', index=False)
    pd.set_option('display.width', 220)
    print(best[['pathway', 'method', 'effect', 'torch_seed', 'estimate', 'bias', 'paper_bias', 'gap', 'paper_se']].round(4).to_string(index=False))
    spread = t[t.method == 'DeepMed'].groupby(['pathway', 'effect']).bias.agg(['min', 'max']).round(4)
    print('\nDeepMed bias range over torch seeds:\n', spread.to_string())
    if a.seed_search:
        paper_all = pd.read_csv(ROOT / 'results' / 'table1_paper.csv')
        print('\nplaceholder-SE seed search:', seed_search(best, paper_all, a.seed_search))


if __name__ == '__main__':
    main()
