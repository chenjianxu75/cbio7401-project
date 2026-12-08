"""Mean-imputed inputs for the Table 5 baselines (2026-11-25).

The paper does not say how the baselines handled the missing values (10% of the cells, MAR, in 20% of the variables). Our
baseline runs so far used SIGMA's VAE-imputed table; column-mean imputation is the common default and the other candidate.

Raw data: runs/sigma_r3/data_stated_raw/<name>_s123/, regenerated with the archived generator (make_paper_datasets.py, stated
variant, seed 123). This script checks, for the ten Table 5 datasets, that the regenerated graph equals the one in
runs/sigma_r3/data_stated/ and that the VAE-imputed table used so far is a row permutation of the regenerated data (step 1
shuffles the rows) with equal observed cells. Then it writes <dataset_id>_data_imputed_mean.csv next to the raw data, in the
generator's row order (each NaN replaced by its column's observed mean); an existing file is left unchanged.

    py -3.9 code/make_meanimputed_inputs.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAIN = ['LowDim-L-k3', 'LowDim-N-k3', 'LowDim-P-k3', 'LowDim-D-k3', 'MidDim-C', 'MidDim-S', 'MidDim-D', 'MidDim-P', 'HigDim-S',
        'HigDim-D']


def main():
    for name in MAIN:
        old, raw = ROOT / 'runs/sigma_r3/data_stated' / f'{name}_s123', ROOT / 'runs/sigma_r3/data_stated_raw' / f'{name}_s123'
        did = json.loads((old / 'repro_dataset.json').read_text())['dataset_id']
        assert json.loads((raw / 'repro_dataset.json').read_text())['dataset_id'] == did
        g_old = np.loadtxt(old / f'{did}_adj.csv', delimiter=',')
        g_new = np.loadtxt(raw / f'{did}_adj.csv', delimiter=',')
        x = pd.read_csv(raw / f'{did}_data.csv')
        v = pd.read_csv(old / f'{did}_data_imputed_vae.csv')
        assert list(x.columns) == list(v.columns), name
        obs = x.notna().to_numpy()
        # step 1 shuffles the rows: find each VAE row in the raw table by its fully observed columns, then compare every observed cell
        full = [c for c in x.columns if x[c].notna().all()]
        key = lambda df: [tuple(r) for r in np.round(df[full].to_numpy(float), 9)]  # noqa: E731
        where = {k: i for i, k in enumerate(key(x))}
        perm = np.array([where.get(k, -1) for k in key(v)])
        ok = len(where) == len(x) and (perm >= 0).all() and len(set(perm)) == len(x)
        diff = np.abs(x.to_numpy(float)[perm][obs[perm]] - v.to_numpy(float)[obs[perm]]).max() if ok else np.inf
        miss_cols = int((~obs).any(axis=0).sum())
        print(f'{name}: graph identical {np.array_equal(g_old, g_new)}, VAE table is a row permutation {ok}, observed cells max '
              f'|diff| after it {diff:.1e}, missing {(~obs).mean():.3f} of cells in {miss_cols} of {x.shape[1]} columns')
        out = raw / f'{did}_data_imputed_mean.csv'
        if out.exists():
            print(f'  [keep] {out.name} exists')
            continue
        x.fillna(x.mean()).to_csv(out, index=False)


if __name__ == '__main__':
    main()
