"""Table 1, DeepMed: which archived data file and torch seed give the paper's DeepMed estimates?

The paper's DeepMed estimates, read as the midpoints of its confidence intervals (code/table1_baselines_archive.py shows that the
cells of each row come from different methods, so the CI midpoint is the safer reading):
    Pathway 1: NDE -0.0715, NIE 0.1723, TE 0.1008       Pathway 2: NDE 0.0103, NIE 0.1370, TE 0.1473
Runs the archived DeepMed (code/sigma_original/table2.py: train_deepmed_model, estimate_effects_deepmed) unchanged, with the
archived preprocessing, on every complete data file of the archived dataset and torch seeds 0..S-1.

    py -3.9 code/table1_deepmed_sweep.py [--seeds 20] [--seed-start 0] [--files dae_n1000,...] [--out NAME] [--workers 8]
Writes results/table1_deepmed_sweep.csv (or results/NAME).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from table1_baselines_archive import PATHS, load_archive  # noqa: E402

BASE = Path(r'C:/Users/17811/Desktop/NIPS/NIPS_BMA_EIF_3NODE (2) (1)/NIPS_BMA_EIF_3NODE/synthetic_data_output_revised')
FILES = {'dae_n1000': 'dataset_p20_n1000_k2_par1_chn1_seed123_data_imputed_dae.csv',
         'joint_vae_n1000': 'dataset_p20_n1000_k2_par1_chn1_seed123_data_imputed_joint_vae.csv',
         'v2_n1000': 'dataset_p20_n1000_k2_par1_chn1_seed123_data_imputed_v2.csv',
         'vae_n10000': 'dataset_p20_n1000_k2_par1_chn1_seed123_data_imputed_vae.csv',
         'complete_n10000': 'dataset_p20_n1000_k2_par1_chn1_seed123_data_complete.csv'}
PAPER = {'Pathway 1 (V5->V19->V16)': (-0.0715, 0.1723, 0.1008), 'Pathway 2 (V12->V10->V6)': (0.0103, 0.1370, 0.1473)}


def one(job):
    name, seed = job
    import torch
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    mod = load_archive()
    df = mod.load_data(str(BASE / FILES[name]))
    rows = []
    for p in PATHS:
        x = df.iloc[:, p['t']].values.reshape(-1, 1)
        m = df.iloc[:, p['m']].values.reshape(-1, 1)
        y = df.iloc[:, p['y']].values.reshape(-1, 1)
        sx = StandardScaler().fit(x)
        sm = StandardScaler().fit(m)
        xs = sx.transform(x)
        ref = sx.transform(np.array([[p['ref']]]))[0, 0]
        comp = sx.transform(np.array([[p['comp']]]))[0, 0]
        xtr, _, mtr, _, ytr, _ = train_test_split(x, m, y, test_size=0.2, random_state=42)
        torch.manual_seed(seed)
        with contextlib.redirect_stdout(io.StringIO()):
            model = mod.train_deepmed_model(sx.transform(xtr), sm.transform(mtr), StandardScaler().fit_transform(ytr))
            e = mod.estimate_effects_deepmed(model, xs, ref, comp)
        target = PAPER[p['name']]
        est = (e['NDE'], e['NIE'], e['ATE'])
        rows.append(dict(data=name, torch_seed=seed, pathway=p['name'], nde=est[0], nie=est[1], te=est[2],
                         gap=float(np.max(np.abs(np.array(est) - target)))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=20)
    ap.add_argument('--seed-start', type=int, default=0)
    ap.add_argument('--files', default=','.join(FILES))
    ap.add_argument('--out', default='table1_deepmed_sweep.csv')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    jobs = [(n, s) for n in a.files.split(',') for s in range(a.seed_start, a.seed_start + a.seeds)]
    with ProcessPoolExecutor(a.workers) as ex:
        t = pd.DataFrame([r for part in ex.map(one, jobs) for r in part])
    t.to_csv(ROOT / 'results' / a.out, index=False)
    pd.set_option('display.width', 220)
    print('closest run per pathway and data file:')
    print(t.loc[t.groupby(['pathway', 'data']).gap.idxmin()].round(4).to_string(index=False))
    print('\nspread over seeds:')
    print(t.groupby(['pathway', 'data'])[['nde', 'nie', 'te']].agg(['min', 'max']).round(3).to_string())
    print('\npaper (CI midpoints):', PAPER)


if __name__ == '__main__':
    main()
