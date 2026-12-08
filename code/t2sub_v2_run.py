"""Table 2 at p = 500 / 1000 / 2000 with a reduced set of variables, from the raw data (special treatment; runs on the cluster).

Unlike t2sub_run.py, step 1 runs on the reduced set too, so no full-width imputation (or large GPU) is needed:
    1. variable set from the raw data with missing values:
         roles    X, Y and the generator's mediators M
         scr20    X, Y and the 18 variables with the largest max(|corr with X|, |corr with Y|) (pairwise complete observations)
    2. step 1 (VAE imputation, archived settings, seed 0) on that set; if the imputed table has NaN, it is rerun with
       SIGMA_STEP1_STANDARDIZE_FIX=1, as for the full-width runs;
    3. step 2 at the Appendix settings, without and with the treatment / outcome mask, seeds 1..3.
Files keep the archive's naming: columns V0..V{k-1}, node types keyed '0'..'k-1'.

    python t2sub_v2_run.py --out DIR --step1 S1.py --step2 S2.py --workers 24 DATASET_DIR [DATASET_DIR ...]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SETS = {'roles': None, 'scr20': 20}


def build(dsdir: Path, out: Path) -> list:
    rec = json.loads((dsdir / 'repro_dataset.json').read_text())
    name, roles = rec['dataset_id'], rec['stats']['roles']
    x, y, med = roles['X'], roles['Y'], list(roles.get('M') or [])
    raw = pd.read_csv(dsdir / f'{name}_data.csv')
    complete = pd.read_csv(dsdir / f'{name}_data_complete.csv')
    meta = json.loads((dsdir / f'{name}_metadata.json').read_text())
    gt = np.loadtxt(dsdir / f'{name}_adj.csv', delimiter=',').astype(int)
    r = np.maximum(raw.corrwith(raw.iloc[:, x]).abs().to_numpy(), raw.corrwith(raw.iloc[:, y]).abs().to_numpy())
    r = np.nan_to_num(r, nan=0.0)
    r[[x, y]] = np.inf
    order = [int(v) for v in np.argsort(-r)]
    made = []
    for s, k in SETS.items():
        nodes = sorted({x, y, *med}) if k is None else sorted(order[:k])
        d = out / dsdir.name / s
        sub = f'{name}_{s}'
        if (d / 'nodes.json').exists():                 # set built by an earlier run: reuse it, files unchanged
            made.append((d, sub, json.loads((d / 'nodes.json').read_text())))
            continue
        d.mkdir(parents=True, exist_ok=True)
        cols = {raw.columns[v]: f'V{i}' for i, v in enumerate(nodes)}
        raw.iloc[:, nodes].rename(columns=cols).to_csv(d / f'{sub}_data.csv', index=False)
        complete.iloc[:, nodes].rename(columns=cols).to_csv(d / f'{sub}_data_complete.csv', index=False)
        types = {str(i): meta['node_types'][str(v)] for i, v in enumerate(nodes)}
        (d / f'{sub}_metadata.json').write_text(json.dumps(dict(node_types=types, source=name, nodes=nodes)))
        np.savetxt(d / f'{sub}_adj.csv', gt[np.ix_(nodes, nodes)], fmt='%d', delimiter=',')
        info = dict(dataset=name, set=s, nodes=nodes, x=nodes.index(x), y=nodes.index(y), x_orig=x, y_orig=y, m_orig=med,
                    mediators_kept=[m for m in med if m in nodes])
        (d / 'nodes.json').write_text(json.dumps(info))
        made.append((d, sub, info))
    return made


def step1(job: tuple) -> dict:
    d, sub, step1_py, py = job
    out = d / f'{sub}_data_imputed_vae.csv'
    res = dict(set=str(d), fallback=False)
    for fix in ('0', '1'):
        if out.exists() and fix == '0':
            break
        env = dict(os.environ, SIGMA_DATA_DIR='.', SIGMA_DATASET_NAME=sub, SIGMA_SEED='0', CUDA_VISIBLE_DEVICES='',
                   OMP_NUM_THREADS='1', SIGMA_STEP1_FAST_LOSS='1')
        if fix == '1':
            env['SIGMA_STEP1_STANDARDIZE_FIX'] = '1'
        t0 = time.time()
        with open(d / f'step1_fix{fix}.log', 'w') as log:
            rc = subprocess.call([py, step1_py], cwd=d, env=env, stdout=log, stderr=subprocess.STDOUT)
        res.update(rc=rc, seconds=round(time.time() - t0, 1))
        if out.exists() and not pd.read_csv(out).isna().any().any():
            res['fallback'] = fix == '1'
            break
        if out.exists():
            out.rename(d / f'{sub}_data_imputed_vae_nan_fix{fix}.csv')
    res['ok'] = out.exists()
    if res['fallback']:
        (d / 'STEP1_FALLBACK_USED').write_text('SIGMA_STEP1_STANDARDIZE_FIX=1\n')
    print(json.dumps(res), flush=True)
    return res


def step2(job: tuple) -> dict:
    d, sub, info, mask, seed, step2_py, py = job
    w = d.parent / f'{d.name}_{mask}' / f's{seed}'
    w.mkdir(parents=True, exist_ok=True)
    for f in (f'{sub}_data_imputed_vae.csv', f'{sub}_adj.csv', 'nodes.json'):
        if not (w / f).exists():
            os.symlink(d / f, w / f)
    env = dict(os.environ, SIGMA_DATA_DIR='.', SIGMA_DATASET_NAME=sub, SIGMA_SEED=str(seed), CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1')
    if mask == 'mask':
        env.update(SIGMA_NO_PARENTS=str(info['x']), SIGMA_NO_CHILDREN=str(info['y']))
    t0 = time.time()
    with open(w / 'step2.log', 'w') as log:
        rc = subprocess.call([py, step2_py], cwd=w, env=env, stdout=log, stderr=subprocess.STDOUT)
    res = dict(run=str(w), rc=rc, seconds=round(time.time() - t0, 1),
               weights=(w / 'step2_structure_results' / f'{sub}_adj_weighted.csv').exists())
    print(json.dumps(res), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--step1', required=True)
    ap.add_argument('--step2', required=True)
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--seeds', default='1,2,3')
    ap.add_argument('datasets', nargs='+')
    a = ap.parse_args()
    out = Path(a.out)
    s1, s2 = str(Path(a.step1).resolve()), str(Path(a.step2).resolve())
    sets = [m for ds in a.datasets for m in build(Path(ds), out)]
    with ThreadPoolExecutor(a.workers) as ex:
        r1 = list(ex.map(step1, [(d, sub, s1, sys.executable) for d, sub, _ in sets]))
    ok = {r['set'] for r in r1 if r['ok']}
    jobs = [(d, sub, info, mask, seed, s2, sys.executable) for d, sub, info in sets if str(d) in ok
            for mask in ('nomask', 'mask') for seed in map(int, a.seeds.split(','))]
    jobs.sort(key=lambda j: -len(j[2]['nodes']))
    print(f'{len(jobs)} step-2 runs on {a.workers} workers', flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        r2 = list(ex.map(step2, jobs))
    (out / 'runs_summary.json').write_text(json.dumps(dict(step1=r1, step2=r2), indent=1))
    print('step 1 failed:', [r['set'] for r in r1 if not r['ok']])
    print('step 2 failed:', [r['run'] for r in r2 if r['rc'] or not r['weights']])


if __name__ == '__main__':
    main()
