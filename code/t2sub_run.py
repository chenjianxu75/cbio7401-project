"""Table 2 exploration: SIGMA's step 2 trained on a reduced set of variables of each p = 500 dataset (runs on the cluster).

Variable sets, built from the step-1 imputed table (the input SIGMA's step 2 reads):
    roles    X, Y and the generator's mediators M
    scr20    X, Y and the 18 variables with the largest max(|corr with X|, |corr with Y|)
    scr50    the same with 48 variables
Each set is trained with the Appendix settings, without and with background knowledge ("mask": the treatment X gets no parents and the
outcome Y no children, SIGMA_NO_PARENTS / SIGMA_NO_CHILDREN in step 2). Every run gets its own folder <out>/<dataset>/<set>_<mask>/s<seed>/.

    python t2sub_run.py --out DIR --step2 sg_rma_step2_structure_discovery.py --workers 20 DATASET_DIR [DATASET_DIR ...]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SETS = {'roles': None, 'scr20': 20, 'scr50': 50}


def build(dsdir: Path, out: Path) -> list:
    rec = json.loads((dsdir / 'repro_dataset.json').read_text())
    name, roles = rec['dataset_id'], rec['stats']['roles']
    x, y, med = roles['X'], roles['Y'], list(roles.get('M') or [])
    df = pd.read_csv(dsdir / f'{name}_data_imputed_vae.csv')
    gt = np.loadtxt(dsdir / f'{name}_adj.csv', delimiter=',').astype(int)
    z = df.to_numpy(float)
    z = (z - z.mean(0)) / np.where(z.std(0) > 0, z.std(0), 1)
    r = np.abs(z.T @ z[:, [x, y]] / len(z)).max(axis=1)
    r[[x, y]] = np.inf
    order = [int(v) for v in np.argsort(-r)]
    made = []
    for s, k in SETS.items():
        nodes = sorted({x, y, *med}) if k is None else sorted(order[:k])
        d = out / dsdir.name / s
        d.mkdir(parents=True, exist_ok=True)
        sub = f'{name}_{s}'
        df.iloc[:, nodes].to_csv(d / f'{sub}_data_imputed_vae.csv', index=False)
        np.savetxt(d / f'{sub}_adj.csv', gt[np.ix_(nodes, nodes)], fmt='%d', delimiter=',')
        info = dict(dataset=name, set=s, nodes=nodes, x=nodes.index(x), y=nodes.index(y), x_orig=x, y_orig=y, m_orig=med,
                    mediators_kept=[m for m in med if m in nodes])
        (d / 'nodes.json').write_text(json.dumps(info))
        made.append((d, sub, info))
    return made


def run_one(job: tuple) -> dict:
    d, sub, info, mask, seed, step2, py = job
    w = d.parent / f'{d.name}_{mask}' / f's{seed}'
    w.mkdir(parents=True, exist_ok=True)
    for f in (f'{sub}_data_imputed_vae.csv', f'{sub}_adj.csv', 'nodes.json'):
        if not (w / f).exists():
            try:
                os.symlink(d / f, w / f)
            except OSError:                     # Windows without symlink rights (local tests)
                shutil.copy(d / f, w / f)
    env = dict(os.environ, SIGMA_DATA_DIR='.', SIGMA_DATASET_NAME=sub, SIGMA_SEED=str(seed), CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1')
    if mask == 'mask':
        env.update(SIGMA_NO_PARENTS=str(info['x']), SIGMA_NO_CHILDREN=str(info['y']))
    t0 = time.time()
    with open(w / 'step2.log', 'w') as log:
        rc = subprocess.call([py, step2], cwd=w, env=env, stdout=log, stderr=subprocess.STDOUT)
    res = dict(run=str(w), rc=rc, seconds=round(time.time() - t0, 1),
               weights=(w / 'step2_structure_results' / f'{sub}_adj_weighted.csv').exists())
    print(json.dumps(res), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--step2', required=True)
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--seeds', default='1,2,3')
    ap.add_argument('datasets', nargs='+')
    a = ap.parse_args()
    out = Path(a.out)
    jobs = []
    for ds in a.datasets:
        for d, sub, info in build(Path(ds), out):
            for mask in ('nomask', 'mask'):
                for seed in map(int, a.seeds.split(',')):
                    jobs.append((d, sub, info, mask, seed, str(Path(a.step2).resolve()), sys.executable))
    jobs.sort(key=lambda j: -len(j[2]['nodes']))      # largest sets first
    print(f'{len(jobs)} runs on {a.workers} workers', flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(run_one, jobs))
    (out / 'runs_summary.json').write_text(json.dumps(res, indent=1))
    print('failed:', [r['run'] for r in res if r['rc'] or not r['weights']])


if __name__ == '__main__':
    main()
