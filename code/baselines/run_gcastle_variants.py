"""PC, ICA-LiNGAM and NOTEARS from gcastle 1.0.3 with its defaults (the library that gives the paper's GraN-DAG numbers).

gcastle defaults: PC(variant='original', alpha=0.05, ci_test='fisherz'); ICALiNGAM(max_iter=1000, thresh=0.3, random_state=0 here);
Notears(lambda1=0.1, loss_type='l2', max_iter=100, h_tol=1e-8, rho_max=1e16, w_threshold=0.3). Same input as every other method
(the step-1 imputed table, z-scored by run_discovery_baseline.load_matrix). Results go to
<dataset>/baselines/<method>_gcastle/{pred_adj.csv,result.json}; existing results are kept.

    .venv/Scripts/python.exe code/baselines/run_gcastle_variants.py --root runs/sigma_r3/data_stated [--workers 8]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MAIN = ['LowDim-L-k3', 'LowDim-N-k3', 'LowDim-P-k3', 'LowDim-D-k3', 'MidDim-C', 'MidDim-S', 'MidDim-D', 'MidDim-P', 'HigDim-S', 'HigDim-D']


def one(job):
    d, method = job
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    from castle.algorithms import PC, ICALiNGAM, Notears
    from run_discovery_baseline import load_matrix
    out = d / 'baselines' / f'{method}_gcastle'
    if (out / 'result.json').exists():
        return f'[skip] {d.name} {method}'
    out.mkdir(parents=True, exist_ok=True)
    rec = json.loads((d / 'repro_dataset.json').read_text())
    x, cols = load_matrix(str(d / f"{rec['dataset_id']}_data_imputed_vae.csv"))
    model = {'pc': lambda: PC(), 'icalingam': lambda: ICALiNGAM(random_state=0), 'notears': lambda: Notears()}[method]()
    t0 = time.time()
    model.learn(x)
    runtime = time.time() - t0
    a = np.asarray(model.causal_matrix).astype(int)
    np.fill_diagonal(a, 0)
    pd.DataFrame(a, index=cols, columns=cols).to_csv(out / 'pred_adj.csv')
    (out / 'result.json').write_text(json.dumps(dict(method=f'{method}_gcastle', library='gcastle 1.0.3 defaults', runtime_sec=runtime,
                                                     edges=int(a.sum()))))
    return f'[done] {d.name} {method} {runtime:.0f}s edges={int(a.sum())}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    jobs = [(Path(a.root) / f'{n}_s123', m) for n in reversed(MAIN) for m in ('pc', 'notears', 'icalingam')]
    with ProcessPoolExecutor(a.workers) as ex:
        for line in ex.map(one, jobs):
            print(line, flush=True)


if __name__ == '__main__':
    main()
