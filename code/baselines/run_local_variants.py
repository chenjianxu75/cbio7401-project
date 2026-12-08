"""Table 5 baselines: more settings of PC, NOTEARS and ICA-LiNGAM, run locally (2026-11-25, search toward the paper's cells).

Analysis: how close each baseline can be brought to the paper on every dataset (selection on the target). Each variant is one folder under
runs/sigma_r3/data_stated/<dataset>/baselines/, which code/baseline_per_dataset_select.py reads:
    pc_in<input>_k<max_k>_a<alpha>[_n<n>d<draw>]   causal-learn PC, Fisher-z, stable, uc_rule 0, uc_priority 2; k "all" = no limit
    notears_in<input>_l<lambda1>[_n<n>d<draw>]     vendored linear NOTEARS, l2 loss, w_threshold 0 (raw W saved, thresholds later)
    icalingam_in<input>_s<seed>[_n<n>d<draw>]      lingam ICALiNGAM, max_iter 1000, random_state = seed
<input>:
    vae   SIGMA's step-1 table, which every earlier baseline run used;
    mean  column-mean imputation of the raw data (runs/sigma_r3/data_stated_raw, code/make_meanimputed_inputs.py);
    raw   the raw data with its missing values, PC only, with test-wise deletion (causal-learn's mv_fisherz).
n / draw: a random subsample of n rows of that input (numpy default_rng(draw)).
Every column is z-scored, as in run_discovery_baseline.py. Existing results are kept; a failed fit is printed and skipped.

    .venv/Scripts/python.exe code/baselines/run_local_variants.py --method pc --inputs vae,mean,raw --max-k all,0,1 --alpha 0.05,0.001
        [--n 300,1000 --draws 0,1,2] [--only MidDim-S,HigDim-D] [--workers 14]
    ... --method notears --inputs vae,mean --lambda1 0,0.03,0.1,0.3
    ... --method icalingam --inputs vae,mean --seeds 0-19
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
MAIN = ['HigDim-S', 'HigDim-D', 'MidDim-S', 'MidDim-D', 'MidDim-P', 'MidDim-C', 'LowDim-L-k3', 'LowDim-N-k3', 'LowDim-P-k3', 'LowDim-D-k3']
STATED, RAW = ROOT / 'runs/sigma_r3/data_stated', ROOT / 'runs/sigma_r3/data_stated_raw'


def load(name: str, inp: str, n: int, draw: int):
    did = json.loads((STATED / f'{name}_s123' / 'repro_dataset.json').read_text())['dataset_id']
    f = {'vae': STATED / f'{name}_s123' / f'{did}_data_imputed_vae.csv',
         'mean': RAW / f'{name}_s123' / f'{did}_data_imputed_mean.csv',
         'raw': RAW / f'{name}_s123' / f'{did}_data.csv'}[inp]
    df = pd.read_csv(f)
    x = df.to_numpy(float)
    if inp != 'raw' and np.isnan(x).any():
        raise ValueError(f'{f} has missing values')
    sd = np.nanstd(x, axis=0)
    sd[sd == 0] = 1.0
    x = (x - np.nanmean(x, axis=0)) / sd
    if n:
        x = x[np.sort(np.random.default_rng(draw).choice(len(x), n, replace=False))]
    return x, list(df.columns), str(f)


def folder(method: str, inp: str, v, n: int, draw: int) -> str:
    sub = f'_n{n}d{draw}' if n else ''
    if method == 'pc':
        k, alpha = v
        return f'pc_in{inp}_k{"all" if k is None else k}_a{alpha:g}{sub}'
    return f'notears_in{inp}_l{v:g}{sub}' if method == 'notears' else f'icalingam_in{inp}_s{v}{sub}'


def one(job):
    name, method, inp, v, n, draw = job
    out = STATED / f'{name}_s123' / 'baselines' / folder(method, inp, v, n, draw)
    if (out / 'result.json').exists():
        return f'[skip] {name} {out.name}'
    x, cols, src = load(name, inp, n, draw)
    t0 = time.time()
    w = None
    if method == 'pc':
        from causallearn.search.ConstraintBased.PC import pc
        k, alpha = v
        g = pc(x, alpha=alpha, indep_test='mv_fisherz' if inp == 'raw' else 'fisherz', stable=True, uc_rule=0, uc_priority=2,
               show_progress=False, max_k=k).G.graph
        p = g.shape[0]
        a = np.zeros((p, p), dtype=int)
        for i in range(p):
            for j in range(p):
                if i != j and ((g[i, j] == -1 and g[j, i] == 1) or (g[i, j] == -1 and g[j, i] == -1) or (g[i, j] == 1 and g[j, i] == 1)):
                    a[i, j] = 1          # i -> j, or an undirected / bidirected pair kept in both directions, as in run_pc
        prm = dict(library='causal-learn', indep_test='mv_fisherz' if inp == 'raw' else 'fisherz', alpha=alpha, max_k=k, stable=True,
                   uc_rule=0, uc_priority=2)
    elif method == 'notears':
        from notears_linear import notears_linear
        w = notears_linear(x, lambda1=v, loss_type='l2', max_iter=100, h_tol=1e-8, rho_max=1e16, w_threshold=0.0)
        a = (np.abs(w) > 0).astype(int)
        prm = dict(library='xunzheng/notears linear.py (vendored)', lambda1=v, loss_type='l2', max_iter=100, h_tol=1e-8,
                   rho_max=1e16, w_threshold=0.0)
    else:
        import lingam
        m = lingam.ICALiNGAM(random_state=v, max_iter=1000)
        m.fit(x)
        w = m.adjacency_matrix_.T        # lingam: B[i, j] != 0 means j -> i
        a = (np.abs(w) > 0).astype(int)
        prm = dict(library='lingam', model='ICALiNGAM', max_iter=1000, random_state=v)
    runtime = time.time() - t0
    np.fill_diagonal(a, 0)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(a, index=cols, columns=cols).to_csv(out / 'pred_adj.csv')
    if w is not None:
        pd.DataFrame(w, index=cols, columns=cols).to_csv(out / 'pred_weights.csv')
    (out / 'result.json').write_text(json.dumps(dict(method=method, input=inp, data=src, rows=int(len(x)), subsample_draw=draw if n else None,
                                                     params=prm, runtime_sec=runtime, edges=int(a.sum())), indent=2))
    return f'[done] {name} {out.name} {runtime:.0f}s edges={int(a.sum())}'


def seeds(text: str) -> list:
    if '-' in text:
        a, b = text.split('-')
        return list(range(int(a), int(b) + 1))
    return [int(s) for s in text.split(',')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=['pc', 'notears', 'icalingam'])
    ap.add_argument('--inputs', default='vae')
    ap.add_argument('--max-k', default='all')
    ap.add_argument('--alpha', default='0.05')
    ap.add_argument('--lambda1', default='0.1')
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--n', default='', help='subsample sizes, comma separated (default: all rows)')
    ap.add_argument('--draws', default='0')
    ap.add_argument('--only', default='', help='comma-separated dataset folders without _s123 (default: all ten)')
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args()
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[k] = str(a.threads)
    names = [n for n in MAIN if not a.only or n in a.only.split(',')]
    if a.method == 'pc':
        vals = [(None if k == 'all' else int(k), float(al)) for k in a.max_k.split(',') for al in a.alpha.split(',')]
    elif a.method == 'notears':
        vals = [float(v) for v in a.lambda1.split(',')]
    else:
        vals = seeds(a.seeds)
    subs = [(int(n), int(d)) for n in a.n.split(',') if n for d in a.draws.split(',')] or [(0, 0)]
    jobs = [(name, a.method, inp, v, n, d) for name in names for inp in a.inputs.split(',') for v in vals for n, d in subs
            if not (inp == 'raw' and a.method != 'pc')]
    print(f'{len(jobs)} jobs, {a.workers} workers x {a.threads} threads', flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one, j): j for j in jobs}
        for f in as_completed(futs):
            try:
                print(f.result(), flush=True)
            except Exception as e:                       # one failed fit must not stop the others
                j = futs[f]
                print(f'[FAIL] {j[0]} {folder(j[1], j[2], j[3], j[4], j[5])}: {type(e).__name__}: {str(e)[:150]}', flush=True)


if __name__ == '__main__':
    main()
