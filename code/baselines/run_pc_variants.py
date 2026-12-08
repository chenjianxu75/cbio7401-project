"""PC (causal-learn) with a limited conditioning-set size (max_k), for the search toward the paper's PC numbers (2026-11-24).

Library defaults otherwise (alpha 0.05, Fisher-z, stable, uc_rule 0, uc_priority 2), same input as every method. Small alpha does not
lower PC (its F1 saturates near 0.72-0.80 on LowDim-L and MidDim-P); a depth limit leaves indirect associations in the skeleton.
Results: <dataset>/baselines/pc_maxk<k>/{pred_adj.csv,result.json}; existing results are kept.

    .venv/Scripts/python.exe code/baselines/run_pc_variants.py --root runs/sigma_r3/data_stated --max-k 0,1,2 [--alpha 0.05,0.001] [--workers 8]
Folders: pc_maxk<k> for alpha 0.05, pc_maxk<k>_a<alpha> otherwise.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MAIN = ['HigDim-S', 'HigDim-D', 'MidDim-S', 'MidDim-D', 'MidDim-P', 'MidDim-C', 'LowDim-L-k3', 'LowDim-N-k3', 'LowDim-P-k3', 'LowDim-D-k3']


def folder(k: int, alpha: float, uc: tuple = (0, 2)) -> str:
    name = f'pc_maxk{k}' if alpha == 0.05 else f'pc_maxk{k}_a{alpha:g}'
    return name if uc == (0, 2) else f'{name}_uc{uc[0]}p{uc[1]}'


def one(job):
    d, k, alpha, uc = job
    from causallearn.search.ConstraintBased.PC import pc
    from run_discovery_baseline import load_matrix
    out = d / 'baselines' / folder(k, alpha, uc)
    if (out / 'result.json').exists():
        return f'[skip] {d.name} max_k={k} alpha={alpha:g}'
    out.mkdir(parents=True, exist_ok=True)
    rec = json.loads((d / 'repro_dataset.json').read_text())
    x, cols = load_matrix(str(d / f"{rec['dataset_id']}_data_imputed_vae.csv"))
    t0 = time.time()
    g = pc(x, alpha=alpha, indep_test='fisherz', stable=True, uc_rule=uc[0], uc_priority=uc[1], show_progress=False, max_k=k).G.graph
    p = g.shape[0]
    a = np.zeros((p, p), dtype=int)
    for i in range(p):
        for j in range(p):
            if i != j and ((g[i, j] == -1 and g[j, i] == 1) or (g[i, j] == -1 and g[j, i] == -1) or (g[i, j] == 1 and g[j, i] == 1)):
                a[i, j] = 1          # i -> j, or an undirected / bidirected pair kept in both directions, as in run_pc
    pd.DataFrame(a, index=cols, columns=cols).to_csv(out / 'pred_adj.csv')
    runtime = time.time() - t0
    (out / 'result.json').write_text(json.dumps(dict(method='pc', max_k=k, alpha=alpha, uc_rule=uc[0], uc_priority=uc[1], runtime_sec=runtime, edges=int(a.sum()))))
    return f'[done] {d.name} max_k={k} alpha={alpha:g} {runtime:.0f}s edges={int(a.sum())}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--max-k', default='0,1,2')
    ap.add_argument('--alpha', default='0.05')
    ap.add_argument('--uc', default='0:2', help='uc_rule:uc_priority pairs, comma separated')
    ap.add_argument('--only', default='', help='comma-separated dataset names (default: all ten)')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    names = [n for n in MAIN if not a.only or n in a.only.split(',')]
    ucs = [tuple(int(v) for v in u.split(':')) for u in a.uc.split(',')]
    jobs = [(Path(a.root) / f'{n}_s123', int(k), float(al), uc) for k in a.max_k.split(',') for al in a.alpha.split(',') for uc in ucs
            for n in names]
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one, j): j for j in jobs}
        for f in as_completed(futs):
            try:
                print(f.result(), flush=True)
            except Exception as e:                       # one failed fit must not stop the others
                print(f'[FAIL] {futs[f][0].name} max_k={futs[f][1]} alpha={futs[f][2]:g}: {type(e).__name__}: {str(e)[:120]}', flush=True)


if __name__ == '__main__':
    main()
