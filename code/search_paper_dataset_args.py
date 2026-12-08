"""Find generator arguments whose treatment, outcome, mediators and variable types match the paper's dataset descriptions.

Appendix E names the variables of nine of the ten datasets. The archived dataset (seed 123) has X = V8, Y = V13, the same
as the paper's LowDim sets, so seed 123 is the first candidate. No training; ground truth is skipped.

    py -3.9 code/search_paper_dataset_args.py [--seeds 123] [--workers 8]
Writes results/paper_dataset_args_search.csv.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code' / 'sigma'))

# Appendix E: treatment, outcome, {mediator: type}, outcome type. c = continuous, b = binary, k = categorical.
PAPER = {
    'LowDim-N': dict(p=20, X=8, Y=13, M={2: 'c', 18: 'k'}, kappa=1, ell=3),
    'LowDim-P': dict(p=20, X=8, Y=13, M={2: 'c', 18: 'k', 7: 'b'}, kappa=2, ell=2),
    'LowDim-D': dict(p=20, X=8, Y=13, M={2: 'c', 16: 'c', 19: 'c', 18: 'k', 11: 'b'}, kappa=1, ell=6),
    'MidDim-S': dict(p=100, X=35, Y=17, M={2: 'k', 13: 'b', 14: 'c'}, kappa=1, ell=3),
    'MidDim-D': dict(p=100, X=35, Y=17, M={2: 'k', 13: 'b', 15: 'b', 89: 'b', 14: 'c', 40: 'c'}, kappa=1, ell=6),
    'MidDim-P': dict(p=100, X=35, Y=17, M={14: 'c', 68: 'c', 72: 'c', 2: 'k'}, kappa=2, ell=2),
    'MidDim-C': dict(p=50, X=35, Y=45, M={6: 'c', 14: 'c', 33: 'c', 42: 'c', 48: 'c'}, kappa=1, ell=6),
    'HigDim-S': dict(p=200, X=71, Y=83, M={35: 'c', 28: 'b'}, kappa=1, ell=3),
    'HigDim-D': dict(p=200, X=71, Y=83, M={35: 'c', 176: 'c', 5: 'k', 57: 'k', 28: 'b', 15: 'b', 89: 'b'}, kappa=1, ell=6),
}
TYPE = {'Continuous': 'c', 'Binary': 'b'}


def named_paths(adj: np.ndarray, want: dict) -> dict:
    """X -> Y paths of the true graph that use only the mediators the paper names: how many named mediators they cover."""
    nodes = [want['X'], want['Y']] + list(want['M'])
    if max(nodes) >= adj.shape[0]:
        return dict(named_covered=0, named_paths='')
    g = nx.DiGraph(adj[np.ix_(nodes, nodes)])
    g = nx.relabel_nodes(g, dict(enumerate(nodes)))
    paths = list(nx.all_simple_paths(g, want['X'], want['Y']))
    covered = set(v for q in paths for v in q[1:-1])
    return dict(named_covered=len(covered), named_paths=str(paths)[:120])


def job(a):
    name, seed, k, kappa, ell = a
    import data_generate as dg
    want = PAPER[name]
    tmp = tempfile.mkdtemp(prefix='sigma_search_')
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            ds = dg.generate_synthetic_dataset(p=want['p'], n=1000, avg_degree=k, seed=seed, output_dir=tmp,
                                               num_parallel_paths=kappa, max_chain_mediators=ell,
                                               target_nie_range=[0.15, 0.3], target_nde_range=[0.2, 0.4],
                                               prop_nonlinear=0.5, compute_ground_truth=False, write_complete=False)
        meta = json.loads((Path(tmp) / f'dataset_{ds}_metadata.json').read_text())
        roles, nt = meta['roles'], meta['node_types']
        ms = set(int(m) for m in roles.get('M') or [])
        types = {int(i): TYPE.get(t, 'k') for i, t in nt.items()}
        hit_m = set(want['M']) & ms
        adj = np.loadtxt(Path(tmp) / f'dataset_{ds}_adj.csv', delimiter=',').astype(int)
        return dict(dataset=name, seed=seed, k=k, kappa=kappa, ell=ell, X=roles.get('X'), Y=roles.get('Y'),
                    M=sorted(ms), x_ok=roles.get('X') == want['X'], y_ok=roles.get('Y') == want['Y'],
                    m_overlap=len(hit_m), m_want=len(want['M']), m_exact=ms == set(want['M']),
                    types_ok=all(types.get(i) == t for i, t in want['M'].items()),
                    y_type=TYPE.get(nt.get(str(want['Y'])), 'k'), n_edges=int(adj.sum()),
                    **named_paths(adj, want), embedded=json.dumps(meta['mediation_info'].get('embedded_paths')))
    except Exception as e:      # the generator raises for argument sets it cannot satisfy
        return dict(dataset=name, seed=seed, k=k, kappa=kappa, ell=ell, error=str(e)[:90])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='123')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    jobs = [(name, int(seed), k, kappa, ell)
            for name in PAPER for seed in args.seeds.split(',') for k in (2, 3)
            for kappa in (1, 2, 3) for ell in (1, 2, 3, 4, 5, 6, 7)]
    with Pool(args.workers) as pool:
        rows = pool.map(job, jobs, chunksize=2)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / 'results' / 'paper_dataset_args_search.csv', index=False)
    pd.set_option('display.width', 220, 'display.max_colwidth', 60)
    ok = df[df.get('x_ok') == True]  # noqa: E712
    print('generator calls:', len(df), '| errors:', int(df['error'].notna().sum()) if 'error' in df else 0)
    print('\nbest match per dataset (X and Y right, then most paper mediators found):')
    for name in PAPER:
        d = df[df.dataset == name].copy()
        d = d[d.x_ok.fillna(False).astype(bool)] if 'x_ok' in d else d
        if d.empty:
            print(f'{name}: X never matches; seen X values {sorted(set(df[df.dataset == name].X.dropna().astype(int)))[:8]}')
            continue
        want = PAPER[name]
        d['table4_args'] = (d.kappa == want['kappa']) & (d.ell == want['ell'])
        d = d.sort_values(['named_covered', 'm_overlap', 'table4_args', 'k'], ascending=False)
        print(f"\n{name} (paper: kappa={want['kappa']}, ell={want['ell']}; {len(want['M'])} named mediators)")
        print(d[['k', 'kappa', 'ell', 'y_ok', 'm_overlap', 'named_covered', 'types_ok', 'y_type', 'n_edges', 'named_paths']].head(5).to_string(index=False))
        t4 = d[d.table4_args]
        print('  at the Table 4 kappa and ell:', t4[['k', 'y_ok', 'm_overlap', 'named_covered', 'M']].to_dict('records'))
    return ok


if __name__ == '__main__':
    main()
