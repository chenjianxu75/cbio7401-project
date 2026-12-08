"""Which Table 2 metric could give the paper's numbers? Existing p = 500 and 1000 weights, no training.

The paper's Adj / Orient / Path F1 at p = 500 (0.603 / 0.541 / 0.587) are close to each other and above its own p = 200 values,
so they may be measured on the mediation subgraph, not the whole graph. This scores the whole graph and two subgraphs: the nodes
on true X -> Y paths, and the generator's X, Y and M roles. Path F1 is not defined in the paper or the archive.

    py -3.9 code/table2_metric_candidates.py [--root data/table2]
Writes results/table2_metric_candidates.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'code' / 'sigma'))
from eval_sigma_discovery import xy_paths  # noqa: E402
from sigma_metrics_paper import metrics, read_w  # noqa: E402

GRID = np.linspace(0.001, 0.1, 100)


def set_f1(a: set, b: set) -> float:
    tp = len(a & b)
    return 2 * tp / (len(a) + len(b)) if tp else 0.0


def score(d: Path) -> dict:
    rec = json.loads((d / 'repro_dataset.json').read_text())
    name = rec['dataset_id']
    w = read_w(d / 'step2_structure_results' / f'{name}_adj_weighted.csv')
    gt = np.loadtxt(d / f'{name}_adj.csv', delimiter=',').astype(int)
    x, y = rec['stats']['roles']['X'], rec['stats']['roles']['Y']
    true_paths, _ = xy_paths(gt, x, y)
    path_nodes = sorted({v for q in true_paths for v in q})
    role_nodes = sorted({x, y, *(rec['stats']['roles'].get('M') or [])})
    out = dict(run=d.name, p=gt.shape[0], true_paths=len(true_paths), n_path_nodes=len(path_nodes), n_role_nodes=len(role_nodes))
    for tag, nodes in (('path', path_nodes), ('role', role_nodes)):
        idx = np.ix_(nodes, nodes)
        ws, gs = w[idx], gt[idx]
        g = np.array([metrics(ws, gs, t) for t in GRID])
        i = int(g[:, 1].argmax())
        out.update({f'{tag}_adj': g[i, 0], f'{tag}_ori': g[i, 1], f'{tag}_ca': g[i, 2], f'{tag}_tau': GRID[i]})
        lab = {v: k for k, v in enumerate(nodes)}
        want = {tuple(lab[v] for v in q) for q in true_paths if all(v in lab for v in q)}
        for suffix, m in (('', ws), ('_T', ws.T)):
            found, _ = xy_paths((m > GRID[i]).astype(int), lab[x], lab[y])
            out[f'{tag}_pathF1{suffix}'] = set_f1(want, found)
    g = np.array([metrics(w, gt, t) for t in GRID])
    i = int(g[:, 1].argmax())
    b = (w > GRID[i]).astype(int)
    edges = {(u, v) for q in true_paths for u, v in zip(q, q[1:])}
    out.update(tau=GRID[i], adj=g[i, 0], ori=g[i, 1], ca=g[i, 2],
               path_edges_recall=np.mean([b[u, v] for u, v in edges]) if edges else np.nan,
               path_edges_recall_undirected=np.mean([b[u, v] or b[v, u] for u, v in edges]) if edges else np.nan)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(ROOT / 'data' / 'table2'))
    ap.add_argument('--out', default=str(ROOT / 'results' / 'table2_metric_candidates.csv'))
    args = ap.parse_args()
    rows = [score(d) for d in sorted(Path(args.root).glob('T2-p*_s*')) if (d / 'step2_structure_results').exists()
            and list((d / 'step2_structure_results').glob('*_adj_weighted.csv'))]
    t = pd.DataFrame(rows)
    t.to_csv(args.out, index=False)
    pd.set_option('display.width', 220)
    print(t.groupby('p').mean(numeric_only=True).round(3).T.to_string())
    print('paper p=500: adj 0.603 ori 0.541 path 0.587; p=1000: 0.548 0.479 0.521')


if __name__ == '__main__':
    main()
