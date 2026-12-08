"""Table 2, scored only on the X, mediator and Y nodes: which read-outs, and which trivial graphs, reach the paper's numbers?

Weights come from SIGMA runs on the whole p-dimensional data (no new training). For every dataset the subgraph is the generator's roles
(X, Y and the M list). Conditions:

    reading   as_is (W[i, j] = i -> j, as the archive reads it) or transposed (the step-2 model's own convention)
    orient    W (directions as read) or roles (treatment first, outcome last: an adjacency touching X points away from X, one touching
              Y points into Y, mediator-mediator pairs keep the directions read from W)
    tau       sub (best orientation F1 on the subgraph), whole (best orientation F1 on the whole graph), fixed (0.03)

Trivial graphs on the same nodes, for comparison: complete (every pair, both directions), complete_roles (every pair, oriented by roles,
mediator pairs both ways) and star (X -> every M -> Y plus X -> Y, nothing between mediators).
Path F1 = F1 between the true X -> Y paths inside the subgraph and the predicted ones; path_edges = F1 of the edges on those paths.

    py -3.9 code/table2_subgraph_explore.py
Writes results/table2_subgraph_explore.csv and results/table2_subgraph_explore_summary.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'code' / 'sigma'))
from eval_sigma_discovery import xy_paths  # noqa: E402
from sigma_metrics_paper import metrics, read_w  # noqa: E402

GRID = np.linspace(0.001, 0.1, 100)
ROOTS = (ROOT / 'data' / 'table2', ROOT / 'runs' / 'sigma_r3' / 'data_t2')
PAPER = {500: (0.603, 0.541, 0.587), 1000: (0.548, 0.479, 0.521)}


def set_f1(a: set, b: set) -> float:
    tp = len(a & b)
    return 2 * tp / (len(a) + len(b)) if tp else 0.0


def by_roles(d: np.ndarray, x: int, y: int) -> np.ndarray:
    """Re-orient a directed 0/1 graph: adjacencies touching x leave x, those touching y enter y, the rest stay as they are."""
    s = d | d.T
    r = d.copy()
    r[x, :], r[:, x], r[y, :], r[:, y] = False, False, False, False
    r[x, :] = s[x, :]
    r[:, y] |= s[:, y]
    r[x, x] = r[y, y] = False
    return r


def paths_f1(d: np.ndarray, x: int, y: int, want: set) -> tuple:
    found, _ = xy_paths(d.astype(int), x, y)
    edges_want = {(a, b) for q in want for a, b in zip(q, q[1:])}
    edges_found = {(a, b) for q in found for a, b in zip(q, q[1:])}
    return set_f1(want, found), set_f1(edges_want, edges_found)


def scores(d: np.ndarray, gs: np.ndarray, x: int, y: int, want: set) -> tuple:
    adj, ori = metrics(d.astype(float), gs, 0.5)[:2]
    return (adj, ori, *paths_f1(d, x, y, want))


def one(dsdir: Path) -> list:
    rec = json.loads((dsdir / 'repro_dataset.json').read_text())
    name, roles = rec['dataset_id'], rec['stats']['roles']
    w = read_w(dsdir / 'step2_structure_results' / f'{name}_adj_weighted.csv')
    gt = np.loadtxt(dsdir / f'{name}_adj.csv', delimiter=',').astype(int)
    nodes = sorted({roles['X'], roles['Y'], *(roles.get('M') or [])})
    lab = {v: k for k, v in enumerate(nodes)}
    x, y = lab[roles['X']], lab[roles['Y']]
    gs = gt[np.ix_(nodes, nodes)]
    want = {tuple(lab[v] for v in q) for q in xy_paths(gt, roles['X'], roles['Y'])[0] if all(v in lab for v in q)}
    base = dict(run=dsdir.name, p=gt.shape[0], n_nodes=len(nodes), n_true_edges=int(gs.sum()), n_true_paths=len(want))
    rows = []
    tau_whole = GRID[int(np.argmax([metrics(w, gt, t)[1] for t in GRID]))]
    for reading, m in (('as_is', w), ('transposed', w.T)):
        ms = m[np.ix_(nodes, nodes)]
        for orient in ('W', 'roles'):
            graph = (lambda t: ms > t) if orient == 'W' else (lambda t: by_roles(ms > t, x, y))
            g = [scores(graph(t), gs, x, y, want) for t in GRID]
            i = int(np.argmax([s[1] for s in g]))
            for rule, tau, s in (('sub', GRID[i], g[i]), ('whole', tau_whole, scores(graph(tau_whole), gs, x, y, want)),
                                 ('fixed', 0.03, scores(graph(0.03), gs, x, y, want))):
                rows.append(dict(base, condition=f'SIGMA {reading} {orient} tau={rule}', tau=tau, adj=s[0], ori=s[1], path=s[2], path_edges=s[3]))
    k = len(nodes)
    complete = ~np.eye(k, dtype=bool)
    star = np.zeros((k, k), dtype=bool)
    star[x, :] = True
    star[:, y] = True
    star[x, x] = star[y, y] = star[y, x] = False
    for cname, d in (('trivial complete', complete), ('trivial complete_roles', by_roles(complete, x, y)), ('trivial star', star)):
        s = scores(d, gs, x, y, want)
        rows.append(dict(base, condition=cname, tau=np.nan, adj=s[0], ori=s[1], path=s[2], path_edges=s[3]))
    return rows


def main():
    rows = []
    for r in ROOTS:
        for d in sorted(r.glob('T2-p*_s*')):
            if list(d.glob('step2_structure_results/*_adj_weighted.csv')):
                rows += one(d)
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / 'results' / 'table2_subgraph_explore.csv', index=False)
    s = t.groupby(['p', 'condition'], sort=False)[['adj', 'ori', 'path', 'path_edges', 'tau']].agg(['mean', 'sem'])
    s.columns = [f'{a}_{b}' for a, b in s.columns]
    s['n'] = t.groupby(['p', 'condition'], sort=False).size()
    s = s.reset_index()
    s.to_csv(ROOT / 'results' / 'table2_subgraph_explore_summary.csv', index=False)
    pd.set_option('display.width', 220, 'display.max_rows', 200)
    for p, g in s.groupby('p'):
        print(f'\n=== p = {p} (paper adj / ori / path = {PAPER.get(p)}); subgraph nodes per dataset:',
              sorted(t[t.p == p].groupby('run').n_nodes.first().unique()))
        print(g[['condition', 'n', 'adj_mean', 'adj_sem', 'ori_mean', 'ori_sem', 'path_mean', 'path_sem', 'path_edges_mean', 'tau_mean']]
              .round(3).to_string(index=False))


if __name__ == '__main__':
    main()
