"""Table 2: other readings of the graph and of Path F1, on the existing p = 500 and 1000 weights. No training.

Path F1 is not defined in the paper or the archive, so every candidate here is a guess, and a close number is not evidence that
the guess is right. Each candidate is scored on the whole graph and on two subgraphs (nodes of true X -> Y paths, generator roles).

    tau rule      paper = tau of best orientation F1 on the archive grid; own = tau of the candidate's own best value
    path_set      F1 between the true X -> Y paths and the predicted ones (directed)
    skeleton      the same, with predicted edges usable in both directions
    path_edges    F1 between the edges on true paths and the edges on predicted paths
    mediators     F1 between the nodes on true paths and the nodes on predicted paths, without X and Y
    pss           F1 of paths with frequency >= 0.15 in 1000 DAGs from step 2b's rule, sampled inside the subgraph
    top-k         the k largest entries per row (as step 2b keeps) or per column, scored as adjacency and orientation F1

    py -3.9 code/table2_path_definitions.py
Writes results/table2_path_definitions.csv and results/table2_path_definitions_summary.csv.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'code' / 'sigma'))
sys.path.insert(0, str(ROOT / 'code' / 'common'))
from eval_sigma_discovery import sample_dags, xy_paths  # noqa: E402
from sigma_metrics_paper import metrics, read_w  # noqa: E402

GRID = np.linspace(0.001, 0.1, 100)
ROOTS = {'old': ROOT / 'data' / 'table2', 'seed123': ROOT / 'runs' / 'sigma_r3' / 'data_t2'}
PAPER = {500: (0.603, 0.541, 0.587), 1000: (0.548, 0.479, 0.521)}
CAP = 20000


def set_f1(a: set, b: set) -> float:
    tp = len(a & b)
    return 2 * tp / (len(a) + len(b)) if tp else 0.0


def on_paths(b: np.ndarray, x: int, y: int) -> tuple:
    """Nodes and edges that lie on some x -> y walk of b: descendants of x joined with ancestors of y."""
    g = nx.DiGraph(b.astype(int))
    if not nx.has_path(g, x, y):
        return set(), set()
    down, up = nx.descendants(g, x) | {x}, nx.ancestors(g, y) | {y}
    nodes = down & up
    return nodes - {x, y}, {(u, v) for u, v in g.edges if u in nodes and v in nodes and v != x and u != y}


def path_candidates(b: np.ndarray, x: int, y: int, want: set, want_edges: set, want_nodes: set) -> dict:
    found, _ = xy_paths(b.astype(int), x, y, cap=CAP)
    sym = b | b.T
    nodes, edges = on_paths(b, x, y)
    return dict(path_set=set_f1(want, found), skeleton=set_f1(want, xy_paths(sym.astype(int), x, y, cap=CAP)[0]),
                path_edges=set_f1(want_edges, edges), mediators=set_f1(want_nodes, nodes))


def pss_f1(w: np.ndarray, x: int, y: int, want: set, level: float = 0.15) -> float:
    dags, _ = sample_dags(w, 1000, 42)
    if not dags:
        return np.nan
    cnt = Counter()
    for a in dags:
        cnt.update(xy_paths(a, x, y)[0])
    return set_f1(want, {p for p, c in cnt.items() if c / len(dags) >= level})


def top_k(w: np.ndarray, k: int, axis: int) -> np.ndarray:
    m = w if axis == 1 else w.T
    keep = np.zeros_like(m, dtype=bool)
    keep[np.arange(len(m))[:, None], np.argsort(m, axis=1)[:, -k:]] = True
    keep &= m > 0
    return keep if axis == 1 else keep.T


def score(d: Path, family: str) -> list:
    rec = json.loads((d / 'repro_dataset.json').read_text())
    name = rec['dataset_id']
    w = read_w(d / 'step2_structure_results' / f'{name}_adj_weighted.csv')
    gt = np.loadtxt(d / f'{name}_adj.csv', delimiter=',').astype(int)
    roles = rec['stats']['roles']
    x, y = roles['X'], roles['Y']
    true_paths, _ = xy_paths(gt, x, y)
    path_nodes = sorted({v for q in true_paths for v in q})
    role_nodes = sorted({x, y, *(roles.get('M') or [])})
    base = dict(family=family, run=d.name, p=gt.shape[0], n_edges=int(gt.sum()), true_paths=len(true_paths))
    rows = []
    for scope, nodes in (('whole', list(range(len(gt)))), ('path_nodes', path_nodes), ('role_nodes', role_nodes)):
        idx = np.ix_(nodes, nodes)
        ws, gs = w[idx], gt[idx]
        lab = {v: k for k, v in enumerate(nodes)}
        want = {tuple(lab[v] for v in q) for q in true_paths if all(v in lab for v in q)}
        want_edges = {(a, b) for q in want for a, b in zip(q, q[1:])}
        want_nodes = {v for q in want for v in q[1:-1]}
        g = np.array([metrics(ws, gs, t) for t in GRID])
        i = int(g[:, 1].argmax())
        for reading, m in (('as_is', ws), ('transposed', ws.T)):
            cand = path_candidates(m > GRID[i], lab[x], lab[y], want, want_edges, want_nodes)
            rows += [dict(base, scope=scope, reading=reading, rule='paper', candidate=c, value=v, tau=GRID[i]) for c, v in cand.items()]
            if scope != 'whole':
                all_tau = [path_candidates(m > t, lab[x], lab[y], want, want_edges, want_nodes) for t in GRID]
                for c in cand:
                    vals = [a[c] for a in all_tau]
                    j = int(np.argmax(vals))
                    rows.append(dict(base, scope=scope, reading=reading, rule='own', candidate=c, value=vals[j], tau=GRID[j]))
                rows.append(dict(base, scope=scope, reading=reading, rule='sampled', candidate='pss', value=pss_f1(m, lab[x], lab[y], want), tau=np.nan))
        rows += [dict(base, scope=scope, reading='as_is', rule='paper', candidate='adj', value=g[i, 0], tau=GRID[i]),
                 dict(base, scope=scope, reading='as_is', rule='paper', candidate='ori', value=g[i, 1], tau=GRID[i]),
                 dict(base, scope=scope, reading='as_is', rule='own', candidate='adj', value=g[:, 0].max(), tau=GRID[int(g[:, 0].argmax())])]
    for k in (1, 2, 3):
        for axis, tag in ((1, 'row'), (0, 'col')):
            a, o, _, _ = metrics(top_k(w, k, axis).astype(float), gt, 0)
            rows += [dict(base, scope='whole', reading=f'top{k}_{tag}', rule='top_k', candidate='adj', value=a, tau=np.nan),
                     dict(base, scope='whole', reading=f'top{k}_{tag}', rule='top_k', candidate='ori', value=o, tau=np.nan)]
    return rows


def main():
    rows = []
    for family, root in ROOTS.items():
        for d in sorted(root.glob('T2-p*_s*')):
            if (d / 'step2_structure_results').exists() and list((d / 'step2_structure_results').glob('*_adj_weighted.csv')):
                rows += score(d, family)
                print('scored', family, d.name, flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / 'results' / 'table2_path_definitions.csv', index=False)
    s = (t.groupby(['p', 'scope', 'reading', 'rule', 'candidate']).value
         .agg(n='count', mean='mean', sd='std', lo='min', hi='max').reset_index())
    s['se'] = s.sd / np.sqrt(s.n)
    s.to_csv(ROOT / 'results' / 'table2_path_definitions_summary.csv', index=False)
    pd.set_option('display.width', 200, 'display.max_rows', 400)
    for p, g in s.groupby('p'):
        print(f'\n=== p = {p}; paper adj / ori / path = {PAPER.get(p)}')
        print(g.drop(columns='p').round(3).to_string(index=False))


if __name__ == '__main__':
    main()
