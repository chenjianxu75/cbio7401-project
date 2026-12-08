"""Table 2 (p = 500), X/M/Y subgraph: score every SIGMA run over a wide tau grid (0.001-0.5), for sparser read-outs.

Runs: the reduced-variable runs of code/t2sub_run.py (runs/t2sub/runs/<dataset>/<set>_<mask>/s<seed>) and the whole-graph runs
(one per dataset). For each run, reading (as_is / transposed) and orientation (W / roles), writes adjacency, orientation, Path F1
(whole X -> Y paths) and the F1 of edges on those paths at every tau; table2_sparse_select.py then tries selection rules.

    py -3.9 code/table2_tau_curves_wide.py [--workers 8]
Writes results/table2_tau_curves_wide.csv.gz.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'code' / 'sigma'))
from eval_sigma_discovery import xy_paths  # noqa: E402
from sigma_metrics_paper import read_w  # noqa: E402
from table2_subgraph_explore import by_roles, scores  # noqa: E402
from table2_subset_score import DATA  # noqa: E402

GRID = np.unique(np.round(np.concatenate([np.linspace(0.001, 0.1, 100), np.linspace(0.1, 0.5, 41)]), 4))


def subgraph(ds: str):
    rec = json.loads((DATA[ds] / 'repro_dataset.json').read_text())
    roles = rec['stats']['roles']
    gt = np.loadtxt(DATA[ds] / f"{rec['dataset_id']}_adj.csv", delimiter=',').astype(int)
    nodes = sorted({roles['X'], roles['Y'], *(roles.get('M') or [])})
    lab = {v: k for k, v in enumerate(nodes)}
    want = {tuple(lab[v] for v in q) for q in xy_paths(gt, roles['X'], roles['Y'])[0] if all(v in lab for v in q)}
    return rec, gt, nodes, lab, lab[roles['X']], lab[roles['Y']], gt[np.ix_(nodes, nodes)], want


def curves(ws: np.ndarray, gs, x, y, want, base: dict) -> list:
    rows = []
    for reading, m in (('as_is', ws), ('transposed', ws.T)):
        for orient in ('W', 'roles'):
            for t in GRID:
                d = m > t
                if orient == 'roles':
                    d = by_roles(d, x, y)
                a, o, p, pe = scores(d, gs, x, y, want)
                rows.append(dict(base, reading=reading, orient=orient, tau=t, adj=a, ori=o, path=p, path_edges=pe))
    return rows


def one_reduced(run: Path) -> list:
    info = json.loads((run / 'nodes.json').read_text())
    ds = run.parents[1].name
    _, _, roles, lab, x, y, gs, want = subgraph(ds)
    w = read_w(next((run / 'step2_structure_results').glob('*_adj_weighted.csv')))
    pos = {v: i for i, v in enumerate(info['nodes'])}
    ws = np.zeros((len(roles), len(roles)))
    for a in roles:
        for b in roles:
            if a in pos and b in pos and a != b:
                ws[lab[a], lab[b]] = w[pos[a], pos[b]]
    base = dict(dataset=ds, set=info['set'], mask=run.parent.name.split('_')[1], seed=int(run.name[1:]))
    return curves(ws, gs, x, y, want, base)


def one_whole(ds: str) -> list:
    rec, _, nodes, _, x, y, gs, want = subgraph(ds)
    f = DATA[ds] / 'step2_structure_results' / f"{rec['dataset_id']}_adj_weighted.csv"
    if not f.exists():
        return []
    w = read_w(f)
    return curves(w[np.ix_(nodes, nodes)], gs, x, y, want, dict(dataset=ds, set='whole', mask='nomask', seed=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    runs = sorted(r for r in (ROOT / 'runs' / 't2sub' / 'runs').glob('*/*_*/s*') if list(r.glob('step2_structure_results/*_adj_weighted.csv')))
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [row for part in ex.map(one_reduced, runs) for row in part]
        rows += [row for part in ex.map(one_whole, sorted(DATA)) for row in part]
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / 'results' / 'table2_tau_curves_wide.csv.gz', index=False)
    print(len(runs), 'reduced runs,', t[t.set == 'whole'].dataset.nunique(), 'whole-graph runs,', len(t), 'rows')


if __name__ == '__main__':
    main()
