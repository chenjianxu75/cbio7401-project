"""Score the reduced-variable SIGMA runs of code/t2sub_run.py on the X, mediator and Y nodes, against paper Table 2 (p = 500).

Read-outs as in table2_subgraph_explore.py (reading, orientation, tau). Mediators that a screened set left out count as nodes without
edges. Path F1 is also computed the paper's way: 1000 DAGs drawn with step 2b's rule from the trained set's W, X -> Y paths kept when
their frequency is at least 0.15 (main text) or 0.05 (Appendix F.1), restricted to the X, M and Y nodes.

    py -3.9 code/table2_subset_score.py --root runs/t2sub/runs
Writes results/table2_subset_runs.csv and results/table2_subset_summary.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'code' / 'sigma'))
from eval_sigma_discovery import sample_dags, xy_paths  # noqa: E402
from sigma_metrics_paper import metrics, read_w  # noqa: E402
from table2_subgraph_explore import by_roles, scores, set_f1  # noqa: E402

GRID = np.linspace(0.001, 0.1, 100)
DATA = {**{f'T2-p500_s{s}': ROOT / 'data' / 'table2' / f'T2-p500_s{s}' for s in range(1, 11)},
        **{f'T2-p500_s{s}': ROOT / 'runs' / 'sigma_r3' / 'data_t2' / f'T2-p500_s{s}' for s in (123, 124, 125)}}


def pss_f1(m: np.ndarray, x: int, y: int, keep: dict, want: set) -> tuple:
    """m: trained-set weights in the reading used (row = out-edges). keep: trained index -> role-subgraph index."""
    dags, _ = sample_dags(m, 1000, 42)
    if not dags:
        return np.nan, np.nan, 0
    cnt = Counter()
    for a in dags:
        cnt.update(xy_paths(a, x, y)[0])
    out = []
    for level in (0.15, 0.05):
        pred = {tuple(keep[v] for v in q) for q, c in cnt.items() if c / len(dags) >= level and all(v in keep for v in q)}
        out.append(set_f1(want, pred))
    return (*out, len(dags))


def one(run: Path) -> list:
    info = json.loads((run / 'nodes.json').read_text())
    ds = run.parents[1].name
    rec = json.loads((DATA[ds] / 'repro_dataset.json').read_text())
    gt = np.loadtxt(DATA[ds] / f"{rec['dataset_id']}_adj.csv", delimiter=',').astype(int)
    w = read_w(next((run / 'step2_structure_results').glob('*_adj_weighted.csv')))
    nodes = info['nodes']
    roles = sorted({info['x_orig'], info['y_orig'], *info['m_orig']})
    lab = {v: k for k, v in enumerate(roles)}
    x, y = lab[info['x_orig']], lab[info['y_orig']]
    gs = gt[np.ix_(roles, roles)]
    want = {tuple(lab[v] for v in q) for q in xy_paths(gt, info['x_orig'], info['y_orig'])[0] if all(v in lab for v in q)}
    pos = {v: i for i, v in enumerate(nodes)}
    keep = {pos[v]: lab[v] for v in roles if v in pos}
    gset = gt[np.ix_(nodes, nodes)]
    base = dict(dataset=ds, set=info['set'], mask=run.parent.name.split('_')[1], seed=int(run.name[1:]), n_vars=len(nodes),
                mediators_kept=len(info['mediators_kept']), mediators=len(info['m_orig']))
    rows = []
    for reading, m in (('as_is', w), ('transposed', w.T)):
        ws = np.zeros((len(roles), len(roles)))
        for i, a in keep.items():
            for j, b in keep.items():
                ws[a, b] = m[i, j]
        tau_set = GRID[int(np.argmax([metrics(m, gset, t)[1] for t in GRID]))]
        p15, p05, n_dag = pss_f1(m, info['x'], info['y'], keep, want)
        for orient in ('W', 'roles'):
            graph = (lambda t: ws > t) if orient == 'W' else (lambda t: by_roles(ws > t, x, y))
            g = [scores(graph(t), gs, x, y, want) for t in GRID]
            i = int(np.argmax([s[1] for s in g]))
            for rule, tau, s in (('sub', GRID[i], g[i]), ('set', tau_set, scores(graph(tau_set), gs, x, y, want)),
                                 ('fixed', 0.03, scores(graph(0.03), gs, x, y, want))):
                rows.append(dict(base, reading=reading, orient=orient, tau_rule=rule, tau=tau, adj=s[0], ori=s[1], path=s[2], path_edges=s[3],
                                 pss_path_015=p15, pss_path_005=p05, n_dags=n_dag))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(ROOT / 'runs' / 't2sub' / 'runs'))
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    runs = sorted(r for r in Path(a.root).glob('*/*_*/s*') if list(r.glob('step2_structure_results/*_adj_weighted.csv')))
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [row for part in ex.map(one, runs) for row in part]
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / 'results' / 'table2_subset_runs.csv', index=False)
    keys = ['set', 'mask', 'reading', 'orient', 'tau_rule']
    per_ds = t.groupby(keys + ['dataset'])[['adj', 'ori', 'path', 'path_edges', 'pss_path_015', 'pss_path_005', 'mediators_kept', 'mediators']].mean()
    s = per_ds.groupby(keys).agg(['mean', 'sem'])
    s.columns = [f'{c}_{k}' for c, k in s.columns]
    s['datasets'] = per_ds.groupby(keys).size()
    s = s.reset_index()
    s.to_csv(ROOT / 'results' / 'table2_subset_summary.csv', index=False)
    pd.set_option('display.width', 250, 'display.max_rows', 300)
    cols = keys + ['datasets', 'adj_mean', 'adj_sem', 'ori_mean', 'ori_sem', 'path_mean', 'path_edges_mean', 'pss_path_015_mean', 'pss_path_005_mean']
    print(s[s.tau_rule == 'sub'][cols].round(3).to_string(index=False))
    print('\nother tau rules (orientation by W):')
    print(s[(s.tau_rule != 'sub') & (s.orient == 'W')][cols].round(3).to_string(index=False))
    print('\nmediators kept by screening:', t.groupby('set')[['mediators_kept', 'mediators']].mean().round(2).to_dict('index'))
    print('paper p = 500: adj 0.603 (0.044), ori 0.541 (0.051), path 0.587 (0.047)')


if __name__ == '__main__':
    main()
