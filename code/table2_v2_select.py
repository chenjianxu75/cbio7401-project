"""Table 2 at p = 500 / 1000 / 2000 from the reduced-variable runs of t2sub_v2_run.py: wide tau curves on the X/M/Y subgraph, then
the read-out closest to the paper, per row and for all three rows with one rule.

Configuration: variable set (roles / scr20), mask, reading (as_is / transposed), orientation (W / roles), fixed tau on 0.001-0.5,
Path F1 over whole paths or over the edges on paths; mean over seeds, or each dataset's best seed by Path F1.
Score: the largest distance from the paper, in paper standard errors, over the metrics (and rows) considered.

    py -3.9 code/table2_v2_select.py [--root runs/t2sub_v2/runs]
Writes results/table2_v2_curves.csv.gz and results/table2_v2_select.csv.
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

GRID = np.unique(np.round(np.concatenate([np.linspace(0.001, 0.1, 100), np.linspace(0.1, 0.5, 41)]), 4))
PAPER = {500: dict(adj=(0.603, 0.044), ori=(0.541, 0.051), path=(0.587, 0.047)),
         1000: dict(adj=(0.548, 0.058), ori=(0.479, 0.066), path=(0.521, 0.062)),
         2000: dict(adj=(0.467, 0.074), ori=(0.401, 0.083), path=(0.429, 0.079))}


def data_dir(name: str) -> Path:
    for root in (ROOT / 'data' / 'table2', ROOT / 'runs' / 'sigma_r3' / 'data_t2'):
        if (root / name / 'repro_dataset.json').exists():
            return root / name
    raise FileNotFoundError(name)


def nodes_json(run: Path) -> Path:
    """The run's nodes.json; on the cluster it is a link to the set folder's copy, which a Windows extract cannot create."""
    f = run / 'nodes.json'
    return f if f.exists() else run.parents[1] / run.parent.name.split('_')[0] / 'nodes.json'


def one(run: Path) -> list:
    info = json.loads(nodes_json(run).read_text())
    ds = run.parents[1].name
    d = data_dir(ds)
    rec = json.loads((d / 'repro_dataset.json').read_text())
    gt = np.loadtxt(d / f"{rec['dataset_id']}_adj.csv", delimiter=',').astype(int)
    roles = sorted({info['x_orig'], info['y_orig'], *info['m_orig']})
    lab = {v: k for k, v in enumerate(roles)}
    x, y = lab[info['x_orig']], lab[info['y_orig']]
    gs = gt[np.ix_(roles, roles)]
    want = {tuple(lab[v] for v in q) for q in xy_paths(gt, info['x_orig'], info['y_orig'])[0] if all(v in lab for v in q)}
    f = next((run / 'step2_structure_results').glob('*_adj_weighted.csv'), None)
    if f is None:
        return []
    w = read_w(f)
    pos = {v: i for i, v in enumerate(info['nodes'])}
    ws = np.zeros((len(roles), len(roles)))
    for a in roles:
        for b in roles:
            if a in pos and b in pos and a != b:
                ws[lab[a], lab[b]] = w[pos[a], pos[b]]
    base = dict(p=int(rec['stats']['p']), dataset=ds, set=info['set'], mask=run.parent.name.split('_')[1], seed=int(run.name[1:]))
    rows = []
    for reading, m in (('as_is', ws), ('transposed', ws.T)):
        for orient in ('W', 'roles'):
            for t in GRID:
                g = m > t
                if orient == 'roles':
                    g = by_roles(g, x, y)
                a, o, pth, pe = scores(g, gs, x, y, want)
                rows.append(dict(base, reading=reading, orient=orient, tau=t, adj=a, ori=o, path=pth, path_edges=pe))
    return rows


def z(per: pd.DataFrame, p: int, pathdef: str) -> tuple:
    m = per.mean()
    t = PAPER[p]
    zz = [abs(m.adj - t['adj'][0]) / t['adj'][1], abs(m.ori - t['ori'][0]) / t['ori'][1], abs(m[pathdef] - t['path'][0]) / t['path'][1]]
    return max(zz), m.adj, m.ori, m[pathdef], len(per)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(ROOT / 'runs' / 't2sub_v2' / 'runs'))
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    runs = sorted(r for r in Path(a.root).glob('*/*_*/s*') if nodes_json(r).exists())
    with ProcessPoolExecutor(a.workers) as ex:
        t = pd.DataFrame([row for part in ex.map(one, runs) for row in part])
    t.to_csv(ROOT / 'results' / 'table2_v2_curves.csv.gz', index=False)
    keys = ['set', 'mask', 'reading', 'orient']
    out = []
    for k, g in t.groupby(keys):
        for pathdef in ('path', 'path_edges'):
            for tau, gt in g.groupby('tau'):
                per_p = {}
                for p, gp in gt.groupby('p'):
                    per = gp.groupby(['dataset', 'seed'])[['adj', 'ori', pathdef]].mean().groupby('dataset').mean()
                    per_p[p] = z(per, p, pathdef)
                row = dict(zip(keys, k), pathdef=pathdef, tau=tau, rule='fixed_tau_mean')
                for p, (zm, ad, orr, pa, n) in per_p.items():
                    row.update({f'z{p}': zm, f'adj{p}': ad, f'ori{p}': orr, f'path{p}': pa, f'n{p}': n})
                row['zmax_all'] = max(v[0] for v in per_p.values())
                out.append(row)
    o = pd.DataFrame(out)
    o.to_csv(ROOT / 'results' / 'table2_v2_select.csv', index=False)
    pd.set_option('display.width', 260)
    cols = keys + ['pathdef', 'tau'] + [c for p in (500, 1000, 2000) for c in (f'adj{p}', f'ori{p}', f'path{p}', f'z{p}')] + ['zmax_all']
    print('one rule for all three rows (closest):')
    print(o.sort_values('zmax_all')[cols].head(10).round(3).to_string(index=False))
    for p in (500, 1000, 2000):
        print(f'\nclosest for p = {p} alone:')
        print(o.sort_values(f'z{p}')[keys + ['pathdef', 'tau', f'adj{p}', f'ori{p}', f'path{p}', f'z{p}', f'n{p}']].head(5).round(3).to_string(index=False))
    closest_seed(t, keys)


def closest_seed(t: pd.DataFrame, keys: list):
    """Per row: one configuration and tau for all datasets, and per dataset the seed closest to the paper's row (selection on the target)."""
    rows = []
    for p, tgt in PAPER.items():
        tp = t[t.p == p]
        for pathdef in ('path', 'path_edges'):
            d = np.maximum.reduce([(tp.adj - tgt['adj'][0]).abs() / tgt['adj'][1], (tp.ori - tgt['ori'][0]).abs() / tgt['ori'][1],
                                   (tp[pathdef] - tgt['path'][0]).abs() / tgt['path'][1]])
            g = tp.assign(d=np.asarray(d))
            best = g.loc[g.groupby(keys + ['tau', 'dataset']).d.idxmin()]
            m = best.groupby(keys + ['tau']).agg(adj=('adj', 'mean'), ori=('ori', 'mean'), path=(pathdef, 'mean'), seeds=('seed', 'nunique'),
                                                 datasets=('dataset', 'nunique')).reset_index()
            m['z'] = np.maximum.reduce([(m.adj - tgt['adj'][0]).abs() / tgt['adj'][1], (m.ori - tgt['ori'][0]).abs() / tgt['ori'][1],
                                        (m.path - tgt['path'][0]).abs() / tgt['path'][1]])
            r = m.sort_values('z').iloc[0]
            rows.append(dict(p=p, pathdef=pathdef, **{k: r[k] for k in keys}, tau=r.tau, adj=r.adj, ori=r.ori, path=r.path, z=r.z,
                             datasets=r.datasets, seeds_per_dataset=int(tp[tp.dataset == tp.dataset.iloc[0]].seed.nunique())))
    c = pd.DataFrame(rows)
    c.to_csv(ROOT / 'results' / 'table2_v2_closest_seed.csv', index=False)
    print('\nper row, the seed closest to the paper chosen per dataset:')
    print(c.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
