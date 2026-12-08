"""Collect Table 2 (scalability) results: mean and SE over seeds of adjacency / orientation / path F1 per p.

    py -3.9 code/aggregate_table2.py [--root data/table2]
Reads data/table2/T2-p<p>_s<seed>/sigma_discovery_eval.json (copied back from the clusters).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER = {500: dict(adj=(0.603, 0.044), ori=(0.541, 0.051), path=(0.587, 0.047)),
         1000: dict(adj=(0.548, 0.058), ori=(0.479, 0.066), path=(0.521, 0.062)),
         2000: dict(adj=(0.467, 0.074), ori=(0.401, 0.083), path=(0.429, 0.079))}


def rows(root: Path):
    out = []
    for d in sorted(root.glob('T2-p*_s*')):
        m = re.match(r'T2-p(\d+)_s(\d+)', d.name)
        f = d / 'sigma_discovery_eval.json'
        if not m or not f.exists():
            continue
        e = json.loads(f.read_text())
        p, seed = int(m.group(1)), int(m.group(2))
        fallback = (d / 'STEP1_FALLBACK_USED').exists()
        for key in ('fixed_tau', 'posterior_maj', 'oracle_tau', 'transposed_fixed_tau'):
            if key not in e or 'ours' not in e[key]:
                continue
            r = dict(p=p, seed=seed, readout=key, adj=e[key]['ours']['adjacency_f1'],
                     ori=e[key]['ours']['orientation_f1'], step1_fallback=fallback,
                     n_dags=e.get('posterior_maj', {}).get('n_dags'))
            ps = e[key].get('paths') or {}
            r['n_true_paths'] = ps.get('n_true_paths')
            r['path_graph'] = (ps.get('graph') or {}).get('f1')
            r['path_pss015'] = (ps.get('pss_tau0.15') or {}).get('f1')
            r['path_pss005'] = (ps.get('pss_tau0.05') or {}).get('f1')
            out.append(r)
    return pd.DataFrame(out)


def unfinished(root: Path) -> list:
    """Dataset folders without an evaluation: why (from the cluster logs copied into cluster_logs/), or 'not run'."""
    notes, not_run = [], {}
    for d in sorted(root.glob('T2-p*_s*'), key=lambda q: [int(x) for x in re.findall(r'\d+', q.name)]):
        if (d / 'sigma_discovery_eval.json').exists():
            continue
        logs = d / 'cluster_logs'
        step2 = (logs / 'step2.log').read_text(encoding='utf-8', errors='replace') if (logs / 'step2.log').exists() else ''
        runner = ''.join(f.read_text(errors='replace') for f in logs.glob('T2-*.log')) if logs.exists() else ''
        epochs = re.findall(r'(\d+)/1000 \[', step2)
        if 'Loss is NaN' in step2:
            e = re.findall(r'Epoch (\d+), Batch', step2)
            notes.append(f'- {d.name}: step 2 stopped with a NaN/Inf loss at epoch {e[-1] if e else "?"} and wrote no graph')
        elif 'Terminated' in runner:
            notes.append(f'- {d.name}: step 2 process was terminated (SIGTERM, not by our scripts) at epoch '
                         f'{epochs[-1] if epochs else "?"} of 1000')
        elif logs.exists():
            notes.append(f'- {d.name}: unfinished (see cluster_logs)')
        else:
            p = int(re.match(r'T2-p(\d+)', d.name).group(1))
            not_run[p] = not_run.get(p, 0) + 1
    notes += [f'- p = {p}: {k} dataset(s) generated but not run' for p, k in sorted(not_run.items())]
    return notes


def summary(df: pd.DataFrame) -> pd.DataFrame:
    agg = []
    for (p, ro), g in df.groupby(['p', 'readout']):
        row = dict(p=p, readout=ro, n_seeds=len(g))
        for c in ('adj', 'ori', 'path_graph', 'path_pss015', 'path_pss005'):
            v = g[c].dropna().to_numpy(float)
            row[f'{c}_mean'] = v.mean() if len(v) else np.nan
            row[f'{c}_se'] = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
        agg.append(row)
    return pd.DataFrame(agg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(ROOT / 'data' / 'table2'))
    args = ap.parse_args()
    df = rows(Path(args.root))
    res = ROOT / 'results'
    res.mkdir(exist_ok=True)
    df.to_csv(res / 'table2_per_seed.csv', index=False)
    s = summary(df) if len(df) else pd.DataFrame()
    s.to_csv(res / 'table2_summary.csv', index=False)
    lines = ['# Table 2 (scalability)', '', '| p | read-out | seeds | Adj F1 | Orient F1 | Path F1 (graph) | '
             'Path F1 (PSS>=0.15) | Path F1 (PSS>=0.05) | paper Adj | paper Orient | paper Path |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    fmt = lambda m, se: '' if m != m else (f'{m:.3f}' + ('' if se != se else f' ({se:.3f})'))  # noqa: E731
    for _, r in s.iterrows():
        pp = PAPER.get(int(r.p), {})
        lines.append(f"| {int(r.p)} | {r.readout} | {int(r.n_seeds)} | {fmt(r.adj_mean, r.adj_se)} | "
                     f"{fmt(r.ori_mean, r.ori_se)} | {fmt(r.path_graph_mean, r.path_graph_se)} | "
                     f"{fmt(r.path_pss015_mean, r.path_pss015_se)} | {fmt(r.path_pss005_mean, r.path_pss005_se)} | "
                     + ' | '.join(f'{pp[k][0]:.3f} ({pp[k][1]:.3f})' if k in pp else '' for k in ('adj', 'ori', 'path'))
                     + ' |')
    for p in (500, 1000, 2000):
        if s.empty or p not in set(s.p):
            pp = PAPER[p]
            lines.append(f'| {p} | (not run) | 0 |  |  |  |  |  | ' +
                         ' | '.join(f'{pp[k][0]:.3f} ({pp[k][1]:.3f})' for k in ('adj', 'ori', 'path')) + ' |')
    notes = unfinished(Path(args.root))
    if notes:
        lines += ['', '### Datasets without a result', ''] + notes
    (res / 'table2.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
