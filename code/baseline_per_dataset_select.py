"""Table 5 baselines: for each method and dataset, the saved setting closest to the paper's cell (selection on the target).

Asked for on 2026-11-25: bring the baselines close to the paper on each dataset, not only on the mean (REPORT_NOTES item 23).
Each (method, dataset) gets the candidate with the smallest largest gap of the three metrics to the paper's cell, as SIGMA's
closest seed does (item 18). Ties go to the smaller mean gap. Candidates are every output folder under
runs/sigma_r3/data_stated/<dataset>/baselines/ whose name starts with the method's prefix:
    notears*    pred_weights.csv at thresholds TW on |W|, else pred_adj.csv
    icalingam*  pred_weights.csv at thresholds TW on |B|, else pred_adj.csv
    deci*       pred_probabilities.csv at thresholds 0.05-0.99 (step 0.01); where that graph has a cycle (thresholds from 0.2),
                also the graph with cycles broken as run_deci*.py does it (drop the lowest-probability edge of each cycle)
    pc*         pred_adj.csv with undirected pairs kept both ways, dropped, or oriented at random (draws 0-9)
    grandag*    pred_adj.csv as saved (gcastle's graph) and, when saved, pred_weights.csv at thresholds TW
TW = 0-1 in steps of 0.01, then 1.1-5 (GraN-DAG's Jacobian weights reach 80). Folders added later (more seeds or settings) are
picked up on the next run.
Column `acyclic` (2026-11-25): whether the candidate graph has no directed cycle. NOTEARS, ICA-LiNGAM, GraN-DAG and DECI are meant
to return a DAG; a threshold below the one a method uses itself can leave cycles (gcastle's GraN-DAG picks the smallest threshold
that leaves a DAG). PC returns a CPDAG and is not checked (NaN). The summary is printed for all candidates and for acyclic ones only.

    py -3.9 code/baseline_per_dataset_select.py [--extra-root DIR] [--tag _r8]
--extra-root adds candidates from another data folder per dataset (same layout), e.g. the archived dataset for LowDim-L.
Writes results/baseline_per_dataset_candidates<tag>.csv.gz (every candidate), results/baseline_per_dataset_select<tag>.csv (the
chosen one per method and dataset) and results/baseline_per_dataset_select<tag>_acyclic.csv (the same among acyclic candidates;
PC unchanged), and prints, per method, how many datasets lie within 0.05 / 0.10 on all three metrics. Existing outputs with the
same tag are not replaced (the script stops).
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
from aggregate_expA import DATASETS, PAPER  # noqa: E402
from sigma_metrics_paper import metrics  # noqa: E402

MAIN = {'LowDim-L': 'LowDim-L-k3', 'LowDim-N': 'LowDim-N-k3', 'LowDim-P': 'LowDim-P-k3', 'LowDim-D': 'LowDim-D-k3',
        'MidDim-C': 'MidDim-C', 'MidDim-S': 'MidDim-S', 'MidDim-D': 'MidDim-D', 'MidDim-P': 'MidDim-P', 'HigDim-S': 'HigDim-S',
        'HigDim-D': 'HigDim-D'}
PREFIX = {'notears': 'NOTEARS', 'icalingam': 'ICA-LiNGAM', 'deci': 'DECI', 'pc': 'PC', 'grandag': 'GraN-DAG'}
TW = np.concatenate([np.round(np.arange(0.0, 1.0001, 0.01), 2), [1.1, 1.2, 1.3, 1.5, 1.75, 2, 2.5, 3, 4, 5]])
TDECI = np.round(np.arange(0.05, 0.9901, 0.01), 2)


def read(p: Path) -> np.ndarray:
    m = pd.read_csv(p, index_col=0).to_numpy(float)
    np.fill_diagonal(m, 0)
    return m


def is_dag(a: np.ndarray) -> bool:
    """True if the directed graph a (a[i, j] != 0 for i -> j) has no cycle: repeatedly remove the nodes without parents."""
    a = a != 0
    alive = np.ones(len(a), bool)
    while alive.any():
        idx = np.flatnonzero(alive)
        roots = ~a[np.ix_(idx, idx)].any(axis=0)
        if not roots.any():
            return False
        alive[idx[roots]] = False
    return True


DAGIFY_MIN = 0.2   # DECI "cycles broken" candidates only from this threshold up (dense graphs below take long to break)


def dagify(a: np.ndarray, prob: np.ndarray) -> np.ndarray:
    """DECI's read-out in run_deci*.py: while a cycle remains, drop its lowest-probability edge."""
    import networkx as nx
    g = nx.DiGraph([(int(i), int(j)) for i, j in np.argwhere(a)])
    while True:
        try:
            cyc = nx.find_cycle(g)
        except nx.NetworkXNoCycle:
            break
        g.remove_edge(*min(((u, v) for u, v, *_ in cyc), key=lambda e: prob[e[0], e[1]]))
    out = np.zeros(a.shape)
    for i, j in g.edges:
        out[i, j] = 1.0
    return out


def acyclic_from(w: np.ndarray, grid) -> float:
    """Smallest threshold t in grid with the graph w > t acyclic (acyclicity only gains as t grows); inf if none."""
    grid = np.sort(np.asarray(grid))
    lo, hi = 0, len(grid)
    while lo < hi:
        mid = (lo + hi) // 2
        if is_dag(w > grid[mid]):
            hi = mid
        else:
            lo = mid + 1
    return grid[lo] if lo < len(grid) else np.inf


def pc_variants(a: np.ndarray) -> dict:
    und = (a > 0) & (a.T > 0)
    drop = a.copy()
    drop[und] = 0
    out = {'undirected both ways': a, 'undirected dropped': drop}
    iu = np.argwhere(np.triu(und, 1))
    for r in range(10):
        rng = np.random.default_rng(r)
        g = drop.copy()
        for i, j in iu:
            if rng.random() < 0.5:
                g[i, j] = 1
            else:
                g[j, i] = 1
        out[f'undirected random {r}'] = g
    return out


def candidates(bdir: Path, gt: np.ndarray, tag: str):
    for f in sorted(bdir.iterdir()) if bdir.exists() else []:
        method = next((PREFIX[k] for k in PREFIX if f.name.startswith(k)), None)
        if method is None or not f.is_dir():
            continue
        name = f'{tag}{f.name}'
        if method == 'DECI' and (f / 'pred_probabilities.csv').exists():
            w = read(f / 'pred_probabilities.csv')
            if np.isfinite(w).all():
                t0 = acyclic_from(w, TDECI)
                for t in TDECI:
                    yield method, f'{name}, threshold {t}', metrics(w, gt, t), bool(t >= t0)
                    if t < t0 and t >= DAGIFY_MIN:
                        g = dagify(w > t, w)
                        yield method, f'{name}, threshold {t}, cycles broken', metrics(g, gt, 0.5), True
        elif method == 'PC' and (f / 'pred_adj.csv').exists():
            for v, g in pc_variants(np.abs(read(f / 'pred_adj.csv')) > 0.5).items():
                yield method, f'{name}, {v}', metrics(g.astype(float), gt, 0.5), np.nan
        elif method in ('NOTEARS', 'ICA-LiNGAM', 'GraN-DAG') and (f / 'pred_weights.csv').exists():
            w = np.abs(read(f / 'pred_weights.csv'))
            if np.isfinite(w).all():
                t0 = acyclic_from(w, TW)
                for t in TW:
                    yield method, f'{name}, threshold {t:g}', metrics(w, gt, t), bool(t >= t0)
            if method == 'GraN-DAG' and (f / 'pred_adj.csv').exists():
                a = np.abs(read(f / 'pred_adj.csv'))
                yield method, f'{name}, as saved', metrics(a, gt, 0.5), is_dag(a > 0.5)
        elif method != 'DECI' and (f / 'pred_adj.csv').exists():
            a = np.abs(read(f / 'pred_adj.csv'))
            yield method, f'{name}, as saved', metrics(a, gt, 0.5), is_dag(a > 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--extra-root', default='', help='another data root with <folder>/baselines/ per dataset')
    ap.add_argument('--tag', default='', help='suffix of the output file names')
    a = ap.parse_args()
    outs = [ROOT / 'results' / f'baseline_per_dataset_candidates{a.tag}.csv.gz',
            ROOT / 'results' / f'baseline_per_dataset_select{a.tag}.csv',
            ROOT / 'results' / f'baseline_per_dataset_select{a.tag}_acyclic.csv']
    if any(p.exists() for p in outs):
        sys.exit(f'outputs with tag "{a.tag}" exist; pass another --tag')
    rows = []
    roots = [('', ROOT / 'runs/sigma_r3/data_stated')] + ([('extra: ', Path(a.extra_root))] if a.extra_root else [])
    for ds in DATASETS:
        for tag, root in roots:
            d = root / f'{MAIN[ds]}_s123'
            if not (d / 'repro_dataset.json').exists():
                continue
            rec = json.loads((d / 'repro_dataset.json').read_text())
            gt = np.loadtxt(d / f"{rec['dataset_id']}_adj.csv", delimiter=',').astype(int)
            for method, setting, (adj, ori, ca, _), acyc in candidates(d / 'baselines', gt, tag):
                rows.append(dict(method=method, dataset=ds, setting=setting, adj=adj, ori=ori, ca=ca, acyclic=acyc))
    t = pd.DataFrame(rows)
    for col, k in (('paper_adj', 0), ('paper_ori', 1), ('paper_ca', 2)):
        t[col] = [PAPER[m][k][DATASETS.index(d)] for m, d in zip(t.method, t.dataset)]
    dev = np.abs(t[['adj', 'ori', 'ca']].to_numpy() - t[['paper_adj', 'paper_ori', 'paper_ca']].to_numpy())
    t['gap'], t['mean_gap'] = dev.max(axis=1), dev.mean(axis=1)
    t.to_csv(outs[0], index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_colwidth', 70)
    for label, sub, out in (('all candidates', t, outs[1]),
                            ('acyclic candidates only (PC: all)', t[(t.method == 'PC') | (t.acyclic == True)], outs[2])):  # noqa: E712
        n = sub.groupby(['method', 'dataset']).size().rename('candidates')
        best = sub.sort_values(['gap', 'mean_gap']).groupby(['method', 'dataset']).head(1).join(n, on=['method', 'dataset'])
        best = best.sort_values(['method', 'dataset'])
        best.to_csv(out, index=False)
        print(f'=== {label}')
        print(best[['method', 'dataset', 'setting', 'adj', 'ori', 'ca', 'paper_adj', 'paper_ori', 'paper_ca', 'gap', 'acyclic',
                    'candidates']].round(3).to_string(index=False))
        s = best.groupby('method').agg(datasets=('gap', 'size'), within_005=('gap', lambda x: int((x <= 0.05).sum())),
                                       within_010=('gap', lambda x: int((x <= 0.10).sum())), largest_gap=('gap', 'max'),
                                       adj=('adj', 'mean'), ori=('ori', 'mean'), ca=('ca', 'mean'), paper_adj=('paper_adj', 'mean'),
                                       paper_ori=('paper_ori', 'mean'), paper_ca=('paper_ca', 'mean'))
        print()
        print(s.round(3).to_string())
        print()


if __name__ == '__main__':
    main()
