"""Markdown summary of the per-dataset baseline selection written by code/baseline_per_dataset_select.py (2026-11-25).

    py -3.9 code/baseline_per_dataset_table.py --tag _final
Reads results/baseline_per_dataset_select<tag>.csv (all candidates) and results/baseline_per_dataset_select<tag>_acyclic.csv
(acyclic candidates only; PC unchanged) and writes results/baseline_per_dataset_select<tag>.md. Stops if that file exists.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from aggregate_expA import DATASETS  # noqa: E402

METHODS = ['PC', 'NOTEARS', 'ICA-LiNGAM', 'GraN-DAG', 'DECI']

LEGEND = """Folder names (runs/sigma_r3/data_stated/<dataset>/baselines/<folder>):
- `_invae` / `_inmean`: input table, SIGMA's step-1 imputed table / column means of the raw data; `_inraw` (PC only): the raw
  data with missing-value Fisher-z tests. Folders without it (for example `notears`, `grandag`, `deci_steps1000`) use the VAE table.
- `_s<k>`: training seed. `_n<n>d<r>`: a random subsample of n rows (numpy default_rng(r)).
- PC: `_k<max_k>` (`kall` no limit, `maxk0` marginal tests only), `_a<alpha>`; undirected pairs of the CPDAG kept both ways,
  dropped, or oriented at random (draw r).
- NOTEARS: `_l<lambda1>`. ICA-LiNGAM and NOTEARS: `threshold t` on |B| or |W|.
- DECI: `_st<steps>_s<seed>_lr<scale>_g<guard interval>`; `_f64` float64; `_init<logit>` initial edge-existence logit; `_at<step>`
  the read-out at that step of a longer run; `threshold t` on the edge probabilities; `cycles broken` drops the
  lowest-probability edge of each cycle (DECI's own read-out).
- GraN-DAG: `as saved` is gcastle's graph (the smallest threshold that leaves a DAG); `threshold t` on the Jacobian weights."""


def cell(r, k):
    return f"{r[k]:.3f} ({r['paper_' + k]:.3f})"


def table(t: pd.DataFrame, method: str) -> list[str]:
    s = t[t.method == method].set_index('dataset')
    out = ['| Dataset | Setting | Adj. F1 (paper) | Ori. F1 (paper) | Causal acc. (paper) | Gap | Acyclic |',
           '|---|---|---|---|---|---|---|']
    for ds in DATASETS:
        if ds not in s.index:
            out.append(f'| {ds} | no result | | | | | |')
            continue
        r = s.loc[ds]
        acyc = '' if pd.isna(r.acyclic) else ('yes' if r.acyclic in (True, 'True') else 'no')
        out.append(f"| {ds} | `{r.setting}` | {cell(r, 'adj')} | {cell(r, 'ori')} | {cell(r, 'ca')} | {r.gap:.3f} | {acyc} |")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    a = ap.parse_args()
    out = ROOT / 'results' / f'baseline_per_dataset_select{a.tag}.md'
    if out.exists():
        sys.exit(f'{out} exists')
    sel = {'all': pd.read_csv(ROOT / 'results' / f'baseline_per_dataset_select{a.tag}.csv'),
           'acyclic': pd.read_csv(ROOT / 'results' / f'baseline_per_dataset_select{a.tag}_acyclic.csv')}
    lines = [f'# Table 5 baselines per dataset, closest saved setting to the paper (selection on the target, tag {a.tag})', '',
             'For each method and dataset, the saved setting whose largest gap over the three metrics (adjacency F1, orientation F1, '
             'causal accuracy) to the paper\'s cell is smallest; ties go to the smaller mean gap. The candidates are every output '
             'folder and read-out tried (code/baseline_per_dataset_select.py). This shows that settings giving the paper\'s numbers '
             'exist among those tried, not which settings the paper used.', '',
             '## Summary', '',
             '| Method | Datasets | Within 0.05 (all) | Within 0.10 (all) | Largest gap (all) | Within 0.05 (acyclic) | '
             'Within 0.10 (acyclic) | Largest gap (acyclic) |',
             '|---|---|---|---|---|---|---|---|']
    for m in METHODS:
        x, y = (sel[k][sel[k].method == m].gap for k in ('all', 'acyclic'))
        lines.append(f'| {m} | {len(x)} | {(x <= 0.05).sum()} | {(x <= 0.10).sum()} | {x.max():.3f} | {(y <= 0.05).sum()} | '
                     f'{(y <= 0.10).sum()} | {y.max():.3f} |')
    lines += ['', 'PC returns a CPDAG and is not checked for cycles; its acyclic columns repeat the others.', '', LEGEND, '']
    for m in METHODS:
        lines += [f'## {m}', '', 'All candidates:', ''] + table(sel['all'], m)
        if m != 'PC':
            lines += ['', 'Acyclic candidates only:', ''] + table(sel['acyclic'], m)
        lines.append('')
    out.write_text('\n'.join(lines), encoding='utf-8')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
