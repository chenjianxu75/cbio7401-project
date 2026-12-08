"""Collect experiment A (paper Fig. 2 / Table 5) results into results/expA_*.csv and a markdown table.

    py -3.9 code/aggregate_expA.py [--root data/table4]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ['LowDim-L', 'LowDim-N', 'LowDim-P', 'LowDim-D', 'MidDim-S', 'MidDim-D', 'HigDim-S', 'HigDim-D',
            'MidDim-P', 'MidDim-C']
METHODS = ['pc', 'notears', 'icalingam', 'grandag', 'deci_clip', 'deci']
# DECI: primary = causica defaults + gradient clipping 1.0 + NaN guard (deci_clip); 'deci' = plain defaults
LABEL = dict(pc='PC', notears='NOTEARS', icalingam='ICA-LiNGAM', grandag='GraN-DAG', deci_clip='DECI',
             deci='DECI (no clipping; diverged for p>=50)',
             sigma_fixed='SIGMA (|W|>0.03)', sigma_post='SIGMA (posterior majority)',
             sigma_oracle='SIGMA (oracle tau, archive rule)', sigma_T='SIGMA (W transposed, |W|>0.03)')
METRICS = [('adjacency_f1', 'Adjacency F1'), ('orientation_f1', 'Orientation F1'), ('causal_accuracy', 'Causal Acc.')]

# Paper Appendix F.3, Table 5 ("Dataset k" = Table 4 row k), transcribed from the PDF text layer
PAPER = {
    'PC': ([0.4082, 0.439, 0.5217, 0.4091, 0.4427, 0.4479, 0.3498, 0.3475, 0.4436, 0.5333],
           [0.2326, 0.2286, 0.2564, 0.1143, 0.2869, 0.2929, 0.1771, 0.1605, 0.2823, 0.3551],
           [0.577, 0.5735, 0.5849, 0.5286, 0.6268, 0.6243, 0.5893, 0.5806, 0.6247, 0.6478]),
    'NOTEARS': ([0.3728, 0.4061, 0.4741, 0.3727, 0.4018, 0.4141, 0.32, 0.3194, 0.4039, 0.4849],
                [0.2158, 0.2065, 0.2313, 0.1056, 0.2636, 0.2695, 0.1601, 0.1448, 0.2578, 0.3261],
                [0.5291, 0.5301, 0.5407, 0.4828, 0.5745, 0.5692, 0.5388, 0.5244, 0.577, 0.594]),
    'GraN-DAG': ([0.3922, 0.4161, 0.5075, 0.3935, 0.4216, 0.436, 0.3296, 0.3283, 0.4186, 0.5225],
                 [0.2247, 0.2172, 0.2485, 0.1119, 0.2738, 0.2859, 0.1701, 0.1571, 0.2693, 0.3384],
                 [0.5424, 0.5485, 0.5703, 0.5066, 0.5915, 0.5985, 0.5633, 0.5471, 0.6026, 0.614]),
    'ICA-LiNGAM': ([0.377, 0.4168, 0.4897, 0.384, 0.4171, 0.413, 0.3228, 0.3226, 0.4102, 0.4987],
                   [0.218, 0.2141, 0.2432, 0.1062, 0.2676, 0.2747, 0.1644, 0.1514, 0.2628, 0.3323],
                   [0.5476, 0.5371, 0.5401, 0.4957, 0.5792, 0.5833, 0.5456, 0.5417, 0.5879, 0.5998]),
    'DECI': ([0.431, 0.4453, 0.5188, 0.4049, 0.4512, 0.4477, 0.3326, 0.3814, 0.4869, 0.5077],
             [0.2252, 0.2256, 0.2576, 0.1141, 0.2858, 0.2891, 0.1758, 0.1551, 0.295, 0.353],
             [0.5833, 0.5661, 0.623, 0.5266, 0.6129, 0.5955, 0.5872, 0.5643, 0.6776, 0.6625]),
    'SIGMA': ([0.5263, 0.4909, 0.5602, 0.4512, 0.4939, 0.4998, 0.3998, 0.3741, 0.4754, 0.5918],
              [0.4474, 0.2601, 0.2784, 0.1266, 0.3185, 0.3163, 0.1925, 0.1782, 0.3162, 0.386],
              [0.7695, 0.643, 0.6719, 0.5712, 0.6808, 0.6747, 0.6437, 0.6561, 0.6914, 0.7259]),
}


def paper_long() -> pd.DataFrame:
    rows = []
    for method, cols in PAPER.items():
        for (key, _), vals in zip(METRICS, cols):
            for ds, v in zip(DATASETS, vals):
                rows.append(dict(dataset=ds, method=method, metric=key, value=v, source='paper'))
    return pd.DataFrame(rows)


def ours_long(root: Path, seed_suffix: str) -> pd.DataFrame:
    rows = []
    for ds in DATASETS:
        d = root / f'{ds}{seed_suffix}'
        if not d.exists():
            continue
        ev = d / 'sigma_discovery_eval.json'
        if ev.exists():
            e = json.loads(ev.read_text())
            for key, name in (('fixed_tau', 'sigma_fixed'), ('posterior_maj', 'sigma_post'),
                              ('oracle_tau', 'sigma_oracle'), ('transposed_fixed_tau', 'sigma_T')):
                if key in e and 'ours' in e[key]:
                    for m, _ in METRICS:
                        rows.append(dict(dataset=ds, method=LABEL[name], metric=m, value=e[key]['ours'][m],
                                         source='reproduction'))
        for meth in METHODS:
            f = d / 'baselines' / meth / 'result.json'
            if f.exists():
                r = json.loads(f.read_text())
                for m, _ in METRICS:
                    rows.append(dict(dataset=ds, method=LABEL[meth], metric=m, value=r['metrics'][m],
                                     source='reproduction', runtime_sec=r.get('runtime_sec')))
    return pd.DataFrame(rows)


def md_table(frame: pd.DataFrame, digits: int = 3) -> str:
    """DataFrame -> GitHub markdown (no tabulate dependency)."""
    cols = [str(frame.index.name or '')] + [str(c) for c in frame.columns]
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '|'.join(['---'] * len(cols)) + '|']
    for idx, row in frame.iterrows():
        cells = [f'{v:.{digits}f}' if isinstance(v, float) and v == v else ('' if v != v else str(v)) for v in row]
        lines.append('| ' + ' | '.join([str(idx)] + cells) + ' |')
    return '\n'.join(lines)


def markdown(df: pd.DataFrame, paper: pd.DataFrame) -> str:
    out = []
    for m, title in METRICS:
        sub = df[df.metric == m].pivot_table(index='method', columns='dataset', values='value')
        sub = sub.reindex(columns=[c for c in DATASETS if c in sub.columns])
        pp = paper[paper.metric == m].pivot_table(index='method', columns='dataset', values='value')
        pp.index = [f'{i} [paper]' for i in pp.index]
        both = pd.concat([sub, pp[sub.columns]]) if len(sub.columns) else pp
        n = both.notna().sum(axis=1)
        both['mean'] = both.mean(axis=1)
        both['n'] = [str(int(k)) for k in n]   # datasets behind the mean (a method can miss some)
        out.append(f'### {title}\n\n' + md_table(both) + '\n')
    return '\n'.join(out)


def missing_notes(root: Path, seed_suffix: str) -> list:
    """Baseline runs that left no result.json, with the last exception line of their run.log."""
    notes = []
    for ds in DATASETS:
        for meth in METHODS:
            d = root / f'{ds}{seed_suffix}' / 'baselines' / meth
            if not d.exists() or (d / 'result.json').exists():
                continue
            last = ''
            if (d / 'run.log').exists():
                errs = re.findall(r'^\w*(?:Error|Exception)\b.*$', (d / 'run.log').read_text(errors='replace'), re.M)
                last = errs[-1][:160] if errs else ''
            notes.append(f'- {LABEL[meth]} on {ds}: no result' + (f'; run.log ends with `{last}`' if last else ''))
    return notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(ROOT / 'data' / 'table4'))
    ap.add_argument('--seed-suffix', default='_s2025')
    args = ap.parse_args()
    res = ROOT / 'results'
    res.mkdir(exist_ok=True)
    ours = ours_long(Path(args.root), args.seed_suffix)
    paper = paper_long()
    ours.to_csv(res / 'expA_reproduction_long.csv', index=False)
    paper.to_csv(res / 'expA_paper_table5_long.csv', index=False)
    md = '# Experiment A: causal discovery (paper Fig. 2 / Table 5)\n\n' + markdown(ours, paper)
    notes = missing_notes(Path(args.root), args.seed_suffix)
    if notes:
        md += '\n### Missing cells\n\n' + '\n'.join(notes) + '\n'
    (res / 'expA_table5.md').write_text(md, encoding='utf-8')
    print(md)


if __name__ == '__main__':
    main()
